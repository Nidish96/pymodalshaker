# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 The pymodalshaker authors
# This file is part of pymodalshaker; see the LICENSE file for the full GPL v3 terms.
#
# The mode indicator functions, the polyreference LSCF pole solver with its stability check, and the
# mode-shape fit with residuals follow the algorithms of SDynPy (sdynpy_data.py, sdynpy_polypy.py,
# sdynpy_modeshape.py; https://github.com/sandialabs/sdynpy, GPL v3 or later), rewritten here for plain
# NumPy arrays:
#   Copyright 2022 National Technology & Engineering Solutions of Sandia, LLC (NTESS). Under the terms
#   of Contract DE-NA0003525 with NTESS, the U.S. Government retains certain rights in this software.

"""Experimental modal analysis of measured FRFs (Qt-free).

1. ``load_run`` / ``load_uff``  FRF matrix H (n_resp, n_ref, nf) with node, direction and units
2. ``mif``                      mode indicator functions: CMIF, QMIF, MMIF, NMIF
3. ``stabilization``            poles for increasing model order, with their stability
4. ``fit_modes``                mode shapes and synthesized FRFs for the chosen poles
5. ``save_model``               JSON (everything), CSV (table) and UFF 55 (shapes)

Time convention: H(jω) = Σ_r A_r L_rᵀ / (jω − p_r) + c.c. (receptance), p_r = −ζ_r ω_r + jω_r √(1−ζ_r²).
"""

from __future__ import annotations

import csv
import json
import os
from collections import Counter
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .config import DIRECTION_CODE
from .results import _DIR_NAME, _type_from_spec, Run, can_recompute, channel_rows, recompute_frf

ESTIMATORS = ("H1", "H2", "Hv")
MIFS = {"CMIF": "Complex MIF: singular values of the FRF matrix. Peaks mark modes.",
        "QMIF": "Quadrature MIF: singular values of the imaginary (quadrature) part of the FRFs. Peaks mark modes.",
        "MMIF": "Multivariate MIF: in-phase over total response energy, minimised over the force pattern. "
                "Dips towards 0 mark modes.",
        "NMIF": "Normal MIF: in-phase over total response, summed over all FRFs. Dips towards 0 mark modes."}
LOG_MIFS = ("CMIF", "QMIF")
METHODS = {"PolyMAX (polyreference LSCF)": "plscf",
           "RFP (rational fraction polynomial)": "rfp",
           "IRFP (iterative RFP, reweighted)": "irfp",
           "LSCE / PTD (time domain)": "ptd",
           "ERA (time domain, state space)": "era",
           "Subspace (frequency domain)": "fds"}
METHOD_TIPS = {
    "plscf": "Clean diagrams, the usual first choice. Damping tends low when the FRFs are noisy.",
    "rfp": "One denominator common to all FRFs, solved in one step. Fast, but it over-weights the high frequencies: "
           "low and weakly excited modes can be missed in wide bands.",
    "irfp": "RFP repeated with the weights 1/|D(jω)| of the previous pass (Sanathanan-Koerner), so that all "
            "frequencies count by their actual FRF error. The better choice for wide bands and noisy data; slower.",
    "ptd": "Linear prediction of the impulse responses. Good for clean data and few modes; the most sensitive to "
           "noise. Needs evenly spaced lines.",
    "era": "State-space model of the impulse responses. Strong for weakly excited and close modes in noise. "
           "Needs evenly spaced lines.",
    "fds": "State-space model directly from the FRFs. As ERA, but works with any frequency spacing "
           "(e.g. logarithmic stepped sine)."}
UNSTABLE, FREQ_STABLE, STABLE = 0, 1, 2

# unit -> (time derivatives of displacement, factor to SI)
_UNITS = {"g": (2, 9.80665), "m/s²": (2, 1.0), "m/s^2": (2, 1.0), "m/s2": (2, 1.0), "mm/s²": (2, 1e-3),
          "m/s": (1, 1.0), "mm/s": (1, 1e-3), "in/s": (1, 0.0254),
          "m": (0, 1.0), "mm": (0, 1e-3), "µm": (0, 1e-6), "um": (0, 1e-6), "in": (0, 0.0254)}
_SPEC_DERIV = {8: 0, 11: 1, 12: 2}        # UFF 58 specific data type: displacement, velocity, acceleration
_FORCE = {"N": 1.0, "kN": 1e3, "lbf": 4.4482216152605}


# ============================================================================= FRF data sets
@dataclass
class FRFData:
    name: str
    folder: str                         # where fits are saved by default
    base: str
    freqs: np.ndarray                   # (nf,) ascending, > 0
    H: Dict[str, np.ndarray]            # estimator -> (n_resp, n_ref, nf) complex
    responses: List[Dict]               # name, node, direction, units, sensor_type
    references: List[Dict]
    source: str = ""
    points: bool = False                # stepped sine: draw markers
    band: Optional[Tuple[float, float]] = None
    note: str = ""

    def derivatives(self, override: Optional[int] = None) -> np.ndarray:
        """0/1/2 (displacement/velocity/acceleration) per response, from the units or `override`."""
        out = []
        for r in self.responses:
            d = _UNITS.get(r["units"], (None,))[0]
            if d is None:
                d = r.get("derivative")                         # the UFF file's data type
                if d is not None and override is not None:
                    d = override
            if d is None:
                d = 2 if r["sensor_type"].startswith("Accel") else 0
            elif override is not None and r["units"] in _UNITS:
                d = override
            if override is not None and r["sensor_type"] in ("Voltage", "Custom"):
                d = override
            out.append(d)
        return np.array(out, int)


def dof(r: Dict) -> str:
    return f"{r['node']}{r['direction']}"


def sign(r: Dict) -> int:
    """-1 for a motion or force measured along a negative axis (1-X is -(1+X)), else 1. Strain, pressure,
    voltage etc. do not change sign with the direction."""
    vector = (r["units"] in _UNITS or r["units"] in _FORCE or not r["units"] or "derivative" in r
              or r["sensor_type"].startswith(("Accel", "Force")))
    return -1 if vector and r["direction"].startswith("-") else 1


def is_motion(r: Dict) -> bool:
    """A point of a mode shape that is a displacement in SI units (not strain, pressure...)."""
    return bool(r.get("excitation")) or r["units"] in _UNITS


def aligned(r: Dict) -> Dict:
    """The channel as reported in the results: along the positive axis."""
    if sign(r) > 0:
        return dict(r)
    return dict(r, direction="+" + r["direction"][1:], measured_direction=r["direction"])


def label(r: Dict) -> str:
    a = aligned(r)
    return f"{r['name']} ({dof(a)}{', measured ' + r['direction'] if 'measured_direction' in a else ''})"


def _finish(H: Dict[str, np.ndarray], f: np.ndarray):
    """Ascending, unique, positive frequencies where every estimator is finite."""
    f, i = np.unique(np.asarray(f, float), return_index=True)
    ok = f > 0
    H = {k: v[..., i] for k, v in H.items()}
    for v in H.values():
        ok &= np.isfinite(v).all(axis=(0, 1))
    if ok.sum() < 8:
        raise ValueError("Too few FRF frequency lines for a modal fit.")
    return {k: v[..., ok] for k, v in H.items()}, f[ok]


def _from_sets(sets: Sequence[Dict]):
    """UFF 58 sets -> (H (n_resp, n_ref, nf), f, responses, references, note)."""
    sets = [s for s in sets if s.get("type") == 58 and np.iscomplexobj(s.get("data"))
            and int(s.get("func_type", 0)) in (0, 4)]
    if not sets:
        raise ValueError("No FRFs (complex UFF dataset 58) in this file.")

    def end(s, side):
        ent = str(s.get(f"{side}_ent_name", "")).strip()
        node, d = int(s.get(f"{side}_node", 0)), int(s.get(f"{side}_dir", 0))
        ax, dflt = ("ordinate", 1) if side == "rsp" else ("orddenom", 13)
        direction = _DIR_NAME.get(d, "")
        name = ent if ent and ent.upper() != "NONE" else f"{node}{direction}"
        units = str(s.get(f"{ax}_axis_units_lab", "")).strip()
        code = int(s.get(f"{ax}_spec_data_type", dflt) or 0)
        out = {"name": name, "node": node, "direction": direction, "units": "" if units.upper() == "NONE" else units,
               "sensor_type": _type_from_spec(code)}
        if side == "rsp" and code in _SPEC_DERIV:
            out["derivative"] = _SPEC_DERIV[code]
        return out

    def x_key(s):
        x = np.asarray(s["x"], float)
        return x.size, float(f"{x[0]:.6g}"), float(f"{x[-1]:.6g}")
    grid = Counter(x_key(s) for s in sets).most_common(1)[0][0]
    resp, refs, cells = {}, {}, {}
    for s in sets:
        if x_key(s) != grid:
            continue
        o, i = end(s, "rsp"), end(s, "ref")
        ko, ki = (o["name"], o["node"], o["direction"]), (i["name"], i["node"], i["direction"])
        resp.setdefault(ko, o)
        refs.setdefault(ki, i)
        cells[ko, ki] = s
    full = [o for o in resp if all((o, i) in cells for i in refs)]
    if not full:
        raise ValueError("The FRFs do not form a matrix: no response was measured for every reference.")
    H = np.array([[np.asarray(cells[o, i]["data"], complex) for i in refs] for o in full])
    f = np.asarray(cells[full[0], next(iter(refs))]["x"], float)
    skipped = [n for n, k in (("response(s) without every reference", len(resp) - len(full)),
                              ("FRF(s) on a different frequency grid", sum(x_key(s) != grid for s in sets))) if k]
    note = "Skipped: " + ", ".join(skipped) + "." if skipped else ""
    return H, f, [resp[o] for o in full], list(refs.values()), note


def load_run(run: Run) -> FRFData:
    """FRFs of a random or stepped-sine run: recomputed from the time data when stored (as in the
    Data Viewer), else from its UFF files."""
    from .results import band_of
    if run.harmonic or run.pq:
        raise ValueError("This run has no FRFs. Modal fitting needs a random or a stepped-sine run.")
    note, H = "", {}
    if can_recompute(run):
        res, resp, ref = recompute_frf(run, channel_rows(run))
        H = {k: getattr(res, k)[:, None, :] for k in ESTIMATORS}
        f, refs, source = res.freqs, [ref], "recomputed from TDMS"
    else:
        for k in ESTIMATORS:
            if run.uff_sets(k):
                H[k], f, resp, refs, note = _from_sets(run.uff_sets(k))
        source = "stored UFF files"
        if not H:
            raise ValueError("This run has no FRFs (neither time data nor H1/H2/Hv UFF files).")
    H, f = _finish(H, f)
    keys = ("name", "node", "direction", "units", "sensor_type")
    return FRFData(run.name, run.folder, run.base or run.name, f, H, [{k: r[k] for k in keys} for r in resp],
                   [{k: r[k] for k in keys} for r in refs], source, run.stepped, band_of(run), note)


def load_uff(path: str) -> FRFData:
    """Any UFF file with FRFs (dataset 58), one or several references."""
    import pyuff
    d = pyuff.UFF(path).read_sets()
    H, f, resp, refs, note = _from_sets(d if isinstance(d, list) else [d])
    H, f = _finish({"FRF": H}, f)
    if any(r["units"] not in _UNITS and "derivative" not in r and r["sensor_type"] == "Voltage" for r in resp):
        note = (note + " The file does not say what the responses measure: set 'FRF type' (displacement is "
                "assumed).").strip()
    base = os.path.splitext(os.path.basename(path))[0]
    df = np.diff(f)
    return FRFData(base, os.path.dirname(os.path.abspath(path)), base, f, H, resp, refs, "UFF file",
                   df.size > 0 and not np.allclose(df, df[0], rtol=1e-3), None, note)


def save_frfs(path: str, data: FRFData, estimator: str) -> None:
    """Write the FRFs of one estimator with the current labels as UFF 58."""
    import pyuff
    from .config import ChannelConfig
    from .export import _uff_dataset

    def cfg(r):
        return ChannelConfig(name=r["name"], node=int(r["node"]), direction=r["direction"] or "+Z", units=r["units"],
                             sensor_type=r["sensor_type"])
    spec = {d: code for code, d in _SPEC_DERIV.items()}
    sets = []
    for o, r in enumerate(data.responses):
        for i, q in enumerate(data.references):
            s = _uff_dataset(4, data.H[estimator][o, i], data.freqs, cfg(r), cfg(q),
                             f"{estimator} {r['name']} {dof(r)} / {q['name']} {dof(q)}", data.name, "", False,
                             len(sets) + 1)
            for side, x in (("rsp", r), ("ref", q)):
                if not x["direction"]:
                    s[f"{side}_dir"] = 0
            d = _UNITS[r["units"]][0] if r["units"] in _UNITS else r.get("derivative")
            if d is not None:
                s["ordinate_spec_data_type"] = spec[d]
            sets.append(s)
    if os.path.exists(path):
        os.remove(path)
    pyuff.UFF(path).write_sets(sets, mode="overwrite")


def balance(H: np.ndarray, units: Sequence[str]) -> np.ndarray:
    """With responses in different units, scale each unit group to unit RMS, so that none dominates the
    indicator functions and the pole fit only because of its units. One unit: H unchanged."""
    if len(set(units)) < 2:
        return H
    H, u = H.copy(), np.array(units)
    for x in set(units):
        H[u == x] /= np.sqrt(np.mean(np.abs(H[u == x]) ** 2)) or 1.0
    return H


# ============================================================================= mode indicators
def mif(kind: str, H: np.ndarray, deriv: np.ndarray) -> np.ndarray:
    """(n_curves, nf) indicator function of H (n_resp, n_ref, nf)."""
    X = np.moveaxis(H * (1j ** -deriv)[:, None, None], -1, 0)       # phase as for displacement
    if kind in LOG_MIFS:
        return np.linalg.svd(X if kind == "CMIF" else X.imag, compute_uv=False).T
    if kind == "MMIF":
        # eigenvalues of (ReᵀRe) v = λ (ReᵀRe + ImᵀIm) v = squared singular values of the upper part
        # of the orthonormal basis of [Re; Im] (no explicit inverse)
        q = np.linalg.qr(np.concatenate([X.real, X.imag], axis=1))[0]
        return np.linalg.svd(q[:, :X.shape[1]], compute_uv=False)[:, ::-1].T ** 2
    a = np.abs(X)
    return (np.sum(a * np.abs(X.real), axis=(1, 2)) / (np.sum(a ** 2, axis=(1, 2)) + 1e-300))[None]


# ============================================================================= pole solvers
@dataclass
class Poles:
    """All poles of a stabilization diagram, one entry per pole."""
    order: np.ndarray
    f: np.ndarray                       # undamped natural frequency, Hz
    zeta: np.ndarray
    L: np.ndarray                       # (n, n_ref) participation, unit norm
    status: np.ndarray                  # UNSTABLE / FREQ_STABLE / STABLE

    @property
    def size(self) -> int:
        return self.f.size


def model_orders(max_order: int, step: int) -> np.ndarray:
    o = np.arange(step, max_order + 1, step)
    return o[o >= 2]


def _unit_rows(L: np.ndarray) -> np.ndarray:
    """Unit norm, largest component real positive."""
    L = L / (np.linalg.norm(L, axis=1, keepdims=True) + 1e-300)
    big = np.take_along_axis(L, np.argmax(np.abs(L), axis=1)[:, None], axis=1)
    return L * np.conj(big) / (np.abs(big) + 1e-300)


def _reduced_normal(G: np.ndarray, W: np.ndarray, done: int, upto: int) -> None:
    """Eliminate numerator coefficients done…upto−1: G −= Σ_outputs WᵀW over those rows."""
    for k in range(done, upto):
        G -= W[:, k].T @ W[:, k]


def _solve_monic(M: np.ndarray, n: int, ni: int) -> np.ndarray:
    """Denominator coefficients 0…n−1 (n·ni, ni) for a highest coefficient of I."""
    A, B = M[:n * ni, :n * ni], M[:n * ni, n * ni:(n + 1) * ni]
    try:
        return -np.linalg.solve(A, B)
    except np.linalg.LinAlgError:
        return -np.linalg.lstsq(A, B, rcond=None)[0]


def _plscf(H: np.ndarray, w: np.ndarray, orders: np.ndarray):
    """Polyreference least-squares complex frequency (right matrix-fraction model in
    z = exp(−j(ω−ω₀)T), real coefficients). Yields (poles, L) per order."""
    no, ni, nf = H.shape
    P = int(orders[-1])
    w0, T = w[0], np.pi / (w[-1] - w[0])
    X = np.exp(-1j * np.outer(w - w0, T * np.arange(P + 1)))
    R = np.real(X.conj().T @ X)
    Lc = np.linalg.cholesky(R + 1e-13 * nf * np.eye(P + 1))
    G = np.zeros(((P + 1) * ni,) * 2)
    W = np.empty((no, P + 1, (P + 1) * ni))
    for o in range(no):
        Y = -(X[:, :, None] * H[o].T[:, None, :]).reshape(nf, -1)
        G += np.real(Y.conj().T @ Y)
        W[o] = np.linalg.solve(Lc, np.real(X.conj().T @ Y))   # leading rows are valid for every order
        yield (o + 1) / no
    done = 0
    for n in orders:
        n = int(n)
        _reduced_normal(G, W, done, n + 1)
        done = n + 1
        alpha = _solve_monic(G, n, ni)
        C = np.zeros((n * ni, n * ni))
        C[:-ni, ni:] = np.eye((n - 1) * ni)
        C[-ni:] = -alpha.T
        z, V = np.linalg.eig(C)
        s = -np.log(z + 1e-300) / T
        keep = (s.imag > 0) & (s.real < 0)
        yield s[keep] + 1j * w0, V[-ni:, keep].T


def _forsythe(s: np.ndarray, u: np.ndarray, K: int):
    """Polynomials of order 0…K in s (imaginary), times the weights u, orthonormal on the lines s (well
    conditioned at high order). Returns the values (nf, K+1) and the recurrence matrix (K+1, K)."""
    Q, h = np.zeros((s.size, K + 1), complex), np.zeros((K + 1, K))
    Q[:, 0] = u / np.linalg.norm(u)
    for k in range(K):
        v = s * Q[:, k]
        for _ in range(2):                                     # twice: re-orthogonalisation
            c = np.real(Q[:, :k + 1].conj().T @ v)
            v = v - Q[:, :k + 1] @ c
            h[:k + 1, k] += c
        h[k + 1, k] = np.linalg.norm(v)
        Q[:, k + 1] = v / h[k + 1, k]
    return Q, h


def _roots(h: np.ndarray, c: np.ndarray) -> np.ndarray:
    """Roots with Im > 0 and Re < 0 of the polynomial with coefficients (c, 1) in the basis of h."""
    n = c.size
    C = h[:n, :n].copy()
    C[:, -1] -= h[n, n - 1] * c
    p = np.linalg.eigvals(C)
    return p[(p.imag > 0) & (p.real < 0)]


def _rfp(H: np.ndarray, w: np.ndarray, orders: np.ndarray):
    """Rational fraction polynomials in s = jω with real coefficients and a denominator common to all
    FRFs, from the linearised error N - D H in one step. Yields (poles, None) per order."""
    no, ni, nf = H.shape
    P, extra = int(orders[-1]), 2                              # two extra numerator terms: residuals
    Q, h = _forsythe(1j * w / w[-1], np.ones(nf), P + extra)
    G = np.zeros((P + 1, P + 1))
    W = np.empty((no * ni, P + extra + 1, P + 1))
    for j, Hj in enumerate(H.reshape(-1, nf)):
        Y = Hj[:, None] * Q[:, :P + 1]
        G += np.real(Y.conj().T @ Y)
        W[j] = np.real(Q.conj().T @ Y)
        yield (j + 1) / len(W)
    done = 0
    for n in orders:
        n = int(n)
        _reduced_normal(G, W, done, n + 1 + extra)
        done = n + 1 + extra
        yield _roots(h, _solve_monic(G, n, 1)[:, 0]) * w[-1], None


def _irfp(H: np.ndarray, w: np.ndarray, orders: np.ndarray, max_iter: int = 10):
    """Iteratively reweighted RFP (Sanathanan & Koerner, 1963). RFP minimises |N - D H|, which is the
    error of the FRF times |D|: this grows like ω^order and over-weights the high frequencies (and
    under-weights the resonances). Here every pass is divided by the |D| of the pass before, so that
    it converges to the error of the FRF itself, |N/D - H|. Yields (poles, None) per order."""
    nf, extra = H.shape[-1], 2
    X, s = H.reshape(-1, nf), 1j * w / w[-1]
    # FRFs -> their principal components: a model of order n has n + 1 + extra real numerator
    # coefficients, so it cannot describe more independent curves than that
    _, sv, V = np.linalg.svd(np.hstack([X.real, X.imag]), full_matrices=False)
    X = sv[:, None] * (V[:, :nf] + 1j * V[:, nf:])
    for n in orders:
        n = int(n)
        Y, u, old = X[:n + 1 + extra], np.ones(nf), None
        power = np.sum(np.abs(Y) ** 2, axis=0)
        for _ in range(max_iter):
            Q, h = _forsythe(s, u, n + extra)
            D = Q[:, :n + 1]
            G = np.real((D.conj().T * power) @ D)
            Qr = np.vstack([Q.real, Q.imag]).T
            for y in Y:                                        # eliminate the numerators
                B = y[:, None] * D
                R = Qr @ np.vstack([B.real, B.imag])
                G -= R.T @ R
            c = _solve_monic(G, n, 1)[:, 0]
            p = _roots(h, c)
            d = np.abs(D[:, :n] @ c + D[:, n]) / u             # |D(jω)|
            u = 1 / np.maximum(d, 1e-8 * d.max())
            u /= np.sqrt(np.mean(u ** 2))
            q = p[-p.real < 0.2 * np.abs(p)]                   # converged: judged by the lightly damped poles
            if old is not None and q.size == old.size and (
                    not q.size or np.max(np.min(np.abs(q[:, None] - old), axis=1) / np.abs(q)) < 1e-5):
                break
            old = q
        yield p * w[-1], None


def _impulse(H: np.ndarray, w: np.ndarray):
    """Impulse responses (n, n_resp, n_ref) of the band, shifted so that it starts at 0 Hz, and the time
    step. The first samples (the residuals of modes outside the band) and the second half are dropped."""
    dw = np.diff(w)
    if not np.allclose(dw, dw.mean(), rtol=1e-3):
        raise ValueError("This method needs evenly spaced frequency lines. Use PolyMAX, RFP or the frequency-domain "
                         "subspace method for these data.")
    h = np.moveaxis(np.fft.irfft(H, axis=-1), -1, 0)
    return h[2:len(h) // 2], np.pi / (w[-1] - w[0])


def _ptd(H: np.ndarray, w: np.ndarray, orders: np.ndarray):
    """Polyreference time domain; with one reference: least-squares complex exponential (LSCE).
    Linear prediction Σ_k h[n+k] W_k = 0 of the impulse responses. Yields (poles, L) per order."""
    h, T = _impulse(H, w)
    ni, P = H.shape[1], int(orders[-1])
    n_eq = len(h) - P
    if n_eq * H.shape[0] < P * ni:
        raise ValueError("Too few frequency lines for this order: widen the band or lower the maximum order.")
    M = np.zeros(((P + 1) * ni,) * 2)
    for o in range(H.shape[0]):
        x = np.lib.stride_tricks.sliding_window_view(h[:, o], P + 1, axis=0)      # (n_eq, ni, P+1)
        x = np.moveaxis(x, 1, 2).reshape(n_eq, -1)
        M += x.T @ x
    for n in orders:
        n = int(n)
        C = np.zeros((n * ni, n * ni))
        C[:-ni, ni:] = np.eye((n - 1) * ni)
        C[-ni:] = -_solve_monic(M, n, ni).T
        z, V = np.linalg.eig(C)
        s = np.log(z + 1e-300) / T
        keep = (s.imag > 0) & (s.real < 0)
        yield s[keep] + 1j * w[0], V[:ni, keep].T


def _era(H: np.ndarray, w: np.ndarray, orders: np.ndarray):
    """Eigensystem realization: state-space model from the SVD of the block Hankel matrix of the impulse
    responses; the order is the number of states. Yields (poles, L) per order."""
    h, T = _impulse(H, w)
    no, ni = H.shape[:2]
    P = int(orders[-1])
    rows = min(max(int(np.ceil(4 * P / no)), 20), len(h) // 2)
    cols = min(len(h) - rows, 1500 // ni)
    if min(rows * no, cols * ni) < P:
        raise ValueError("Too few frequency lines for this order: widen the band or lower the maximum order.")
    i = np.arange(rows)[:, None] + np.arange(cols)
    hankel = lambda k: h[i + k].transpose(0, 2, 1, 3).reshape(rows * no, cols * ni)
    U, s, Vt = np.linalg.svd(hankel(0), full_matrices=False)
    q = np.sqrt(s[:P] + 1e-300)
    A = (U[:, :P] / q).T @ hankel(1) @ (Vt[:P].T / q)               # leading blocks: the lower orders
    B = q[:, None] * Vt[:P, :ni]
    for n in orders:
        z, V = np.linalg.eig(A[:n, :n])
        p = np.log(z + 1e-300) / T
        keep = (p.imag > 0) & (p.real < 0)
        yield p[keep] + 1j * w[0], np.linalg.lstsq(V, B[:n].astype(complex), rcond=None)[0][keep]


def _fds(H: np.ndarray, w: np.ndarray, orders: np.ndarray):
    """Frequency-domain subspace identification (after McKelvey et al., 1996): state-space model from the
    FRFs themselves, for any frequency spacing; the order is the number of states. Yields (poles, None)."""
    no, ni, nf = H.shape
    P = int(orders[-1])
    T = np.pi / (w[-1] - w[0])
    r = max(int(np.ceil(1.5 * P / no)) + 1, 8)
    if nf * ni < r * (no + ni):
        raise ValueError("Too few frequency lines for this order: widen the band or lower the maximum order.")
    z = np.exp(1j * np.outer(np.arange(r), (w - w[0]) * T))          # (r, nf)
    G = (z[:, None, None, :] * H).reshape(r * no, ni * nf)
    W = (z[:, None, None, :] * np.eye(ni)[:, :, None]).reshape(r * ni, ni * nf)
    G, W = np.hstack([G.real, G.imag]), np.hstack([W.real, W.imag])
    R = np.linalg.qr(np.vstack([W, G]).T, mode="r").T                # LQ: remove what the input explains
    U = np.linalg.svd(R[r * ni:, r * ni:], full_matrices=False)[0]
    for n in orders:
        O = U[:, :n]
        lam = np.linalg.eigvals(np.linalg.lstsq(O[:-no], O[no:], rcond=None)[0])
        p = np.log(lam.astype(complex) + 1e-300) / T
        yield p[(p.imag > 0) & (p.real < 0)] + 1j * w[0], None


_SOLVERS = {"plscf": _plscf, "rfp": _rfp, "irfp": _irfp, "ptd": _ptd, "era": _era, "fds": _fds}


# share of the computing time spent before the first order (typical, for the progress bar)
_SETUP = {"plscf": 0.95, "rfp": 0.5, "irfp": 0.04, "ptd": 0.85, "era": 0.95, "fds": 0.6}


def stabilization(freqs: np.ndarray, H: np.ndarray, deriv: np.ndarray, band: Tuple[float, float], max_order: int,
                  step: int, method: str = "plscf", f_tol: float = 0.01, z_tol: float = 0.05,
                  mac_min: float = 0.95, progress: Optional[Callable[[float], None]] = None) -> Poles:
    """Poles of every model order in `band`. A pole is compared with the closest one of the next lower
    order: FREQ_STABLE if the frequency changed by less than f_tol (relative), STABLE if also the
    damping changed by less than z_tol and, with several references, the participation agrees.
    `progress` is called with the share done, 0…1; an exception raised in it stops the calculation."""
    sel = (freqs >= band[0]) & (freqs <= band[1])
    nf, orders = int(sel.sum()), model_orders(max_order, step)
    if not orders.size:
        raise ValueError("The maximum order must be at least 2 and at least one step.")
    if nf < orders[-1] + 4:
        raise ValueError(f"The band has only {nf} frequency lines: widen it or lower the maximum order "
                         f"(now {orders[-1]}).")
    w, H = 2 * np.pi * freqs[sel], H[..., sel]
    H = H * (1j * w) ** (2 - deriv)[:, None, None]             # fit all responses as acceleration
    scale = np.sqrt(np.mean(np.abs(H) ** 2))
    H = H / (scale or 1.0)
    ni = H.shape[1]
    out = {k: [] for k in ("order", "f", "zeta", "L", "status")}
    last, k = None, 0
    report = progress or (lambda x: None)
    setup, cost = _SETUP[method], np.cumsum(orders ** 1.5)     # high orders take longer
    report(0.0)
    for item in _SOLVERS[method](H, w, orders):
        if isinstance(item, float):                            # share of the set-up done
            report(setup * item)
            continue
        (p, L), n = item, orders[k]
        f = np.abs(p) / (2 * np.pi)
        keep = (f >= band[0]) & (f <= band[1])
        p, f = p[keep], f[keep]
        i = np.argsort(f)
        p, f = p[i], f[i]
        zeta = -p.real / np.abs(p)
        if ni == 1:
            L = np.ones((p.size, 1), complex)
        elif L is not None:
            L = _unit_rows(L[keep][i])
        else:
            L = _participation(H, w, p)
        st = np.zeros(p.size, int)
        if last is not None and last[0].size and p.size:
            j = np.argmin(np.abs(f[:, None] - last[0]) / last[0], axis=1)
            fs = np.abs(f - last[0][j]) / last[0][j] < f_tol
            zs = np.abs(zeta - last[1][j]) < z_tol * last[1][j]
            ms = np.abs(np.sum(L.conj() * last[2][j], axis=1)) ** 2 >= mac_min
            st[fs] = FREQ_STABLE
            st[fs & zs & ms] = STABLE
        last = (f, zeta, L)
        for key, v in zip(out, (np.full(p.size, n), f, zeta, L, st)):
            out[key].append(v)
        report(setup + (1 - setup) * float(cost[k] / cost[-1]))
        k += 1
    return Poles(**{k: np.concatenate(v) for k, v in out.items()})


def _participation(H: np.ndarray, w: np.ndarray, p: np.ndarray) -> np.ndarray:
    """Participation vectors for poles of a common-denominator model: dominant right singular vector of
    each pole's least-squares residue matrix."""
    no, ni, nf = H.shape
    if not p.size:
        return np.zeros((0, ni), complex)
    K = _kernel(w, p, np.ones((p.size, 1)), 2, False, True, True)[0]
    c = _lstsq(K, H.reshape(-1, nf).T)
    R = (c[:p.size] + 1j * c[p.size:2 * p.size]).reshape(p.size, no, ni)
    return _unit_rows(np.linalg.svd(R, full_matrices=False)[2][:, 0, :])


# ============================================================================= mode shapes
def _kernel(w, p, L, d: int, real_modes: bool, lower: bool, upper: bool) -> np.ndarray:
    """(n_ref, nf, n_coef) complex; the coefficients are real numbers. Modes first (real modes: one
    column each; complex: all real parts, then all imaginary parts), then the residuals."""
    s = 1j * w
    ni = L.shape[1]
    if real_modes:
        wr = np.abs(p)
        g = L.T[:, None, :] / (wr ** 2 - w[:, None] ** 2 - 2 * s[:, None] * p.real)
        cols = [g]
    else:
        a = L.T[:, None, :] / (s[:, None] - p)
        b = L.conj().T[:, None, :] / (s[:, None] - p.conj())
        cols = [a + b, 1j * (a - b)]
    eye = np.eye(ni)[:, None, :]
    for on, shape in ((lower, -1 / w ** 2), (upper, np.ones_like(w))):
        if on:
            r = shape[:, None] * eye
            cols += [r, 1j * r]
    return np.concatenate(cols, axis=2) * (s ** d)[:, None]


def _lstsq(K: np.ndarray, B: np.ndarray) -> np.ndarray:
    """Real least-squares solution of complex K x = B, columns scaled for conditioning."""
    A = np.concatenate([K.real, K.imag])
    n = np.linalg.norm(A, axis=0)
    n[n == 0] = 1.0
    return np.linalg.lstsq(A / n, np.concatenate([B.real, B.imag]), rcond=1e-10)[0] / n[:, None]


def real_participation(L: np.ndarray) -> np.ndarray:
    """Rotate every (complex) participation vector to its best real line and drop the rest."""
    th = 0.5 * np.angle(np.sum(L ** 2, axis=1, keepdims=True))
    return np.real(L * np.exp(-1j * th))


@dataclass
class Fit:
    f: np.ndarray                       # (n,) Hz
    zeta: np.ndarray
    points: List[Dict]                  # the rows of shapes: the responses, or the references (roving hammer)
    shapes: np.ndarray                  # (n_points, n) SI-scaled; real modes: zero imaginary part
    scaled: np.ndarray                  # (n,) bool: mass-normalised through a drive point
    mpc: np.ndarray                     # (n,) modal phase collinearity, 0…1
    synth: np.ndarray                   # (n_resp, n_ref, nf), NaN outside the fitted bands
    quality: np.ndarray                 # (n_resp, n_ref) 1 − Σ|H−Ĥ|²/Σ|H|² over the fitted bands
    total: float = float("nan")
    note: str = ""                      # about the scaling
    bands: List[Tuple[float, float]] = field(default_factory=list)


def merge_bands(bands: Sequence[Tuple[float, float]]) -> List[Tuple[float, float]]:
    out: List[List[float]] = []
    for a, b in sorted(bands):
        if out and a <= out[-1][1]:
            out[-1][1] = max(out[-1][1], b)
        else:
            out.append([a, b])
    return [tuple(x) for x in out]


def fit_modes(freqs: np.ndarray, H: np.ndarray, deriv: np.ndarray, f, zeta, L, bands, responses: List[Dict],
              references: List[Dict], real_modes: bool = False, lower: bool = True, upper: bool = True) -> Fit:
    """Least-squares mode shapes for the chosen poles (f, zeta, L (n, n_ref)). Each pole is fitted over
    its own band; overlapping bands are merged and separate bands are fitted independently, each with
    its own residuals. With more references than responses (roving hammer) L is only the starting value:
    A and L are then fitted in turn."""
    f, zeta = np.asarray(f, float), np.asarray(zeta, float)
    n, (no, ni, nf) = f.size, H.shape
    w_n = 2 * np.pi * f
    p = w_n * (-zeta + 1j * np.sqrt(1 - zeta ** 2))
    L = np.array(L, complex).reshape(n, ni)
    if real_modes:
        L = real_participation(L).astype(complex)
    rove = _roving(responses, references)
    A = np.zeros((no, n), complex)
    synth = np.full(H.shape, np.nan + 0j)
    merged = merge_bands(bands)
    for lo, hi in merged:
        sel = (freqs >= lo) & (freqs <= hi)
        m = np.array([lo <= b[0] and b[1] <= hi for b in bands])
        if not sel.any():
            continue
        w, k = 2 * np.pi * freqs[sel], int(m.sum())
        coef = lambda c: (c[:k] if real_modes else c[:k] + 1j * c[k:2 * k])
        for _ in range(3 if rove else 0):
            for d in np.unique(deriv):
                o = np.flatnonzero(deriv == d)
                K = _kernel(w, p[m], L[m], int(d), real_modes, lower, upper).reshape(ni * w.size, -1)
                A[np.ix_(o, m)] = coef(_lstsq(K, np.moveaxis(H[o][..., sel], 0, -1).reshape(ni * w.size, -1))).T
            size = np.sqrt(np.mean(np.abs(H[..., sel]) ** 2, axis=(1, 2)))[:, None, None] + 1e-300
            K = np.empty((no, w.size, 0))
            for d in np.unique(deriv):                         # the same with responses and references swapped
                x = _kernel(w, p[m], A[:, m].T, int(d), real_modes, lower, upper)
                K = np.zeros_like(x) if not K.size else K
                K[deriv == d] = x[deriv == d]
            c = _lstsq((K / size).reshape(no * w.size, -1), np.moveaxis(H[..., sel] / size, 1, -1).reshape(-1, ni))
            L[m] = _unit_rows(coef(c).astype(complex))
            if real_modes:
                L[m] = L[m].real
        for d in np.unique(deriv):
            o = np.flatnonzero(deriv == d)
            K = _kernel(w, p[m], L[m], int(d), real_modes, lower, upper).reshape(ni * w.size, -1)
            B = np.moveaxis(H[o][..., sel], 0, -1).reshape(ni * w.size, o.size)
            c = _lstsq(K, B)
            A[np.ix_(o, m)] = coef(c).T
            synth[np.ix_(o, np.arange(ni), sel)] = np.moveaxis((K @ c).reshape(ni, w.size, o.size), -1, 0)
    ok = np.isfinite(synth[0, 0])
    err = np.sum(np.abs(H[..., ok] - synth[..., ok]) ** 2, axis=-1)
    ref = np.sum(np.abs(H[..., ok]) ** 2, axis=-1) + 1e-300
    points, shapes, scaled, note = _scale(A, L, p, real_modes, responses, references)
    return Fit(f, zeta, points, shapes, scaled, mpc(L.T if rove else A), synth, 1 - err / ref,
               float(1 - np.mean(err / ref)), note, merged)


def refine_poles(freqs: np.ndarray, H: np.ndarray, deriv: np.ndarray, f, zeta, L, bands, real_modes: bool = False,
                 lower: bool = True, upper: bool = True):
    """Nonlinear least squares: adjust f and ζ of all chosen poles together so that the synthesized FRFs
    match the measured ones best; the shapes and residuals are re-solved in every step (variable
    projection), the participation is kept. Returns (f, zeta)."""
    from scipy.optimize import least_squares
    f, zeta = np.array(f, float), np.array(zeta, float)
    L = np.asarray(L, complex).reshape(f.size, H.shape[1])
    if real_modes:
        L = real_participation(L).astype(complex)
    for lo, hi in merge_bands(bands):
        sel = (freqs >= lo) & (freqs <= hi)
        m = np.flatnonzero([lo <= b[0] and b[1] <= hi for b in bands])
        w, f0, z0 = 2 * np.pi * freqs[sel], f[m], zeta[m]
        groups = []
        for d in np.unique(deriv):
            B = np.moveaxis(H[deriv == d][..., sel], 0, -1).reshape(H.shape[1] * w.size, -1)
            groups.append((int(d), B))
        size = np.sqrt(sum(np.sum(np.abs(B) ** 2) for _, B in groups)) or 1.0

        def unpack(x):                                  # f in half-bandwidths, ζ logarithmic
            return f0 * (1 + z0 * x[:m.size]), z0 * np.exp(x[m.size:])

        def residual(x):
            fx, zx = unpack(x)
            p = 2 * np.pi * fx * (-zx + 1j * np.sqrt(1 - zx ** 2))
            out = []
            for d, B in groups:
                K = _kernel(w, p, L[m], d, real_modes, lower, upper).reshape(B.shape[0], -1)
                e = (K @ _lstsq(K, B) - B).ravel() / size
                out += [e.real, e.imag]
            return np.concatenate(out)
        res = least_squares(residual, np.zeros(2 * m.size), bounds=(-3, 3), max_nfev=25, xtol=1e-7, ftol=1e-9)
        f[m], zeta[m] = unpack(res.x)
    return f, zeta


def _roving(responses: List[Dict], references: List[Dict]) -> bool:
    """More excitation than response points (roving hammer): the shapes are read at the excitation points."""
    return len(references) > len(responses) and len({r["units"] for r in references}) == 1


def _modes(r) -> str:
    return ("Mode " if len(r) == 1 else "Modes ") + ", ".join(str(k + 1) for k in r)


def _scale(A, L, p, real_modes, responses, references):
    """Shapes in SI units along the positive axes, from the residues A Lᵀ (channels measured along a
    negative axis are multiplied by -1). By reciprocity A and L are the same shape at the responses and at
    the references; all drive points (response and reference at the same node and axis) together give the
    factor between them, and so the mass-normalised shape φ in 1/√kg. Without one the largest component is 1.
    Returns (points, shapes (n_points, n), scaled (n,), note)."""
    a = A * np.array([sign(r) * _UNITS.get(r["units"], (0, 1.0))[1] for r in responses])[:, None]
    # φ_o φ_i: real modes A L; complex modes 2jω_d A L (equal for proportional damping)
    b = (L / np.array([sign(r) * _FORCE.get(r["units"], 1.0) for r in references])).T
    b = b * (1.0 if real_modes else 2j * p.imag)
    resp, refs = [aligned(r) for r in responses], [dict(aligned(r), excitation=True) for r in references]
    rove, n = _roving(responses, references), p.size
    pairs = [(o, i) for o, r in enumerate(resp) for i, q in enumerate(refs)
             if r["direction"] and dof(r) == dof(q)
             and (r["units"] in _UNITS or not r["units"] or "derivative" in r)]
    dps = [(o, i) for o, i in pairs if resp[o]["units"] in _UNITS and refs[i]["units"] in _FORCE]
    points, out, scaled, notes = (refs if rove else resp), (b if rove else a).copy(), np.zeros(n, bool), []
    if dps:
        at = ", ".join(dict.fromkeys(dof(resp[o]) for o, _ in dps))
        o, i = (np.array(x) for x in zip(*dps))
        if rove:                                               # sensors at points that were not excited
            hit = {dof(q) for q in refs}
            extra = [k for k, r in enumerate(resp) if r["units"] in _UNITS and dof(r) not in hit]
            points, out = refs + [resp[k] for k in extra], np.vstack([b, a[extra]])
        flipped, odd = [], []
        for r in range(n):
            x, y = a[o, r], b[i, r]
            v = np.sum(x * y)                                  # Σ φ², real and positive for a drive point
            if not abs(v):
                continue
            if v.real < 0:
                y, v = -y, -v
                flipped.append(r)
            if abs(np.angle(v)) > np.pi / 4:
                odd.append(r)
            al = np.sqrt(np.sum(x.conj() * y + 0j) / np.sum(np.abs(x) ** 2))         # least squares: al x = y / al
            k = np.argmax(np.abs(x))
            al = al if (al * x[k]).real >= 0 else -al
            if rove:
                out[:len(refs), r] = b[:, r] * (-1 if r in flipped else 1) / al
                out[len(refs):, r] = a[extra, r] * al
            else:
                out[:, r] = a[:, r] * al
            scaled[r] = True
        sure = [r for r in flipped if r not in odd]
        if sure:
            who = "All modes" if len(sure) == n else _modes(sure)
            notes.append(f"{who}: sensor and force have opposite signs at the drive point {at}, which contradicts the "
                         "labels. The sign was corrected; check the directions in Labels… (did the hammer push towards "
                         "the negative axis?).")
        if odd:
            notes.append(f"{_modes(odd)}: the phase at the drive point {at} is more than 45° off, so the mass "
                         "normalisation is uncertain (noise, a weak mode there, or a wrong FRF type).")
    elif pairs:
        r, q = resp[pairs[0][0]], refs[pairs[0][1]]
        bad = r if r["units"] not in _UNITS else q
        notes.append(f"Drive point {dof(r)} found, but the unit '{bad['units']}' of {bad['name']} is unknown: shapes are "
                     "scaled to a maximum of 1.")
    else:
        notes.append("No response at the node and axis of a reference (drive point): shapes are scaled to a maximum of 1.")
    for r in np.flatnonzero(~scaled):
        out[:, r] = out[:, r] / (out[np.argmax(np.abs(out[:, r])), r] or 1.0)
    return points, out, scaled, " ".join(notes)


def mpc(A: np.ndarray) -> np.ndarray:
    """Modal phase collinearity of every column: 1 = all points in or out of phase (a normal mode)."""
    xx, yy, xy = np.sum(A.real ** 2, 0), np.sum(A.imag ** 2, 0), np.sum(A.real * A.imag, 0)
    return ((xx - yy) ** 2 + 4 * xy ** 2) / ((xx + yy) ** 2 + 1e-300)


# ============================================================================= saving
def save_model(path: str, data: FRFData, resp_idx: Sequence[int], estimator: str, fit: Fit, poles: List[Dict],
               settings: Dict) -> List[str]:
    """Write <path>.json (complete, re-readable with load_model), .csv (one row per mode and response)
    and .uff (mode shapes, dataset 55). Returns the files written."""
    import datetime as _dt
    from . import __version__
    stem = os.path.splitext(path)[0]
    resp = [aligned(data.responses[i]) for i in resp_idx]
    model = {
        "format": "pymodalshaker modal model", "version": 2, "app_version": __version__,
        "created": _dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "source": {"name": data.name, "folder": data.folder, "frfs": data.source, "estimator": estimator},
        "settings": settings, "fit_quality": fit.total, "fitted_bands_Hz": fit.bands,
        "scaling": "The rows of the shapes are the points (excitation: read at a force by reciprocity). "
                   "mass_normalized: shape in SI units, 1/sqrt(kg) for motion responses; otherwise the largest "
                   "component is 1. Complex shapes satisfy phi_o*phi_i = 2j*w_d*residue. Channels with a measured_direction were "
                   "measured along that negative axis and are given here along the positive one.",
        "points": fit.points, "responses": resp, "references": [aligned(r) for r in data.references],
        "modes": [{"frequency_Hz": float(fit.f[r]), "damping_ratio": float(fit.zeta[r]), "mpc": float(fit.mpc[r]),
                   "mass_normalized": bool(fit.scaled[r]), "method": q["method"], "order": int(q["order"]),
                   "refined": bool(q.get("refined")),
                   "band_Hz": list(q["band"]), "shape_re": fit.shapes[:, r].real.tolist(),
                   "shape_im": fit.shapes[:, r].imag.tolist()} for r, q in enumerate(poles)]}
    files = [stem + ".json", stem + ".csv"]
    with open(files[0], "w", encoding="utf-8") as fh:
        json.dump(model, fh, indent=2, ensure_ascii=False)
    with open(files[1], "w", newline="", encoding="utf-8") as fh:
        wr = csv.writer(fh)
        wr.writerow(["mode", "frequency_Hz", "damping_percent", "mpc", "mass_normalized", "point", "node",
                     "direction", "shape_re", "shape_im", "shape_abs", "shape_phase_deg"])
        for r in range(fit.f.size):
            for o, q in enumerate(fit.points):
                z = fit.shapes[o, r]
                wr.writerow([r + 1, f"{fit.f[r]:.8g}", f"{100 * fit.zeta[r]:.6g}", f"{fit.mpc[r]:.5f}",
                             int(fit.scaled[r]), q["name"], q["node"], q["direction"], f"{z.real:.8g}",
                             f"{z.imag:.8g}", f"{abs(z):.8g}", f"{np.degrees(np.angle(z)):.5g}"])
    if _write_uff55(stem + ".uff", fit, fit.points, bool(settings.get("real_modes")), data.name):
        files.append(stem + ".uff")
    return files


def load_model(path: str) -> Dict:
    """A saved modal model (JSON); adds 'shapes' (n_points, n_modes) complex, 'f' and 'zeta' arrays."""
    with open(path, encoding="utf-8") as fh:
        m = json.load(fh)
    m.setdefault("points", m["responses"])                     # version 1
    m["shapes"] = np.array([np.array(q["shape_re"]) + 1j * np.array(q["shape_im"]) for q in m["modes"]]).T
    m["f"] = np.array([q["frequency_Hz"] for q in m["modes"]])
    m["zeta"] = np.array([q["damping_ratio"] for q in m["modes"]])
    return m


def _write_uff55(path: str, fit: Fit, resp: List[Dict], real_modes: bool, name: str) -> bool:
    """Mode shapes of the motion responses, X/Y/Z per node in the global directions; several responses at
    one node and axis are averaged."""
    import pyuff
    use = [(o, r) for o, r in enumerate(resp) if r["direction"] in DIRECTION_CODE
           and (is_motion(r) or r["sensor_type"].startswith("Accel"))]
    if os.path.exists(path):
        os.remove(path)
    if not use:
        return False
    nodes = sorted({r["node"] for _, r in use})
    sets = []
    for k in range(fit.f.size):
        v, count = np.zeros((3, len(nodes)), complex), np.zeros((3, len(nodes)))
        for o, r in use:
            c = DIRECTION_CODE[r["direction"]]
            at = abs(c) - 1, nodes.index(r["node"])
            v[at] += np.sign(c) * fit.shapes[o, k]
            count[at] += 1
        v /= np.maximum(count, 1)
        wn, z = 2 * np.pi * fit.f[k], fit.zeta[k]
        d = dict(type=55, id1=f"Mode {k + 1}: {fit.f[k]:.4f} Hz, {100 * z:.4f} % damping", id2=name[:80],
                 id3="pymodalshaker modal fit", id4="", id5="", model_type=1, data_ch=2, spec_data_type=8,
                 data_type=2 if real_modes else 5, n_data_per_node=3, load_case=1, mode_n=k + 1,
                 node_nums=np.array(nodes))
        if real_modes:
            d.update(analysis_type=2, freq=fit.f[k], modal_m=1.0 if fit.scaled[k] else 0.0, modal_damp_vis=z,
                     modal_damp_his=0.0, r1=v[0].real, r2=v[1].real, r3=v[2].real)
        else:
            p = wn * (-z + 1j * np.sqrt(1 - z ** 2))
            a = 2j * p.imag if fit.scaled[k] else 0j
            d.update(analysis_type=3, eig=p, modal_a=a, modal_b=-p * a, r1=v[0], r2=v[1], r3=v[2])
        sets.append(d)
    pyuff.UFF(path).write_sets(sets, mode="overwrite")
    return True
