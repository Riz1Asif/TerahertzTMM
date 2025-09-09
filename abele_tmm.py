# abele_tmm.py
# Normal-incidence Abeles/Heavens TMM for an arbitrary N-layer stack (air → layers → air).
# Time convention: e^{-i ω t}. Loss via n~ = n - i κ with α = (4π f / c) κ.

from __future__ import annotations
from dataclasses import dataclass
from typing import Callable, Sequence, Tuple, Union
import numpy as np
import itertools
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
c0 = 299_792_458.0  # m/s

Number = Union[int, float]
ArrayLike = Union[np.ndarray, Sequence[float]]
Fn = Callable[[np.ndarray], np.ndarray]

# -------------------- helpers --------------------

def alpha_cm1_to_kappa(alpha_cm1: ArrayLike, f_Hz: np.ndarray) -> np.ndarray:
    """Convert intensity absorption α [cm^-1] to extinction coefficient κ(f)."""
    f = np.asarray(f_Hz, float)
    alpha_m1 = np.asarray(alpha_cm1, float) * 100.0  # cm^-1 -> m^-1
    kappa = np.zeros_like(f, float)
    nz = f > 0
    kappa[nz] = alpha_m1[nz] * c0 / (4.0 * np.pi * f[nz])
    return kappa

def complex_n_heavens(n_real: ArrayLike, alpha_cm1: ArrayLike, f_Hz: np.ndarray) -> np.ndarray:
    """
    Complex refractive index in the Abeles/Heavens convention (e^{-i ω t}):
    n~(f) = n(f) - i κ(f) so fields decay in lossy media.
    """
    n_real = np.asarray(n_real, float)
    kappa = alpha_cm1_to_kappa(alpha_cm1, f_Hz)
    return n_real - 1j * kappa

def _as_fn(spec: Union[Number, Tuple[np.ndarray, np.ndarray], Fn]) -> Fn:
    """
    Normalize a 'spec' (scalar | (f_grid, vals) | callable) into a function f->array.
    - If complex input is provided, interpolation is done on real and imag parts.
    """
    if callable(spec):
        return spec
    if isinstance(spec, tuple) and len(spec) == 2:
        f_grid, vals = spec
        f_grid = np.asarray(f_grid, float)
        vals = np.asarray(vals)
        def _fn(f: np.ndarray) -> np.ndarray:
            if np.iscomplexobj(vals):
                re = np.interp(f, f_grid, np.real(vals), left=np.real(vals[0]), right=np.real(vals[-1]))
                im = np.interp(f, f_grid, np.imag(vals), left=np.imag(vals[0]), right=np.imag(vals[-1]))
                return re + 1j*im
            return np.interp(f, f_grid, vals, left=vals[0], right=vals[-1])
        return _fn
    # scalar
    def _const(f: np.ndarray) -> np.ndarray:
        return np.full_like(f, spec, dtype=float)
    return _const

# -------------------- data model --------------------

@dataclass
class Layer:
    """
    Homogeneous layer with thickness d_m (meters), real index n(f), and absorption α(f) in cm^-1.
    n and α can be:
      - a scalar
      - a tuple (f_grid_Hz, values) to be interpolated
      - a callable fn(f_Hz)->array
    """
    name: str
    d_m: float
    n: Union[Number, Tuple[np.ndarray, np.ndarray], Fn]
    alpha_cm1: Union[Number, Tuple[np.ndarray, np.ndarray], Fn] = 0.0

    def n_real(self, f_Hz: np.ndarray) -> np.ndarray:
        return _as_fn(self.n)(f_Hz)

    def alpha(self, f_Hz: np.ndarray) -> np.ndarray:
        return _as_fn(self.alpha_cm1)(f_Hz)

    def n_tilde(self, f_Hz: np.ndarray) -> np.ndarray:
        return complex_n_heavens(self.n_real(f_Hz), self.alpha(f_Hz), f_Hz)

# -------------------- Abeles TMM core (normal incidence) --------------------

def _layer_matrix(n_tilde: np.ndarray, d_m: float, f_Hz: np.ndarray):
    """
    Single-layer characteristic matrix (E,H basis):
      β = ω n~ d / c, q = n~
      M = [[cosβ, i sinβ / q],
           [i q sinβ, cosβ]]
    """
    beta = 2*np.pi*f_Hz * n_tilde * d_m / c0
    cosb, sinb = np.cos(beta), np.sin(beta)
    q = n_tilde
    M11 = cosb
    M12 = 1j * sinb / q
    M21 = 1j * q * sinb
    M22 = cosb
    return M11, M12, M21, M22

def _cascade(MA, MB):
    A11,A12,A21,A22 = MA
    B11,B12,B21,B22 = MB
    return (A11*B11 + A12*B21,
            A11*B12 + A12*B22,
            A21*B11 + A22*B21,
            A21*B12 + A22*B22)

def build_global_matrix(f_Hz: np.ndarray, layers: Sequence[Layer]):
    """Global characteristic matrix for the stack."""
    M = (np.ones_like(f_Hz, complex),
         np.zeros_like(f_Hz, complex),
         np.zeros_like(f_Hz, complex),
         np.ones_like(f_Hz, complex))
    total_d = 0.0
    for L in layers:
        M = _cascade(M, _layer_matrix(L.n_tilde(f_Hz), L.d_m, f_Hz))
        total_d += L.d_m
    return M, total_d

def tmm_transmission(
    f_Hz: np.ndarray,
    layers: Sequence[Layer],
    n0: Union[Number, ArrayLike] = 1.0,
    nS: Union[Number, ArrayLike] = 1.0,
    compensate_air_phase: bool = False,
) -> np.ndarray:
    """
    Field transmission t(f) = 2 n0 / (n0 M11 + n0 nS M12 + M21 + nS M22).
    If compensate_air_phase=True, multiply by exp(-i ω L / c) (air of same total thickness).
    """
    n0 = np.asarray(n0) + 0.0*f_Hz
    nS = np.asarray(nS) + 0.0*f_Hz
    M, total_d = build_global_matrix(f_Hz, layers)
    M11,M12,M21,M22 = M
    t = 2.0*n0 / (n0*M11 + n0*nS*M12 + M21 + nS*M22)
    if compensate_air_phase:
        t *= np.exp(-1j * 2*np.pi*f_Hz * (total_d / c0))
    return t

def to_power_T(t_amp: np.ndarray, n0=1.0, nS=1.0) -> np.ndarray:
    """Power (intensity) transmission. For air→air this is simply |t|^2."""
    n0 = np.asarray(n0); nS = np.asarray(nS)
    return (np.real(nS)/np.real(n0)) * np.abs(t_amp)**2

# -------------------- Classical FP (single layer) --------------------

def fabry_perot_single_layer(
    f_Hz: np.ndarray,
    d_m: float,
    n1_tilde: np.ndarray,
    n0: Union[Number, ArrayLike] = 1.0,
    nS: Union[Number, ArrayLike] = 1.0,
) -> np.ndarray:
    """
    Classical analytic FP transmission for a single slab between n0 and nS:
      β = ω n~ d / c
      r01 = (n0-n1)/(n0+n1), r12 = (n1-nS)/(n1+nS)
      t01 = 2 n0/(n0+n1),    t12 = 2 n1/(n1+nS)
      t   = (t01 t12 e^{iβ}) / (1 + r01 r12 e^{2iβ})
    Uses the same e^{-i ω t} convention as the Abeles matrix above.
    """
    n0 = np.asarray(n0) + 0.0*f_Hz
    nS = np.asarray(nS) + 0.0*f_Hz
    beta = 2*np.pi*f_Hz * n1_tilde * d_m / c0
    r01 = (n0 - n1_tilde) / (n0 + n1_tilde)
    r12 = (n1_tilde - nS) / (n1_tilde + nS)
    t01 = 2.0 * n0 / (n0 + n1_tilde)
    t12 = 2.0 * n1_tilde / (n1_tilde + nS)
    return (t01 * t12 * np.exp(1j*beta)) / (1.0 + r01*r12*np.exp(2j*beta))

# -------------------- Visualization --------------------

def visualize_stack(
    layers,
    unit: str = "mm",
    ax=None,
    figsize=(9, 1.8),
    colors=None,
    hatches=None,
    show_labels: bool = True,
    f_Hz=None,                 # if set, annotate n(f) and α(f)
    label_inside: bool = True, # place text inside rectangles
):
    """
    Draw the layer stack as adjacent rectangles (normal incidence view).
    - layers: sequence of Layer (from abele_tmm) or objects with .name and .d_m (meters).
              If f_Hz is provided, each layer is expected to have .n_real(f_Hz) and .alpha(f_Hz).
    - unit:   "m" | "mm" | "um"  — controls the x-axis scale.
    - f_Hz:   optional frequency (scalar). If given, annotate n(f) and α(f) [cm^-1].
    """
    # --- unit scaling ---
    unit = unit.lower()
    scale = {"m": 1.0, "mm": 1e3, "um": 1e6}[unit]
    unit_str = {"m": "m", "mm": "mm", "um": "µm"}[unit]

    # --- defaults for colors/hatches ---
    if colors is None:
        # cycle through Matplotlib default color cycle
        colors = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    if hatches is None:
        hatches = ["/", "\\", "x", "-", "|", "+", "o", ".", "*"]

    color_cyc  = itertools.cycle(colors)
    hatch_cyc  = itertools.cycle(hatches)

    # --- accumulate widths (in chosen unit) ---
    widths = [L.d_m * scale for L in layers]
    total = sum(widths)
    x_edges = [0.0]
    for w in widths:
        x_edges.append(x_edges[-1] + w)

    # --- set up axes ---
    if ax is None:
        fig, ax = plt.subplots(figsize=figsize)
    ax.set_xlim(0, max(total, 1e-12))
    ax.set_ylim(0, 1)
    ax.set_yticks([])
    ax.set_xlabel(f"Thickness ({unit_str})")
    ax.set_title("Layer stack")

    # --- draw rectangles ---
    for i, (L, x0, x1) in enumerate(zip(layers, x_edges[:-1], x_edges[1:])):
        width = x1 - x0
        clr   = next(color_cyc)
        hch   = next(hatch_cyc)

        rect = Rectangle((x0, 0), width, 1, facecolor=clr, edgecolor="k", hatch=hch, lw=1.0)
        ax.add_patch(rect)

        if show_labels:
            # label string
            base = f"{L.name}\n{L.d_m*scale:.3g} {unit_str}"
            if f_Hz is not None and hasattr(L, "n_real") and hasattr(L, "alpha"):
                try:
                    n = np.squeeze(L.n_real(np.atleast_1d(f_Hz)))[()]
                    a = np.squeeze(L.alpha(np.atleast_1d(f_Hz)))[()]
                    base += f"\n n≈{np.real(n):.3f}"
                    if np.imag(n) != 0:
                        base += f"  κ≈{np.imag(n):.3g}"
                    base += f"  α≈{a:.3g} cm⁻¹"
                except Exception:
                    pass

            if label_inside:
                ax.text(x0 + 0.5*width, 0.5, base,
                        ha="center", va="center", fontsize=9, color="k")
            else:
                ax.text(x0, 1.03, base, ha="left", va="bottom", fontsize=9, rotation=0)

    # --- total thickness annotation ---
    ax.text(total, -0.08, f"Total: {total:.3g} {unit_str}", ha="right", va="top", fontsize=9)
    ax.set_aspect("auto")
    ax.margins(x=0.02)

    return ax
