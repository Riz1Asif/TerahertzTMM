
# thz_tmm_forward.py
# Forward model for THz TDS through stratified media (normal incidence).
# v0.1 - single layer ready; Abeles matrix (N layers) provided (normal incidence).
# Author: ChatGPT (GPT-5 Thinking)
#
# Public API (stable for this minor version):
#   fft_tds(t_s, E_t, pad_factor=2, window=('tukey', 0.1))
#   ifft_tds(f_Hz, E_f)  -> reconstruct real time waveform (uses irfft)
#   alpha_cm1_to_kappa(alpha_cm1, f_Hz)
#   slab_t_field(f_Hz, n_complex, d_m, n_in=1.0, n_out=1.0, fp=True)
#   abeles_t_field(f_Hz, n_list, d_list, n_in=1.0, n_out=1.0)
#   predict_sample_tds(t_s, Eref_t, d_m, n=None, alpha_cm1=None, n_complex=None,
#                      n_in=1.0, n_out=1.0, use_abeles=False, fp=True,
#                      pad_factor=2, window=('tukey',0.1), clip_band_THz=(0.1, 2.0))
#
# Notes:
# - Normal incidence only (s==p). Non-magnetic media (mu approx mu0).
# - Complex refractive index: n_complex = n + i kappa. If alpha (cm^-1) provided,
#   we convert via kappa = alpha_m * c / (4*pi*f), with alpha_m in m^-1.
# - 'fp' switch in slab_t_field controls Fabry-Perot multipath: True (full), False (first-pass only).
# - For Abeles (N-layers) FP is inherent; 'use_abeles=False' defaults to the closed-form single-slab.
# - Intensity transmission (power) is T_int = (n_out/n_in) * |t|^2 (normal incidence, admittance convention).
#
# License: MIT
#
# Example (single slab, constant n and alpha):
# >>> import numpy as np
# >>> from thz_tmm_forward import predict_sample_tds, fft_tds
# >>> # Build a synthetic reference pulse (Gaussian) in time:
# >>> t = np.linspace(-20e-12, 20e-12, 4000)  # 40 ps window
# >>> Eref = np.exp(-((t)/1.5e-12)**2) * np.cos(2*np.pi*0.8e12*t)  # ~0.8 THz carrier
# >>> # Material: n=1.7, alpha=5 cm^-1, thickness d=4 mm
# >>> out = predict_sample_tds(t, Eref, d_m=4e-3, n=1.7, alpha_cm1=5.0, fp=True)
# >>> E_sam_t = out['Esam_t']
# >>> f_Hz = out['f_Hz']; T_field = out['t_field']; T_int = out['T_intensity']; tau_g = out['group_delay_s']
#
import numpy as np

# ---- Constants ----
C0 = 299_792_458.0  # m/s
TWOPI = 2.0 * np.pi

# ---- Windows ----
def _window_array(N, spec=('tukey', 0.1)):
    if spec is None:
        return np.ones(N)
    kind, *params = spec if isinstance(spec, (list, tuple)) else (spec,)
    kind = kind.lower()
    if kind == 'tukey':
        alpha = params[0] if params else 0.1
        if alpha <= 0:
            return np.ones(N)
        if alpha >= 1.0:
            # Hann window
            n = np.arange(N)
            return 0.5*(1 - np.cos(TWOPI*n/(N-1)))
        w = np.ones(N)
        edge = int(alpha*(N-1)/2.0)
        n = np.arange(N)
        if edge > 0:
            # Rising edge
            n1 = np.arange(0, edge+1)
            w[n1] = 0.5*(1 + np.cos(np.pi*(2*n1/(alpha*(N-1)) - 1)))
            # Falling edge
            n2 = np.arange(N-edge, N)
            k = np.arange(0, len(n2))
            w[n2] = 0.5*(1 + np.cos(np.pi*(2*(N-1-n2)/(alpha*(N-1)) - 1)))
        return w
    elif kind in ('hann','hanning'):
        n = np.arange(N)
        return 0.5*(1 - np.cos(TWOPI*n/(N-1)))
    elif kind == 'hamming':
        n = np.arange(N)
        return 0.54 - 0.46*np.cos(TWOPI*n/(N-1))
    elif kind == 'blackman':
        n = np.arange(N)
        return 0.42 - 0.5*np.cos(TWOPI*n/(N-1)) + 0.08*np.cos(2*TWOPI*n/(N-1))
    else:
        return np.ones(N)

# ---- FFT utilities (rfft/irfft pipeline) ----
def fft_tds(t_s, E_t, pad_factor=2, window=('tukey', 0.1)):
    """
    Compute single-sided spectrum via rFFT from time-domain THz TDS.
    Returns dict with f_Hz (>=0), E_f (complex), dt, df.
    - Applies optional window, then zero-pads by 'pad_factor' (>=1).
    - Uses np.fft.rfft so E_f is length Nfft//2 + 1.
    """
    t = np.asarray(t_s).astype(float)
    E = np.asarray(E_t).astype(float)
    if t.ndim != 1 or E.ndim != 1 or t.size != E.size:
        raise ValueError("t_s and E_t must be 1D arrays of equal length.")
    dt = float(np.mean(np.diff(t)))
    if not np.allclose(np.diff(t), dt, rtol=1e-6, atol=1e-15):
        # Nonuniform sampling warning - proceed anyway
        pass
    N = t.size
    w = _window_array(N, window)
    Ew = E * w
    # zero pad
    pad_factor = max(1, int(pad_factor))
    Nfft = int(2**int(np.ceil(np.log2(N*pad_factor))))
    E_pad = np.zeros(Nfft, dtype=float)
    E_pad[:N] = Ew
    # rfft
    E_f = np.fft.rfft(E_pad)
    f_Hz = np.fft.rfftfreq(Nfft, d=dt)
    df = f_Hz[1] - f_Hz[0] if f_Hz.size > 1 else 0.0
    return {'f_Hz': f_Hz, 'E_f': E_f, 'dt': dt, 'df': df, 'Nfft': Nfft}

def ifft_tds(f_Hz, E_f):
    """
    Inverse rFFT to time-domain real signal.
    Assumes f_Hz corresponds to rfftfreq of some Nfft and sampling dt.
    Returns dict with t_s, E_t (real), dt.
    """
    f = np.asarray(f_Hz)
    Ef = np.asarray(E_f)
    if f.ndim != 1 or Ef.ndim != 1 or f.size != Ef.size:
        raise ValueError("f_Hz and E_f must be 1D arrays of equal length.")
    df = f[1] - f[0] if f.size > 1 else 0.0
    Nfft = (Ef.size - 1) * 2
    if df == 0:
        raise ValueError("Cannot infer dt from f axis with df=0.")
    dt = 1.0 / (Nfft * df)
    E_t = np.fft.irfft(Ef, n=Nfft)
    t_s = np.arange(Nfft) * dt
    return {'t_s': t_s, 'E_t': E_t, 'dt': dt}

# ---- Optical helpers ----
def alpha_cm1_to_kappa(alpha_cm1, f_Hz):
    """
    Convert absorption coefficient alpha [cm^-1] to extinction (kappa) given frequency f [Hz].
    alpha[m^-1] = alpha[cm^-1]*100.
    Relation: alpha = 4*pi*kappa/lambda = (4*pi*f/c)*kappa  =>  kappa = alpha*c/(4*pi*f).
    Handles broadcasting; sets kappa=0 at f=0 to avoid divide-by-zero.
    """
    alpha_cm1 = np.asarray(alpha_cm1, dtype=float)
    f = np.asarray(f_Hz, dtype=float)
    alpha_m = alpha_cm1 * 100.0
    kappa = np.zeros_like(f, dtype=float)
    with np.errstate(divide='ignore', invalid='ignore'):
        kappa_vals = (alpha_m * C0) / (4.0 * np.pi * np.maximum(f, 1e-30))
    if alpha_cm1.ndim == 0:
        kappa[:] = kappa_vals
    else:
        if alpha_cm1.shape == f.shape:
            kappa = kappa_vals
        else:
            raise ValueError("alpha_cm1 must be scalar or same shape as f_Hz for now.")
    kappa[f == 0] = 0.0
    return kappa

def _as_n_complex(f_Hz, n=None, alpha_cm1=None, n_complex=None):
    """
    Build n_complex(f) from inputs. Accepts:
      - n_complex: complex scalar/array broadcastable to f
      - or n (real) and alpha_cm1 (real), where alpha is converted to kappa(f)
      - or n only (lossless)
    Returns array n_complex matched to shape of f_Hz.
    """
    f = np.asarray(f_Hz, dtype=float)
    if n_complex is not None:
        nc = np.asarray(n_complex)
        if nc.ndim == 0:
            return (np.ones_like(f) * nc).astype(complex)
        if nc.shape != f.shape:
            raise ValueError("n_complex must be scalar or same shape as f_Hz.")
        return nc.astype(complex)
    if n is None:
        raise ValueError("Provide either n_complex or (n [, alpha_cm1]).")
    n = np.asarray(n, dtype=float)
    if n.ndim == 0:
        n_arr = np.ones_like(f) * n
    elif n.shape == f.shape:
        n_arr = n
    else:
        raise ValueError("n must be scalar or same shape as f_Hz.")
    if alpha_cm1 is None:
        return n_arr.astype(complex)
    kappa = alpha_cm1_to_kappa(alpha_cm1, f)
    return n_arr + 1j * kappa

# ---- Fresnel and single-slab model (normal incidence) ----
def _fresnel_rt_normal(n1, n2):
    """
    Fresnel coefficients for field amplitudes at normal incidence (n can be complex).
    Returns r12, t12 for E-field amplitudes for wave going from medium 1 -> 2.
    """
    r = (n1 - n2) / (n1 + n2)
    t = 2 * n1 / (n1 + n2)
    return r, t

def slab_t_field(f_Hz, n_complex, d_m, n_in=1.0, n_out=1.0, fp=True):
    """
    Closed-form complex field transmission through a single slab (normal incidence).
    Includes Fabry-Perot if fp=True; if fp=False, returns first-pass only.
    Inputs:
      - f_Hz: frequency axis (>=0) as from rfft (vectorized)
      - n_complex: complex refractive index of slab on the same f grid or scalar
      - d_m: thickness in meters (scalar)
      - n_in, n_out: incident and exit refractive indices (real or complex scalar)
    Returns t_field(f) (complex E_out/E_in at plane immediately after second interface).
    """
    f = np.asarray(f_Hz, dtype=float)
    nc = np.asarray(n_complex, dtype=complex)
    if nc.ndim == 0:
        nc = np.ones_like(f) * nc
    if nc.shape != f.shape:
        raise ValueError("n_complex must be scalar or same shape as f_Hz.")
    n0 = np.complex128(n_in)
    ns = np.complex128(n_out)
    beta = (TWOPI * f / C0) * nc * d_m
    r01, t01 = _fresnel_rt_normal(n0, nc)
    r12, t12 = _fresnel_rt_normal(nc, ns)
    t_first = t01 * t12 * np.exp(1j * beta)
    if not fp:
        return t_first
    denom = (1.0 + r01 * r12 * np.exp(2j * beta))
    denom = np.where(np.abs(denom) < 1e-15, 1e-15 + 0j, denom)
    t = t_first / denom
    return t

# ---- Abeles characteristic matrix (normal incidence, admittance form) ----
def _layer_matrix_normal(n_complex, d_m, f_Hz):
    """
    Characteristic matrix for a single layer at normal incidence (admittance form).
    Y_i = n_complex (optical admittance for normal incidence).
    M = [[cos delta, (i/Y) sin delta],[i*Y sin delta, cos delta]]
    """
    f = np.asarray(f_Hz, dtype=float)
    ntilde = np.asarray(n_complex, dtype=complex)
    if ntilde.ndim == 0:
        ntilde = np.ones_like(f) * ntilde
    delta = (TWOPI * f / C0) * ntilde * d_m
    cosd = np.cos(delta)
    sind = np.sin(delta)
    Y = ntilde  # admittance at normal incidence
    M11 = cosd
    M12 = 1j * (sind / Y)
    M21 = 1j * (Y * sind)
    M22 = cosd
    return M11, M12, M21, M22

def abeles_t_field(f_Hz, n_list, d_list, n_in=1.0, n_out=1.0):
    """
    N-layer (normal incidence) field transmission using Abeles characteristic matrices.
    n_list: list/array of complex refractive indices per internal layer (length L).
    d_list: list/array of thicknesses [m] for layers (length L).
    n_in, n_out: incident and exit medium refractive indices (scalars, can be complex).
    Returns t_field(f) (complex). Intensity transmission T = Re(n_out)/Re(n_in) * |t|^2.
    """
    f = np.asarray(f_Hz, dtype=float)
    L = len(d_list)
    if len(n_list) != L:
        raise ValueError("n_list and d_list must have the same length.")
    M11 = np.ones_like(f, dtype=complex)
    M12 = np.zeros_like(f, dtype=complex)
    M21 = np.zeros_like(f, dtype=complex)
    M22 = np.ones_like(f, dtype=complex)
    for nc, d in zip(n_list, d_list):
        m11, m12, m21, m22 = _layer_matrix_normal(nc, d, f)
        a11 = M11*m11 + M12*m21
        a12 = M11*m12 + M12*m22
        a21 = M21*m11 + M22*m21
        a22 = M21*m12 + M22*m22
        M11, M12, M21, M22 = a11, a12, a21, a22
    Y0 = np.complex128(n_in)
    Ys = np.complex128(n_out)
    denom = (Y0*M11 + Y0*Ys*M12 + M21 + Ys*M22)
    denom = np.where(np.abs(denom) < 1e-18, 1e-18 + 0j, denom)
    t = (2.0 * Y0) / denom
    return t

# ---- Group delay (time delay) ----
def group_delay_from_phase(f_Hz, phase_rad):
    """
    tau_g(f) = - dphi / domega  with omega = 2*pi*f  =>  tau = -(1/(2*pi)) dphi/df
    Uses unwrapped phase and central differences.
    """
    f = np.asarray(f_Hz, dtype=float)
    phi = np.unwrap(np.asarray(phase_rad, dtype=float))
    if f.size < 3:
        return np.zeros_like(f)
    dphi_df = np.gradient(phi, f)
    tau = -(1.0 / (2.0*np.pi)) * dphi_df
    return tau

# ---- Main forward pipeline ----
def predict_sample_tds(t_s, Eref_t, d_m, n=None, alpha_cm1=None, n_complex=None,
                       n_in=1.0, n_out=1.0, use_abeles=False, fp=True,
                       pad_factor=2, window=('tukey',0.1), clip_band_THz=(0.1, 2.0)):
    """
    Forward model: given reference time trace, predict sample time trace and spectra.
    - Builds spectrum of E_ref via rFFT with window & zero-pad.
    - Computes field transmission t_field(f) via single slab (closed form) or Abeles (N-layers).
      For this v0.1, use_abeles=False + slab model is recommended for single layer;
      if use_abeles=True you must pass a single layer via n_complex argument only (scalar/array).
    - Applies t_field to E_ref spectrum to get E_sam spectrum, then IRFFT back to time.
    Returns dict:
      {
        'f_Hz': f_Hz,
        't_field': t_field(f),
        'T_intensity': (n_out/n_in)*|t|^2,
        'phase_rad': np.angle(t),
        'group_delay_s': tau_g(f),
        'Eref_f': Eref_f,
        'Esam_f': Esam_f,
        't_s_out': t_axis_for_ifft,
        'Eref_t_proc': ref after window/pad (aligned to output length),
        'Esam_t': predicted sample time trace,
        'band_mask': boolean mask for clip_band_THz on f
      }
    """
    fft = fft_tds(t_s, Eref_t, pad_factor=pad_factor, window=window)
    f = fft['f_Hz']
    Eref_f = fft['E_f']
    if use_abeles:
        if n_complex is None:
            nc = _as_n_complex(f, n=n, alpha_cm1=alpha_cm1, n_complex=None)
        else:
            nc = _as_n_complex(f, n_complex=n_complex)
        t_field = abeles_t_field(f, [nc], [d_m], n_in=n_in, n_out=n_out)
    else:
        nc = _as_n_complex(f, n=n, alpha_cm1=alpha_cm1, n_complex=n_complex)
        t_field = slab_t_field(f, nc, d_m, n_in=n_in, n_out=n_out, fp=fp)
    Esam_f = t_field * Eref_f
    inv = ifft_tds(f, Esam_f)
    t_out = inv['t_s']
    Esam_t = inv['E_t']
    inv_ref = ifft_tds(f, Eref_f)
    Eref_t_proc = inv_ref['E_t']
    phase = np.angle(t_field)
    tau_g = group_delay_from_phase(f, phase)
    T_intensity = (np.real(n_out)/np.real(n_in)) * np.abs(t_field)**2
    if clip_band_THz is not None:
        flo, fhi = clip_band_THz
        band = (f >= flo*1e12) & (f <= fhi*1e12)
    else:
        band = np.ones_like(f, dtype=bool)
    return dict(f_Hz=f, t_field=t_field, T_intensity=T_intensity, phase_rad=phase,
                group_delay_s=tau_g, Eref_f=Eref_f, Esam_f=Esam_f,
                t_s_out=t_out, Eref_t_proc=Eref_t_proc, Esam_t=Esam_t,
                band_mask=band)

# ---- Convenience: theoretical FP fringe spacing (for analysis) ----
def fp_fringe_spacing_Hz(n_eff, d_m):
    """
    Approximate Fabry-Perot fringe spacing Delta f approx c / (2 n_eff d) [Hz] for a single slab.
    """
    return C0 / (2.0 * n_eff * d_m)
