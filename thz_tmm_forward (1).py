
# thz_tmm_forward.py (v0.2)
# Adds: property-frequency-aware resampling so your n(f) / alpha(f) arrays can be on any grid.
# New args: prop_f_Hz=None in predict_sample_tds and _as_n_complex.
# If you pass arrays for n, alpha_cm1, or n_complex together with prop_f_Hz (in Hz or THz),
# they will be linearly interpolated onto the FFT grid. If prop_f_Hz is omitted and your arrays
# already match f_Hz shape, no interpolation occurs.

import numpy as np

C0 = 299_792_458.0
TWOPI = 2.0 * np.pi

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
            n = np.arange(N)
            return 0.5*(1 - np.cos(TWOPI*n/(N-1)))
        w = np.ones(N)
        edge = int(alpha*(N-1)/2.0)
        if edge > 0:
            n1 = np.arange(0, edge+1)
            w[n1] = 0.5*(1 + np.cos(np.pi*(2*n1/(alpha*(N-1)) - 1)))
            n2 = np.arange(N-edge, N)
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

def fft_tds(t_s, E_t, pad_factor=2, window=('tukey', 0.1)):
    t = np.asarray(t_s).astype(float)
    E = np.asarray(E_t).astype(float)
    if t.ndim != 1 or E.ndim != 1 or t.size != E.size:
        raise ValueError("t_s and E_t must be 1D arrays of equal length.")
    dt = float(np.mean(np.diff(t)))
    N = t.size
    w = _window_array(N, window)
    Ew = E * w
    pad_factor = max(1, int(pad_factor))
    Nfft = int(2**int(np.ceil(np.log2(N*pad_factor))))
    E_pad = np.zeros(Nfft, dtype=float)
    E_pad[:N] = Ew
    E_f = np.fft.rfft(E_pad)
    f_Hz = np.fft.rfftfreq(Nfft, d=dt)
    df = f_Hz[1] - f_Hz[0] if f_Hz.size > 1 else 0.0
    return {'f_Hz': f_Hz, 'E_f': E_f, 'dt': dt, 'df': df, 'Nfft': Nfft}

def ifft_tds(f_Hz, E_f):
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

def alpha_cm1_to_kappa(alpha_cm1, f_Hz):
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
            raise ValueError("alpha_cm1 must be scalar or same shape as f_Hz for now (use prop_f_Hz to resample).")
    kappa[f == 0] = 0.0
    return kappa

def _maybe_to_Hz(f_axis):
    f = np.asarray(f_axis, dtype=float)
    if np.nanmax(f) < 30.0:  # assume THz
        return f * 1e12
    return f  # already Hz

def _interp_real_to_grid(f_target, y, f_y):
    y = np.asarray(y)
    if y.ndim == 0:
        return np.ones_like(f_target) * float(y)
    f_y = _maybe_to_Hz(f_y)
    # np.interp: linear, left/right = edge values
    return np.interp(f_target, f_y, y, left=y[0], right=y[-1])

def _interp_complex_to_grid(f_target, y_complex, f_y):
    y = np.asarray(y_complex)
    if y.ndim == 0:
        return np.ones_like(f_target, dtype=complex) * complex(y)
    f_y = _maybe_to_Hz(f_y)
    # Interpolate real and imag separately (adequate for smooth dispersion)
    yr = np.interp(f_target, f_y, np.real(y), left=np.real(y[0]), right=np.real(y[-1]))
    yi = np.interp(f_target, f_y, np.imag(y), left=np.imag(y[0]), right=np.imag(y[-1]))
    return yr + 1j*yi

def _as_n_complex(f_Hz, n=None, alpha_cm1=None, n_complex=None, prop_f_Hz=None):
    f = np.asarray(f_Hz, dtype=float)
    if n_complex is not None:
        nc = np.asarray(n_complex)
        if prop_f_Hz is None:
            if nc.ndim == 0:
                return (np.ones_like(f) * nc).astype(complex)
            if nc.shape != f.shape:
                raise ValueError("n_complex array must match f_Hz, or provide prop_f_Hz for resampling.")
            return nc.astype(complex)
        return _interp_complex_to_grid(f, nc, prop_f_Hz)
    if n is None:
        raise ValueError("Provide either n_complex or (n [, alpha_cm1]).")
    if prop_f_Hz is None:
        n = np.asarray(n, dtype=float)
        if n.ndim == 0:
            n_arr = np.ones_like(f) * n
        elif n.shape == f.shape:
            n_arr = n
        else:
            raise ValueError("n array must match f_Hz, or provide prop_f_Hz for resampling.")
        if alpha_cm1 is None:
            return n_arr.astype(complex)
        # alpha on same grid or scalar handled by alpha_cm1_to_kappa
        kappa = alpha_cm1_to_kappa(alpha_cm1, f)
        return n_arr + 1j*kappa
    # If we get here, user supplied their own property frequency axis
    f_prop = _maybe_to_Hz(prop_f_Hz)
    n_arr = _interp_real_to_grid(f, n, f_prop)
    if alpha_cm1 is None:
        return n_arr.astype(complex)
    alpha_on_prop = np.asarray(alpha_cm1, dtype=float)
    if alpha_on_prop.ndim == 0:
        alpha_on_f = np.ones_like(f) * float(alpha_on_prop)
    else:
        alpha_on_f = _interp_real_to_grid(f, alpha_on_prop, f_prop)
    # convert to kappa on f grid
    with np.errstate(divide='ignore', invalid='ignore'):
        kappa = (alpha_on_f * 100.0 * C0) / (4.0*np.pi*np.maximum(f, 1e-30))
    kappa[f == 0] = 0.0
    return n_arr + 1j*kappa

def _fresnel_rt_normal(n1, n2):
    r = (n1 - n2) / (n1 + n2)
    t = 2 * n1 / (n1 + n2)
    return r, t

def slab_t_field(f_Hz, n_complex, d_m, n_in=1.0, n_out=1.0, fp=True):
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

def _layer_matrix_normal(n_complex, d_m, f_Hz):
    f = np.asarray(f_Hz, dtype=float)
    ntilde = np.asarray(n_complex, dtype=complex)
    if ntilde.ndim == 0:
        ntilde = np.ones_like(f) * ntilde
    delta = (TWOPI * f / C0) * ntilde * d_m
    cosd = np.cos(delta)
    sind = np.sin(delta)
    Y = ntilde
    M11 = cosd
    M12 = 1j * (sind / Y)
    M21 = 1j * (Y * sind)
    M22 = cosd
    return M11, M12, M21, M22

def abeles_t_field(f_Hz, n_list, d_list, n_in=1.0, n_out=1.0):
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

def group_delay_from_phase(f_Hz, phase_rad):
    f = np.asarray(f_Hz, dtype=float)
    phi = np.unwrap(np.asarray(phase_rad, dtype=float))
    if f.size < 3:
        return np.zeros_like(f)
    dphi_df = np.gradient(phi, f)
    tau = -(1.0 / (2.0*np.pi)) * dphi_df
    return tau

def predict_sample_tds(t_s, Eref_t, d_m, n=None, alpha_cm1=None, n_complex=None,
                       n_in=1.0, n_out=1.0, use_abeles=False, fp=True,
                       pad_factor=2, window=('tukey',0.1), clip_band_THz=(0.1, 2.0),
                       prop_f_Hz=None):
    """Forward model with property resampling.
    If you pass arrays for n / alpha_cm1 / n_complex along with prop_f_Hz (Hz or THz),
    they are interpolated onto the FFT f_Hz grid. Scalars are broadcast.
    """
    fft = fft_tds(t_s, Eref_t, pad_factor=pad_factor, window=window)
    f = fft['f_Hz']
    Eref_f = fft['E_f']
    if use_abeles:
        if n_complex is None:
            nc = _as_n_complex(f, n=n, alpha_cm1=alpha_cm1, n_complex=None, prop_f_Hz=prop_f_Hz)
        else:
            nc = _as_n_complex(f, n_complex=n_complex, prop_f_Hz=prop_f_Hz)
        t_field = abeles_t_field(f, [nc], [d_m], n_in=n_in, n_out=n_out)
    else:
        nc = _as_n_complex(f, n=n, alpha_cm1=alpha_cm1, n_complex=n_complex, prop_f_Hz=prop_f_Hz)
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

def fp_fringe_spacing_Hz(n_eff, d_m):
    return C0 / (2.0 * n_eff * d_m)
