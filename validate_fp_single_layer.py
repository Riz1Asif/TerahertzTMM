# validate_fp_single_layer.py
# Validate Abeles TMM against classical Fabry–Pérot (single layer), with phase alignment & plots.

import numpy as np
import matplotlib.pyplot as plt
from abele_tmm import Layer, complex_n_heavens, tmm_transmission, fabry_perot_single_layer, to_power_T, c0

def align_global_phase(t_ref, t_test, f_Hz):
    """
    Find phase parameters (phi0, tau) so that:
        t_test_aligned = t_test * exp(-i*(phi0 + omega*tau))
    best matches t_ref in least squares sense (phase-only).
    Returns aligned spectrum and (phi0, tau).
    """
    omega = 2*np.pi*f_Hz
    dphi = np.unwrap(np.angle(t_test)) - np.unwrap(np.angle(t_ref))
    X = np.vstack([np.ones_like(omega), omega]).T
    # Solve min ||X @ [phi0, tau] - dphi||^2
    (phi0, tau), *_ = np.linalg.lstsq(X, dphi, rcond=None)
    t_aligned = t_test * np.exp(-1j * (phi0 + omega*tau))
    return t_aligned, phi0, tau

def main():
    # Frequency grid
    f = np.linspace(0.1e12, 2.0e12, 2000)   # dense grid helps phase unwrap
    n0 = 1.0
    nS = 1.0

    # Single layer to test
    d = 1.0e-3              # 1 mm
    n_real = 1.70           # constant dispersion for this test
    alpha_cm1 = 0.0         # try >0 to test lossy case (e.g., 6.0)

    # Build the layer and its complex index
    lay = Layer(name="TestLayer", d_m=d, n=n_real, alpha_cm1=alpha_cm1)
    n1_tilde = lay.n_tilde(f)

    # Abeles (reference) — no air-phase compensation to match FP form
    t_abeles = tmm_transmission(f, [lay], n0=n0, nS=nS, compensate_air_phase=False)

    # Classical FP
    t_fp = fabry_perot_single_layer(f_Hz=f, d_m=d, n1_tilde=n1_tilde, n0=n0, nS=nS)

    # --- Magnitude / power checks (these should already match) ---
    mag_diff_max = np.max(np.abs(np.abs(t_abeles) - np.abs(t_fp)))
    pow_diff_max = np.max(np.abs(to_power_T(t_abeles, n0, nS) - to_power_T(t_fp, n0, nS)))

    # --- Phase alignment (constant + linear vs frequency) ---
    t_fp_aligned, phi0, tau = align_global_phase(t_abeles, t_fp, f)
    complex_err_after = np.max(np.abs(t_abeles - t_fp_aligned))
    complex_err_before = np.max(np.abs(t_abeles - t_fp))

    print(f"Max | |t_abeles|-|t_fp| | = {mag_diff_max:.3e}")
    print(f"Max |T_abeles - T_fp|   = {pow_diff_max:.3e}")
    print(f"Max |t_abeles - t_fp| (raw)        = {complex_err_before:.3e}")
    print(f"Aligned FP: phi0 = {phi0:.6f} rad, tau = {tau*1e12:.6f} ps")
    print(f"Max |t_abeles - t_fp*exp(-i(...))| = {complex_err_after:.3e}")

    # --------- Plots ---------
    band = (f >= f.min()) & (f <= f.max())

    # 1) Field amplitude (they should overlay)
    plt.figure(figsize=(11, 9))
    ax1 = plt.subplot(3,1,1)
    ax1.plot(1e-12*f[band], np.abs(t_abeles[band]), label="|t| Abeles")
    ax1.plot(1e-12*f[band], np.abs(t_fp[band]),     label="|t| FP", ls="--", alpha=0.8)
    ax1.set_ylabel("Field |t|")
    ax1.set_title("Abeles vs Fabry–Pérot (single layer) — magnitudes")
    ax1.legend(); ax1.grid(alpha=0.3)

    # 2) Power transmission
    ax2 = plt.subplot(3,1,2, sharex=ax1)
    T_ab = to_power_T(t_abeles, n0, nS)
    T_fp = to_power_T(t_fp,    n0, nS)
    ax2.plot(1e-12*f[band], T_ab[band], label="Power T Abeles")
    ax2.plot(1e-12*f[band], T_fp[band], label="Power T FP", ls="--", alpha=0.8)
    ax2.set_ylabel("Power T"); ax2.legend(); ax2.grid(alpha=0.3)

    # 3) Phase difference — raw and residual after alignment
    ax3 = plt.subplot(3,1,3, sharex=ax1)
    dphi_raw = np.unwrap(np.angle(t_fp)) - np.unwrap(np.angle(t_abeles))
    dphi_aligned = np.unwrap(np.angle(t_fp_aligned)) - np.unwrap(np.angle(t_abeles))
    ax3.plot(1e-12*f[band], dphi_raw[band],      label="Δphase (FP - Abeles)")
    ax3.plot(1e-12*f[band], dphi_aligned[band],  label="Δphase after alignment")
    ax3.set_xlabel("Frequency (THz)"); ax3.set_ylabel("Phase (rad)")
    ax3.legend(); ax3.grid(alpha=0.3)

    plt.tight_layout()
    plt.show()


    plt.figure(figsize=(9, 5))
    ax1 = plt.subplot(1,1,1)
    ax1.plot(1e-12*f[band], np.abs(t_abeles[band]), label="|t| Abeles")
    ax1.plot(1e-12*f[band], np.abs(t_fp[band]),     label="|t| FP", ls="--", alpha=0.8)
    ax1.set_ylabel("Field |t|")
    ax1.set_title("TMM vs Fabry–Pérot (single layer) — magnitudes")
    ax1.legend(); ax1.grid(alpha=0.3)
    plt.tight_layout()
    plt.show()



if __name__ == "__main__":
    main()
