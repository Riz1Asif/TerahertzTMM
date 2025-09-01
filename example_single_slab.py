
import numpy as np
from thz_tmm_forward import predict_sample_tds, fp_fringe_spacing_Hz

# Synthetic reference: Gaussian-envelope cosine
t = np.linspace(-20e-12, 20e-12, 4000)
Eref = np.exp(-(t/1.5e-12)**2) * np.cos(2*np.pi*0.8e12*t)

d = 4e-3  # 4 mm
n = 1.7
alpha = 5.0  # cm^-1

out = predict_sample_tds(t, Eref, d_m=d, n=n, alpha_cm1=alpha, fp=True, pad_factor=2)

f = out['f_Hz']; band = out['band_mask']
print("Band (THz):", f[band][0]/1e12, "to", f[band][-1]/1e12)
print("Mean group delay in band (ps):", 1e12*np.nanmean(out['group_delay_s'][band]))
print("Approx FP fringe spacing for n=%.2f, d=%.1f mm: %.3f GHz" % (n, d*1e3, fp_fringe_spacing_Hz(n, d)/1e9))
