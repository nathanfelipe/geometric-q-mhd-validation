# Numerical & Multi-Spacecraft NASA MMS Validation of Geometric Waveframe ($Q$) MHD

[![Numerical & MMS Validation](https://github.com/nathanfelipe/geometric-q-mhd-validation/actions/workflows/validate.yml/badge.svg)](https://github.com/nathanfelipe/geometric-q-mhd-validation/actions/workflows/validate.yml)

Reproducible 3D variable-density Reduced MHD simulation suite and four-spacecraft **NASA Magnetospheric Multiscale (MMS1–4)** solar-wind analysis pipeline for **Paper IV** of our research programme on geometric waveframe ($Q^\pm = u \pm \alpha B$) magnetohydrodynamics:

- **Paper IV (3D RMHD & MMS Validation):** [10.5281/zenodo.25846323](https://doi.org/10.5281/zenodo.25846323)
- **Subsetted MMS1–4 Benchmark Dataset (Hugging Face, `12.36 MB`):** [n2xx3n/geometric-q-mhd-mms-solarwind](https://huggingface.co/datasets/n2xx3n/geometric-q-mhd-mms-solarwind)
- **Companion Programme:**
  - **Paper I (Foundations):** [10.5281/zenodo.25823875](https://doi.org/10.5281/zenodo.25823875)
  - **Paper II (Applications):** [10.5281/zenodo.25824990](https://doi.org/10.5281/zenodo.25824990) — Symbolic suite: [nathanfelipe/geometric-q-mhd-symbolic](https://github.com/nathanfelipe/geometric-q-mhd-symbolic)
  - **Paper III (Lean 4 Formalization):** [10.5281/zenodo.25827158](https://doi.org/10.5281/zenodo.25827158) — Lean 4 suite: [nathanfelipe/geometric-q-mhd-lean](https://github.com/nathanfelipe/geometric-q-mhd-lean)

## Contents

- `code/uniturbulence/run_uniturbulence_validation.py` — Positivity-preserving ($\ell = \ln\rho$) 3D Fourier pseudo-spectral variable-density Reduced MHD solver testing Paper II Theorem 3.1 and Corollary 3.2 (pointwise Lie-derivative vorticity creation $-\frac{\eta}{4}\mathcal{L}_{\delta Q^-}\Omega^-$, opposite-sign boundary jump $\llbracket\eta\rrbracket_\Sigma = -(\zeta^2-1)/(2\zeta)$, and 3D nonlinear cascade/damping scaling $\propto (\zeta-1)/(\zeta+1)$ across $\zeta \in [1, 10]$).
- `code/mms_validation/fetch_from_huggingface.py` — Downloads the `12.36 MB` MMS1–4 CDF benchmark archive (`2017-11-24 01:10:03–02:10:03 UT`, Bandyopadhyay et al. 2018, *ApJ* **866**, 81) from Hugging Face into `data/mms/`.
- `code/mms_validation/analyze_mms_projectors.py` — Computes 4-spacecraft curlometer quality, 3D phase-differencing wavevectors $\mathbf{k}(f)$, closed-form 6-mode $\mathcal{G}_E$-orthogonal projectors, resolution of the solar-wind $r_A < 1$ paradox, and magnetosonic waveframe $\delta Q_{\phi,\perp}^\pm$ decoupling across $2{,}090$ wave packets.
- `code/mms_validation/download_mms_event.py` — Direct NASA CDAWeb `cdasws` server-side subsetting script used to build the benchmark archive.

## End-to-End Reproduction

```bash
pip install -r requirements.txt
python code/mms_validation/fetch_from_huggingface.py
python code/mms_validation/analyze_mms_projectors.py
python code/uniturbulence/run_uniturbulence_validation.py
```

All generated vector/raster figures (`fig1`–`fig4`) are saved automatically under `manuscript/figures/`.
