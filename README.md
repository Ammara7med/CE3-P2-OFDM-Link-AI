# CE3 Project 2 — 5G-NR-Style OFDM Link with AI Channel Estimation

Python reference implementation for the CE3 P2 brief. The default innovation track is D3 (numerology study); it requires no SDR hardware.

**GitHub repository:** https://github.com/Ammara7med/CE3-P2-OFDM-Link-AI

## Run

1. Install Python 3.10+.
2. Open a terminal in this folder and install packages:

   ```bash
   python -m pip install -r requirements.txt
   ```

3. Generate the baseline results and figures:

   ```bash
   python run_project.py
   ```

4. Train the CNN channel estimator and create its comparison plot:

   ```bash
   python train_ai_estimator.py
   ```

On Windows, use `py` instead of `python` if needed. Outputs go to `results/` and `figures/`.

## Contents

- QPSK OFDM link with CP, pilot-aided LS and LMMSE estimation, BER/MSE sweeps, CFO, and PAPR.
- D3 study at 28 GHz comparing 15/30/60/120 kHz subcarrier spacings for 3 and 120 km/h, including a stated 1 kHz Wiener phase-noise linewidth and a residual-Doppler stress case.
- A small CNN estimator script that trains on TDL-A/C channel grids and tests generalization on TDL-B/D; it reports parameter count, MSE and BER against LS/LMMSE.
- Project report (DOCX and PDF), presentation, reproducibility outputs, and presentation figures.

## Reproducibility and limits

The baseline uses a reproducible seed and normalized delay/power entries from the TDL-A/B/C/D tables in 3GPP TR 38.901, scaled to the selected delay spread. The main BER sweep uses per-symbol frequency-domain channel snapshots; the D3 stress simulation applies residual Doppler CFO and a 1 kHz Wiener phase-noise model. These are simplified single-link simulations, not a substitute for a fully standards-conformant MATLAB `nrTDLChannel` or Sionna run, nor for measured SDR results. The CP demonstration uses a separate two-path stress channel so the CP-length effect is visible.

## Reference

3GPP TR 38.901, *Study on channel model for frequencies from 0.5 to 100 GHz*, clause 7.7.2 (TDL models) and 7.7.3 (delay scaling): https://www.3gpp.org/ftp/meetings_3gpp_sync/SA3/Inbox/Drafts/tr_138901v140200p.pdf
