# Run summary

All runs: A+E input, Canny-edge labels, tested on `data/test_15_20gpc` (100k windows, 50% signal,
sources at 15-20 Gpc) unless noted. Dataset: 250k events x 20 windows (10 signal, 10 noise).

| Run | Training data | Settings | AUC | TPR @ 0.1% FPR | Note |
|---|---|---|---|---|---|
| `baseline_250k` | first full attempt | lr 1e-3, mixed precision | 0.50 | - | failed: NaN loss (models not useful) |
| `subset100_alldist` | 100 shards | lr 1e-4, clipnorm 1, fp32, 4 epochs | 0.627 | 0.164 | |
| `subset100_days10` | 100 shards, signal windows >10 d before merger dropped | same | 0.626 | 0.156 | dropping early windows changed nothing |
| `full250k_AE` | 900 train + 100 val shards | same, patience 2, early stop at epoch 6 (best 4) | 0.655 | 0.208 | 5.3 h |

## Detection vs optimal SNR (`full250k_AE`, 15-20 Gpc test set)

SNR is the matched-filter SNR of the 10-day window (`src/generate/compute_snr.py`, Gaussian noise from the
Spritz mbhb1 PSD). The SNR arrays are written next to each test set (`snr.npy`, not tracked).

| SNR | share of signal windows | TPR @ 0.1% FPR | AUC vs noise |
|---|---|---|---|
| 0-2 | 25% | 0.1% | 0.50 |
| 2-6 | 21% | 0.1% | 0.50-0.52 |
| 6-8 | 9% | 0.3% | 0.56 |
| 8-12 | 13% | 1.4% | 0.63 |
| 12-20 | 13% | 27% | 0.83 |
| 20-50 | 13% | 87% | 0.97 |
| 50+ | 6% | 99% | 1.00 |

Every signal window is labelled positive by the Canny rule regardless of SNR, so roughly half of the
positives (SNR < 8) are undetectable. Scored on SNR >= 8 signals only: AUC 0.84, TPR@0.1% FPR 0.47.

Failed-run model files (`baseline_250k_*.keras`) are not tracked.
