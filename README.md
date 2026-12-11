# Detecting massive black hole binaries in LISA with a CNN

A convolutional network that detects inspiralling massive black hole binaries (MBHBs) in
time-evolving LISA TDI spectrograms. It reproduces the detection stage of Houba et al.,
[arXiv:2405.11340](https://arxiv.org/abs/2405.11340), and extends it from the paper's single A
channel to A and E together, then tests several input-image and network changes.

Everything is trained on simulated signals (`bbhx`, IMRPhenomD, TDI 2.0) in Gaussian noise matched
to the Spritz `mbhb1` noise curve. The only real data is the Spritz `mbhb1` event, used as a check.

## Results

All numbers are from single runs. Run-to-run noise on AUC is about ±0.003, so differences smaller
than that are not meaningful. Test set: 100k windows of random sources at 15–20 Gpc, half signal.

**A only vs A + E** (full training set is 5M windows, 250k events):

| Training windows | A only (AUC) | A + E (AUC) |
|---|---|---|
| 50k | 0.600 | 0.621 |
| 150k | 0.601 | 0.623 |
| 500k | 0.611 | 0.627 |
| 5M | 0.638 | 0.655 |

At 5M windows, detection at a 0.1% false-alarm rate by days before merger (A + E): 95% at 0–1 d,
73% at 1–3 d, 47% at 3–7 d, 19% at 7–15 d, 3% at 15–30 d.

**Other things we tried** (A + E, 500k training windows, 4 epochs):

| Change | AUC | Verdict |
|---|---|---|
| Baseline | 0.627 | |
| Wider dense layers (0.7M to 8.9M parameters) | 0.622–0.627 | no effect |
| 16 epochs instead of 4 | 0.628 | no effect |
| Train on closer mergers, or on visible signals only | 0.626–0.630 | no clear effect |
| + long-FFT channels (8192 samples) | 0.638 | small gain; worse in the last day |
| + cross-spectrum channels | 0.632 | small gain; keeps last-day detection |
| + short-FFT channels (512 samples) | 0.625 | no gain |
| + long + cross + short | 0.636 | no gain beyond long FFT |

More data and the second detector channel matter most. Network size and training length do not.

**Real data.** On the Spritz `mbhb1` event the 5M models fire about 8 days (A + E) and 6 days (A)
before merger. The paper reports about 20 days for its network. This is one event on each side.

All figures are in `results/figures/`; `results/SUMMARY.md` has the run table and the SNR analysis.

## Repository layout

```
src/
  lib/          importable modules
    detection_cnn.py    the CNN (Keras); width, depth and dropout are arguments
    simulate.py         IMRPhenomD + LISA response waveforms via bbhx (CPU or GPU)
    spectrograms.py     time series -> 128x128 log-power images, cross-spectrum images
    shards.py           on-disk dataset format and reader
  generate/     data generation
    dataset.py          generates a dataset as a directory of shards
    compute_snr.py      matched-filter SNR per window of a test set
  training/
    train_compare.py    trains models on a stored dataset, writes results/<name>.json
    compare_runs.py     tabulates result files side by side
  analysis/
    by_days_5m.py       detection and AUC by days before merger for the 5M models
  validation/   checks on the real Spritz mbhb1 event
    inspect_mbhb1.py    plots the series and model-style windows
    run_mbhb1_windows.py  builds sliding windows from the event
    validate_mbhb1.py   scores the 5M models over the event
  plots/        presentation figures, one script per figure set
  runs/         the shell pipelines used for the long runs
results/        run outputs (JSON), figures, SUMMARY.md
data/           not tracked: Spritz files and generated datasets
```

Run every script from the repository root, for example `python src/generate/dataset.py ...`.

## Setup

```
pip install -r requirements.txt
```

Download the LDC2 Spritz training files (`LDC2_spritz_mbhb1_training_v2.h5`, etc.) from the
[LISA Data Challenge](https://zenodo.org/records/7436568) and place them in `data/`. The generator
reads `mbhb1` to measure the noise curve.

## Quick start

```
# 1. Generate datasets once. One event = 20 windows (10 with the signal, 10 noise only), so
#    250k events = 5M windows (about 330 GB as float16: check your disk).
python src/generate/dataset.py --events 250000 --seed 0 --out data/train_250k
python src/generate/dataset.py --events 5000 --seed 2 --dmin 15 --dmax 20 --out data/test_15_20gpc

# 2. Train and evaluate on that same data
python src/training/train_compare.py --train data/train_250k --test data/test_15_20gpc --name baseline

# 3. Compare runs
python src/training/compare_runs.py results/baseline.json results/other.json
```

Useful training flags: `--epochs --batch-size --lr --filters --convs-per-block --dense --dropout`,
`--max-train-shards N` (train on a subset), `--models` (which input set, see below),
`--mixed-precision`, `--require-gpu`, `--save-model`.

**Datasets.** `dataset.py` writes `data/<name>/manifest.json` (all settings and the seed) plus
`shard_*.npy` files of 250 events each. It is resumable (re-run the same command and finished
shards are skipped) and refuses to continue into a directory made with different settings. Use
`--part I/N` to split a dataset across processes. Validation is the last 10% of the training shards
(whole events), so an event never appears in both training and validation.

**Input channels.** Add `--extra-channels` to the generator for 6 channels, plus `--short-channels`
for 8. Channels 0–1 are A, E power; 2–3 long-FFT power (8192 samples); 4–5 A–E cross-spectrum (real,
imaginary); 6–7 short-FFT power (512 samples). Models are selected with `--models`:
`A`, `AE`, `AEL`, `AEX`, `AELX` (6 channels) and `AES`, `AELS`, `AEXS`, `AELXS` (8 channels).

**GPU.** `--device auto` (default) uses CUDA if CuPy and a CUDA device are present: noise and
spectrograms run on the GPU, and so does the `bbhx` waveform if the CUDA build is installed (else
add `--bbhx-cpu`). Use `--device cuda` for new datasets. It reproduces existing shards bit for bit,
while `--device cpu` draws a different random stream and is about 5 times slower.

## Reproducing the experiments

The long runs are shell pipelines in `src/runs/`. Both resume where they stopped.

| Script | What it does |
|---|---|
| `run_width_sweep.sh` | dense-layer width sweep |
| `run_overnight.sh` | generates the 6-channel data, then the input-channel runs and the 16-epoch run |
| `run_overnight_short.sh` | generates the 8-channel data, then the short-FFT runs |

Launch with a memory cap so a runaway job cannot take the desktop down with it:

```
systemd-run --user --scope -p MemoryMax=22G -p MemorySwapMax=0 ./src/runs/run_overnight_short.sh > logs/overnight_short.log 2>&1 &
```

Generation uses about 2 GB per process for 6 channels and about 4 GB for 8 channels. The pipelines
check that the regenerated data matches the existing shards before training.

Figures: `python src/plots/plot_<name>.py` rebuilds each one from the JSON files in `results/`.

## Differences from the paper

Same network, 10-day windows, 250k training events, balanced signal and merger-free windows, and
Canny labels from the noise-free spectrogram. Different or unknown:

- **Detector channels:** A + E here, A only in the paper.
- **Noise:** measured from the Spritz noise here; the paper uses the LISA requirements curve.
- **Test set:** random sources at 15–20 Gpc here. The paper tests on fixed Table I sources
  (3 masses, q = 1/3, 15 Gpc), so detection-by-days curves are not directly comparable.
- **Guessed settings:** the paper does not state its spectrogram resolution, FFT length,
  normalisation, Canny thresholds, or source priors. Ours are in `dataset.py` and `spectrograms.py`.
- **Detection rule:** results here use a fixed 0.1% false-alarm rate; the paper counts any
  positive output.

## Notebooks

`NN_LISA_Detection.ipynb` and `LISA_MBHB_CNN_detection.ipynb` are the early exploratory versions.
They are superseded by the scripts in `src/`.
