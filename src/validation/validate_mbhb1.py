"""Run the 5M-window A and A+E models over the real Spritz mbhb1 event (the paper's validation event).

    python src/validation/validate_mbhb1.py
Slides 10-day windows (every 0.5 d, from day 113 to the end of the file) over the `clean/tdi` series,
scores them with results/full250k_A_A.keras and results/full250k_AE_AE.keras, and draws the output against
days to merger. The detection threshold of each model is the 99.9th percentile of its output on the
noise-only windows of data/test_15_20gpc (0.1% false alarms), as in the by-days analysis.
Writes results/mbhb1_validation.json and results/figures/mbhb1_validation.png.
No labels are used: it only shows when each model first fires.
"""
import glob
import json

import h5py
import matplotlib.pyplot as plt
import numpy as np
from tensorflow import keras

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lib"))

from spectrograms import DAY, sliding_windows

PATH = "data/LDC2_spritz_mbhb1_training_v2.h5"
T_MERGER = 133.41
MODELS = {"A only": ("results/full250k_A_A.keras", [0]), "A + E": ("results/full250k_AE_AE.keras", [0, 1])}
COL = {"A only": "#D55E00", "A + E": "#0072B2"}
INK, MUTE, GRID = "#1F2A37", "#6B7280", "#E5E7EB"


def noise_scores(model, sl, shards=None):
    """Model outputs on the noise-only windows (target <= 0) of the 15-20 Gpc test set."""
    out = []
    for xf in sorted(glob.glob("data/test_15_20gpc/shard_*_x.npy"))[:shards]:
        y = np.load(xf.replace("_x.npy", "_y.npy"))
        x = np.load(xf, mmap_mode="r")[..., sl].astype(np.float32)
        out.append(model.predict(x[y <= 0], batch_size=256, verbose=0).ravel())
    return np.concatenate(out)


def main():
    with h5py.File(PATH) as f:
        cl = f["clean/tdi"][:].ravel()
        dt = float(f["clean/tdi"].attrs["dt"])
    ends, imgs = [], []
    for end_day, img in sliding_windows(cl["t"], cl["X"], cl["Y"], cl["Z"], dt):
        ends.append(end_day)
        imgs.append(img)
    x, ends = np.stack(imgs).astype(np.float32), np.array(ends)
    ends = ends[ends > 113 - 1e-6]
    x = x[-len(ends):]
    to_merger = T_MERGER - ends
    print(f"{len(x)} windows, ends day {ends[0]:.2f} .. {ends[-1]:.2f} ({to_merger[0]:.1f} .. {to_merger[-1]:.2f} d to merger)")

    res = {"days_to_merger": to_merger.tolist(), "models": {}}
    fig, ax = plt.subplots(figsize=(10, 5.6))
    for name, (path, sl) in MODELS.items():
        model = keras.models.load_model(path, compile=False)
        o = model.predict(x[..., sl], verbose=0).ravel()
        ns = noise_scores(model, sl)
        thr = float(np.quantile(ns, 0.999))
        above = to_merger[o > thr]
        first = float(above.max()) if len(above) else None
        print(f"{name}: threshold {thr:.3f} (from {len(ns)} noise windows); first window above it: "
              f"{'none' if first is None else f'{first:.1f} d before merger'}; "
              f"noise-window output median {np.median(ns):.3f}; event output range {o.min():.3f}..{o.max():.3f}")
        res["models"][name] = dict(output=o.tolist(), threshold=thr, n_noise=len(ns), first_above_days=first,
                                   noise_median=float(np.median(ns)))
        ax.plot(to_merger, o, color=COL[name], lw=2.2, label=name)
        ax.axhline(thr, color=COL[name], ls="--", lw=1.2)
    ax.axhline(0, color=GRID, lw=1)
    ax.invert_xaxis()
    ax.set_xlabel("Days before merger (window end)", color=MUTE, fontsize=12)
    ax.set_ylabel("Network output (dashed: 0.1% false-alarm threshold)", color=MUTE, fontsize=12)
    ax.grid(color=GRID)
    ax.legend(frameon=False, fontsize=12, loc="upper left")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.tight_layout()
    fig.savefig("results/figures/mbhb1_validation.png", dpi=170, facecolor="white")
    json.dump(res, open("results/mbhb1_validation.json", "w"))
    print("wrote results/figures/mbhb1_validation.png, results/mbhb1_validation.json")


if __name__ == "__main__":
    main()
