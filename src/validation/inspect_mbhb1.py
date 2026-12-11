"""Look at the Spritz mbhb1 validation file before running any model on it.

    python src/validation/inspect_mbhb1.py            # writes results/figures/mbhb1_inspect.png
Top: daily RMS of TDI A for the observed-clean series and the noise-free signal.
Bottom: model-style 128x128 images (the same pipeline as training) of A for two windows
(ending at the merger, and 10 days earlier) from the clean series and from the signal alone.
"""
import sys

import h5py
import matplotlib.pyplot as plt
import numpy as np

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lib"))

from spectrograms import DAY, power_image, normalize, to_ae

PATH = sys.argv[1] if len(sys.argv) > 1 else "data/LDC2_spritz_mbhb1_training_v2.h5"
T_MERGER = 133.41      # days
INK, MUTE, GRID = "#1F2A37", "#6B7280", "#E5E7EB"


def main():
    with h5py.File(PATH) as f:
        cl, sk = f["clean/tdi"][:].ravel(), f["sky/tdi"][:].ravel()
        dt = float(f["clean/tdi"].attrs["dt"])
    t = cl["t"] / DAY
    a_cl = to_ae(cl["X"], cl["Y"], cl["Z"])[0]
    a_sk = to_ae(sk["X"], sk["Y"], sk["Z"])[0]
    print(f"{len(t)} samples, dt {dt} s, day {t[0]:.2f} to {t[-1]:.2f}; NaNs clean {np.isnan(a_cl).sum()}, sky {np.isnan(a_sk).sum()}")
    print(f"first full 10-day window ends day {t[0] + 10:.2f} = {T_MERGER - (t[0] + 10):.1f} d before the merger")

    n = int(DAY / dt)
    nd = len(t) // n
    rms = lambda a: np.sqrt((a[: nd * n].reshape(nd, n) ** 2).mean(axis=1))
    day = t[: nd * n].reshape(nd, n)[:, 0]

    fig = plt.figure(figsize=(11, 8))
    gs = fig.add_gridspec(2, 4, height_ratios=[1, 1.15], hspace=0.38, wspace=0.12)
    ax = fig.add_subplot(gs[0, :])
    ax.semilogy(day, rms(a_cl), color="#6B7280", lw=2, label="Observed (clean): signal + noise")
    ax.semilogy(day, rms(a_sk), color="#D55E00", lw=2, label="Signal only")
    ax.axvline(T_MERGER, color=INK, ls="--", lw=1.2)
    ax.text(T_MERGER - 0.3, ax.get_ylim()[1] * 0.6, "merger", ha="right", color=INK, fontsize=12)
    ax.set_xlabel("Day", color=MUTE, fontsize=12)
    ax.set_ylabel("Daily RMS of TDI A", color=MUTE, fontsize=12)
    ax.grid(color=GRID)
    ax.legend(frameon=False, fontsize=12, loc="upper left")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)

    wlen = int(10 * DAY / dt)
    cases = [("clean, ends at merger", a_cl, T_MERGER - 0.01), ("clean, 10 d before", a_cl, T_MERGER - 10),
             ("signal only, ends at merger", a_sk, T_MERGER - 0.01), ("signal only, 10 d before", a_sk, T_MERGER - 10)]
    for k, (name, a, end_day) in enumerate(cases):
        end = int(np.searchsorted(t, end_day))
        img = normalize(power_image(a[end - wlen:end], dt))
        axi = fig.add_subplot(gs[1, k])
        axi.imshow(img, origin="lower", aspect="auto", cmap="viridis", vmin=-3, vmax=5,
                   extent=[-10, 0, np.log10(3e-4), np.log10(0.1)])
        axi.set_title(name, fontsize=11, color=INK)
        axi.set_xlabel("Days to window end", color=MUTE, fontsize=10)
        if k == 0:
            axi.set_ylabel("log10 frequency [Hz]", color=MUTE, fontsize=10)
        else:
            axi.set_yticks([])
    fig.savefig("results/figures/mbhb1_inspect.png", dpi=170, facecolor="white", bbox_inches="tight")
    print("wrote results/figures/mbhb1_inspect.png")


if __name__ == "__main__":
    main()
