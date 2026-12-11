"""Optimal (matched-filter) SNR of every signal window in a generated dataset.

The dataset generator is deterministic given (seed, shard), so the sources and window
times are re-drawn from the same RNG stream (checked against the stored meta), the
waveform is rebuilt and, for each window,

    rho^2 = sum over channels A, E and rfft bins of |X_k|^2 / amp_k^2

where amp_k is the generator's noise amplitude (so a pure-noise window gives rho^2 ~ 2 per
bin and the sum is the standard 4*df*sum|h|^2/S for a rectangular window).

    python src/generate/compute_snr.py data/test_15_20gpc          # writes <dir>/snr.npy
Rows follow the shards' meta rows; noise-only windows get SNR 0. Also writes one
shard_NNNNN_snr.npy per shard.
"""
import sys
from multiprocessing import Pool

import numpy as np

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lib"))

import shards
from dataset import (DAY, DT, MAX_PRE_MERGER_DAYS, SEG_POST_DAYS, SEG_PRE_DAYS,
                     WINDOW_DAYS, WINDOWS_PER_EVENT, Noise, random_source)
from simulate import mbhb_aet

NWIN = int(WINDOW_DAYS * DAY / DT)
_noise = None


def shard_snr(args):
    global _noise
    directory, i = args
    cfg = shards.read_manifest(directory)["config"]
    if _noise is None:
        _noise = Noise(NWIN)
    amp2 = np.asarray(_noise.amp) ** 2
    amp2[:, 0] = np.inf                                   # drop the DC bin
    n_ev = min(cfg["shard_events"], cfg["n_events"] - i * cfg["shard_events"])
    rng = np.random.default_rng(np.random.SeedSequence(cfg["seed"]).spawn(cfg["n_shards"])[i])
    nseg = int((SEG_PRE_DAYS + SEG_POST_DAYS) * DAY / DT)
    tc = SEG_PRE_DAYS * DAY
    meta = np.load(shards.shard_path(directory, i, "meta"))
    snr = np.zeros(len(meta))
    for ev in range(n_ev):
        src = random_source(rng, tuple(cfg.get("dist_gpc", (1.0, 100.0))))
        a, e, _ = mbhb_aet(src["m1"], src["m2"], src["chi1"], src["chi2"], src["dist_mpc"],
                           src["inc"], src["lam"], src["beta"], src["psi"], src["phi_ref"],
                           tc, nseg, DT, 0.0)
        sig = np.stack([a, e])
        pre = rng.uniform(300.0, MAX_PRE_MERGER_DAYS * DAY, WINDOWS_PER_EVENT)
        rows = meta[ev * 2 * WINDOWS_PER_EVENT:(ev + 1) * 2 * WINDOWS_PER_EVENT]
        assert np.allclose(rows[:WINDOWS_PER_EVENT, 1], pre / DAY) and \
            np.isclose(rows[0, 4], src["dist_mpc"]), f"RNG stream mismatch, shard {i} event {ev}"
        for k, end in enumerate(((tc - pre) / DT).astype(int)):
            x = np.fft.rfft(sig[:, end - NWIN:end], axis=1)
            snr[ev * 2 * WINDOWS_PER_EVENT + k] = np.sqrt(np.sum(np.abs(x) ** 2 / amp2))
    return i, snr


if __name__ == "__main__":
    d = sys.argv[1]
    ids = shards.ShardedDataset(d).shards
    if len(sys.argv) > 2:
        ids = ids[:int(sys.argv[2])]
    with Pool(int(sys.argv[3]) if len(sys.argv) > 3 else 10) as p:
        res = dict(p.imap_unordered(shard_snr, [(d, i) for i in ids]))
    for i in ids:                                    # per-shard files, used by train_compare.py
        np.save(shards.shard_path(d, i, "snr"), res[i])
    out = np.concatenate([res[i] for i in ids])
    np.save(f"{d}/snr.npy" if len(sys.argv) <= 2 else f"{d}/snr_partial.npy", out)
    pos = out[out > 0]
    print(d, len(out), "rows; positive-window SNR percentiles 5/25/50/75/95:",
          np.round(np.percentile(pos, [5, 25, 50, 75, 95]), 1))
