"""Detection rate and AUC by days before merger for the 5M-window A and A+E models (writes results/*_by_days_5m.json).
Needs saved model outputs (npz with o, y, m) and data/test_15_20gpc/snr.npy."""
import json, sys, numpy as np
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "training"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "lib"))

from train_compare import auc
d = sys.argv[1]
snr = np.load("data/test_15_20gpc/snr.npy")
edges = [0, 1, 3, 7, 15, 30.01]
bins = ["0-1 d", "1-3 d", "3-7 d", "7-15 d", "15-30 d"]
det, au = {}, {}
for key, f in (("A", "full250k_A_out.npz"), ("A+E", "test_15_20gpc_full_out.npz")):
    z = np.load(f"{d}/{f}"); o, y, days = z["o"], z["y"] > 0, z["m"][:, 1]
    thr = np.quantile(o[~y], 1 - 0.001)
    det[key] = {"all": [], "snr8": []}; au[key] = {"all": [], "snr8": []}
    for lo, hi in zip(edges[:-1], edges[1:]):
        for nm, extra in (("all", np.ones_like(y)), ("snr8", snr >= 8)):
            s = y & (days >= lo) & (days < hi) & extra
            det[key][nm].append(float(100 * (o[s] > thr).mean()))
            au[key][nm].append(float(auc(np.concatenate([o[s], o[~y]]), np.r_[np.ones(s.sum(), bool), np.zeros((~y).sum(), bool)])))
    print(key, "thr", thr, "n pos", y.sum(), "overall auc", auc(o, y))
note = "5M-window (1000-shard) models, Canny labels, 15-20 Gpc test set; "
json.dump({"note": note + "% of signal windows above the threshold giving 0.1% false alarms on noise windows", "bins": bins, "runs": det}, open("results/detection_by_days_5m.json", "w"), indent=1)
json.dump({"note": note + "AUC of signal windows in each days-before-merger bin vs all noise windows", "bins": bins, "runs": au}, open("results/auc_by_days_5m.json", "w"), indent=1)
for k in ("A", "A+E"): print(k, "det", np.round(det[k]["all"], 1), np.round(det[k]["snr8"], 1), "auc", np.round(au[k]["all"], 3), np.round(au[k]["snr8"], 3))
