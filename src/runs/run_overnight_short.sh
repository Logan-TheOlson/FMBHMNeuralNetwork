#!/bin/bash
# Short-FFT input runs (resumable: re-running skips finished shards and finished runs).
#   1. generate data/train_100s (same 100 shards / seed as train_100x) and data/test_15_20gpc_s
#      (seed 2, 15-20 Gpc) with 8 channels: [A,E], long-FFT [A,E], cross Re/Im, short-FFT [A,E] (nperseg 512)
#   2. check channels 0-5 / labels / meta are bit-identical to train_100x / test_15_20gpc_x, channels 0,1 to the originals
#   3. runs AES, AELS, AEXS, AELXS (100 shards, 4 epochs, same settings as results/input_AE.json)
# Peak RSS is about 3.9 GB per generation process (8 channels), so 3 train + 2 test parts = ~20 GB.
# Launch with a memory cap so a runaway can only kill this job, not the desktop:
#   systemd-run --user --scope -p MemoryMax=22G -p MemorySwapMax=0 ./src/runs/run_overnight_short.sh > logs/overnight_short.log 2>&1
cd "$(dirname "$0")/../.." || exit 1
mkdir -p logs
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
PY=.venv/bin/python
say() { echo "[$(date +%H:%M:%S)] $*"; }
V="/run/media/logan/New Volume/fmbh"
[ -f data/train_250k/manifest.json ] && [ -f data/test_15_20gpc/manifest.json ] || { say "FATAL: data drive not mounted"; exit 1; }
free_gb=$(df -BG --output=avail "$V" | tail -1 | tr -dc 0-9)
[ "$free_gb" -ge 200 ] || { say "FATAL: only ${free_gb} GB free on the data drive, need about 160 GB for the 8-channel shards"; exit 1; }
mkdir -p "$V/train_100s" "$V/test_15_20gpc_s"
ln -sfn "$V/train_100s" data/train_100s; ln -sfn "$V/test_15_20gpc_s" data/test_15_20gpc_s
ndone() { ls "$1"/shard_*_y.npy 2>/dev/null | wc -l; }

gen() {   # gen <train|test> ; launches parts, part 0 first so the manifest exists before the rest
  local n args out
  if [ "$1" = train ]; then n=3; out=data/train_100s; args="--events 25000 --seed 0"
  else n=2; out=data/test_15_20gpc_s; args="--events 5000 --seed 2 --dmin 15 --dmax 20"; fi
  $PY src/generate/dataset.py $args --extra-channels --short-channels --device cuda --part 0/$n --out $out > logs/gen_$1_s_0.log 2>&1 &
  sleep 20
  for p in $(seq 1 $((n-1))); do
    $PY src/generate/dataset.py $args --extra-channels --short-channels --device cuda --part $p/$n --out $out > logs/gen_$1_s_$p.log 2>&1 &
  done
}
for attempt in 1 2; do
  [ "$(ndone data/train_100s)" -ge 100 ] && [ "$(ndone data/test_15_20gpc_s)" -ge 20 ] && break
  say "generation attempt $attempt"; gen train; gen test; wait
done
say "shards: train $(ndone data/train_100s)/100  test $(ndone data/test_15_20gpc_s)/20"
[ "$(ndone data/train_100s)" -ge 100 ] && [ "$(ndone data/test_15_20gpc_s)" -ge 20 ] || { say "FATAL: generation incomplete"; exit 1; }

say "free space on the data drive: $(df -h "$V" | tail -1 | awk '{print $4}')"
say "verifying new data against the existing datasets"
$PY - <<'PYEOF' || { say "FATAL: verification failed"; exit 1; }
import numpy as np
for new, old6, old2, ids in (("data/train_100s", "data/train_100x", "data/train_250k", (0, 50, 99)),
                             ("data/test_15_20gpc_s", "data/test_15_20gpc_x", "data/test_15_20gpc", (0, 10, 19))):
    for i in ids:
        f = lambda d, k: np.load(f"{d}/shard_{i:05d}_{k}.npy")
        xn, x6, x2 = f(new, "x"), f(old6, "x"), f(old2, "x")
        assert xn.shape[1:] == (128, 128, 8) and x6.shape[1:] == (128, 128, 6) and x2.shape[1:] == (128, 128, 2), (xn.shape, x6.shape, x2.shape)
        assert np.array_equal(xn[..., :6], x6), f"{new} shard {i}: channels 0-5 differ from {old6}"
        assert np.array_equal(xn[..., :2], x2), f"{new} shard {i}: channels 0,1 differ from {old2}"
        assert np.array_equal(f(new, "y"), f(old2, "y")) and np.array_equal(f(new, "meta"), f(old2, "meta")), f"{new} shard {i}: labels/meta differ"
        assert np.isfinite(xn.astype(np.float32)).all(), f"{new} shard {i}: non-finite"
        print("ok", new, i)
PYEOF

for m in AES AELS AEXS AELXS; do
  n=input_$m
  [ -f results/$n.json ] && { say "skip $n (done)"; continue; }
  say "train $n"
  $PY src/training/train_compare.py --train data/train_100s --test data/test_15_20gpc_s --name $n --models $m \
      --epochs 4 --lr 1e-4 --clipnorm 1 --require-gpu --save-model > logs/$n.log 2>&1 || say "FAILED $n"
done
say "ALL DONE"
