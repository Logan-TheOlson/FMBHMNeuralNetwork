#!/bin/bash
# Overnight pipeline (resumable: re-running skips finished shards and finished runs).
#   1. generate data/train_100x (first 100 shards of the 250k set, seed 0) and
#      data/test_15_20gpc_x (seed 2, 15-20 Gpc), each with 4 extra channels, on the GPU path
#   2. check channels 0,1 / labels / meta are bit-identical to the existing datasets
#   3. input-representation runs AE (control), AEL, AEX, AELX  (100 shards, 4 epochs, as results/subset100_alldist.json)
#   4. the 16-epoch run on the old 100 shards
# Launch with a memory cap so a runaway can only kill this job, not the desktop:
#   systemd-run --user --scope -p MemoryMax=22G -p MemorySwapMax=0 ./src/runs/run_overnight.sh > logs/overnight.log 2>&1
cd "$(dirname "$0")/../.." || exit 1
mkdir -p logs
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
PY=.venv/bin/python
say() { echo "[$(date +%H:%M:%S)] $*"; }
V="/run/media/logan/New Volume/fmbh"
[ -f data/train_250k/manifest.json ] && [ -f data/test_15_20gpc/manifest.json ] || { say "FATAL: data drive not mounted"; exit 1; }
mkdir -p "$V/train_100x" "$V/test_15_20gpc_x"
ln -sfn "$V/train_100x" data/train_100x; ln -sfn "$V/test_15_20gpc_x" data/test_15_20gpc_x
ndone() { ls "$1"/shard_*_y.npy 2>/dev/null | wc -l; }

gen() {   # gen <train|test> ; launches parts, part 0 first so the manifest exists before the rest
  local n args out
  if [ "$1" = train ]; then n=5; out=data/train_100x; args="--events 25000 --seed 0"
  else n=2; out=data/test_15_20gpc_x; args="--events 5000 --seed 2 --dmin 15 --dmax 20"; fi
  $PY src/generate/dataset.py $args --extra-channels --device cuda --part 0/$n --out $out > logs/gen_$1_x_0.log 2>&1 &
  sleep 20
  for p in $(seq 1 $((n-1))); do
    $PY src/generate/dataset.py $args --extra-channels --device cuda --part $p/$n --out $out > logs/gen_$1_x_$p.log 2>&1 &
  done
}
for attempt in 1 2; do
  [ "$(ndone data/train_100x)" -ge 100 ] && [ "$(ndone data/test_15_20gpc_x)" -ge 20 ] && break
  say "generation attempt $attempt"; gen train; gen test; wait
done
say "shards: train $(ndone data/train_100x)/100  test $(ndone data/test_15_20gpc_x)/20"
[ "$(ndone data/train_100x)" -ge 100 ] && [ "$(ndone data/test_15_20gpc_x)" -ge 20 ] || { say "FATAL: generation incomplete"; exit 1; }

say "verifying new data against the existing datasets"
$PY - <<'PYEOF' || { say "FATAL: verification failed"; exit 1; }
import numpy as np
for new, old, ids in (("data/train_100x", "data/train_250k", (0, 50, 99)), ("data/test_15_20gpc_x", "data/test_15_20gpc", (0, 10, 19))):
    for i in ids:
        f = lambda d, k: np.load(f"{d}/shard_{i:05d}_{k}.npy")
        xn, xo = f(new, "x"), f(old, "x")
        assert xn.shape[1:] == (128, 128, 6) and xo.shape[1:] == (128, 128, 2), (xn.shape, xo.shape)
        assert np.array_equal(xn[..., :2], xo), f"{new} shard {i}: channels 0,1 differ from {old}"
        assert np.array_equal(f(new, "y"), f(old, "y")) and np.array_equal(f(new, "meta"), f(old, "meta")), f"{new} shard {i}: labels/meta differ"
        assert np.isfinite(xn.astype(np.float32)).all(), f"{new} shard {i}: non-finite"
        print("ok", new, i)
PYEOF

for m in AE AEL AEX AELX; do
  n=input_$m
  [ -f results/$n.json ] && { say "skip $n (done)"; continue; }
  say "train $n"
  $PY src/training/train_compare.py --train data/train_100x --test data/test_15_20gpc_x --name $n --models $m \
      --epochs 4 --lr 1e-4 --clipnorm 1 --require-gpu --save-model > logs/$n.log 2>&1 || say "FAILED $n"
done
if [ ! -f results/epochs16_100shards.json ]; then
  say "train epochs16_100shards"
  $PY src/training/train_compare.py --train data/train_250k --test data/test_15_20gpc --name epochs16_100shards --models AE \
      --epochs 16 --lr 1e-4 --clipnorm 1 --patience 3 --max-train-shards 100 --require-gpu --save-model \
      > logs/epochs16_100shards.log 2>&1 || say "FAILED epochs16_100shards"
fi
say "ALL DONE"
