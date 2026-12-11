#!/bin/bash
# Hidden-layer width sweep: A+E, 100 shards (500k windows), same settings as results/subset100_alldist.json
# (lr 1e-4, clipnorm 1, 4 epochs, seed 0), only the dense widths change. Run from the repo root.
cd "$(dirname "$0")/../.."
mkdir -p logs
for d in "32,32,16" "128,128,64" "256,256,128" "512,512,256"; do
  n="width_${d//,/_}"
  [ -f "results/$n.json" ] && continue
  .venv/bin/python src/training/train_compare.py --train data/train_250k --test data/test_15_20gpc --name "$n" \
    --models AE --epochs 4 --lr 1e-4 --clipnorm 1 --max-train-shards 100 --dense "$d" \
    --require-gpu --save-model > "logs/$n.log" 2>&1
done
