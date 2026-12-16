#!/usr/bin/env bash
# Train all 8 D-NeRF scenes with the final verified configuration.
set -e
cd "$(dirname "$0")"
SCENES="hellwarrior bouncingballs hook jumpingjacks lego mutant standup trex"
for s in $SCENES; do
    if [ -f "output/$s/gaussians_best.pth" ]; then
        echo "skip $s (done)"
        continue
    fi
    echo "=== $s ==="
    python train4d.py -s ../data/$s -m output/$s \
        --iterations 20000 --lambda_bg 2.0 --tau 0.01 --reset_value 0.02 \
        > output_${s}.log 2>&1
done
echo "all scenes done"
