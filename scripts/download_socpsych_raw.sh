#!/usr/bin/env bash
set -euo pipefail
RAW=/data/projects/guojiamei/ssinfra/training/raw
mkdir -p "$RAW"

echo "=== Downloading spaced SocSci210 shards (04, 08, 12, 16) in parallel ==="
for idx in 04 08 12 16; do
    out="$RAW/socsci_${idx}.parquet"
    if [ ! -s "$out" ]; then
        curl -L -s --retry 3 -o "$out" "https://hf-mirror.com/datasets/socratesft/SocSci210/resolve/main/data/train-000${idx}-of-00017.parquet" &
    fi
done

echo "=== Downloading 8 spaced 12MB slices across 859MB Psych-101 in parallel ==="
OFFSETS=(0 105000000 210000000 315000000 420000000 525000000 630000000 740000000)
for i in "${!OFFSETS[@]}"; do
    start="${OFFSETS[$i]}"
    end=$((start + 12000000))
    out="$RAW/psych101_slice_${i}.bin"
    if [ ! -s "$out" ]; then
        curl -L -s --retry 3 --range "${start}-${end}" -o "$out" "https://hf-mirror.com/datasets/marcelbinz/Psych-101/resolve/main/prompts_training.jsonl" &
    fi
done

wait
echo "=== Download complete ==="
ls -lh "$RAW"
