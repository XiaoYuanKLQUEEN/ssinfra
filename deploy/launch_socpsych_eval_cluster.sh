#!/usr/bin/env bash
set -euo pipefail

ROOT="/data/projects/guojiamei/ssinfra"
PURE_PKG="/mnt/afs/260010107/projects/guojiamei/ssinfra/models/YN-9b-SocPsych"
MERGED_PKG="/mnt/afs/260010107/projects/guojiamei/ssinfra/models/YN-9b-SocPsych-Merged"

rm -f "$ROOT"/runtime/socpsych-*_endpoint.json
JOB_LIST="$ROOT/runtime/socpsych_eval_job_ids.txt"
: > "$JOB_LIST"

submit_one() {
    local script="$1"
    local tag="$2"
    local pkg="$3"
    local sname="$4"
    local port="$5"
    echo ">>> Submitting $tag ($sname, port=$port) ..."
    local out
    out="$(NODE_TAG="$tag" PACKAGE_PATH="$pkg" SERVED_NAME="$sname" PORT="$port" HOLD_HOURS=2 bash "$script" 2>&1)"
    echo "$out"
    local jid
    jid="$(echo "$out" | grep -oE 'pt-[a-z0-9]+' | head -n 1 || true)"
    if [[ -n "$jid" ]]; then
        echo "${tag}=${jid}" >> "$JOB_LIST"
    fi
}

submit_one "$ROOT/deploy/submit_h100_yn9b.sh" "socpsych-pure-h100-1"   "$PURE_PKG"   "s2mas-yn-9b-socpsych"        30101
submit_one "$ROOT/deploy/submit_h100_yn9b.sh" "socpsych-pure-h100-2"   "$PURE_PKG"   "s2mas-yn-9b-socpsych"        30102
submit_one "$ROOT/deploy/submit_5090_yn9b.sh" "socpsych-pure-5090-1"   "$PURE_PKG"   "s2mas-yn-9b-socpsych"        30103
submit_one "$ROOT/deploy/submit_h100_yn9b.sh" "socpsych-merged-h100-1" "$MERGED_PKG" "s2mas-yn-9b-socpsych-merged" 30104
submit_one "$ROOT/deploy/submit_5090_yn9b.sh" "socpsych-merged-5090-1" "$MERGED_PKG" "s2mas-yn-9b-socpsych-merged" 30105

echo "=== SUBMITTED JOB IDS ==="
cat "$JOB_LIST"
