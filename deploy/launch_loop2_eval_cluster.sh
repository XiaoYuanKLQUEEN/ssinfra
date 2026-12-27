#!/usr/bin/env bash
set -euo pipefail

ROOT="/data/projects/guojiamei/ssinfra"
rm -f "$ROOT"/runtime/loop2-*_endpoint.json
JOB_LIST="$ROOT/runtime/loop2_eval_job_ids.txt"
: > "$JOB_LIST"

submit_5090() {
    local tag="$1"
    local pkg="$2"
    local sname="$3"
    local port="$4"
    echo ">>> Submitting $tag ($sname, port=$port) ..."
    local out
    out="$(NODE_TAG="$tag" PACKAGE_PATH="$pkg" SERVED_NAME="$sname" PORT="$port" HOLD_HOURS=2 bash "$ROOT/deploy/submit_5090_yn9b.sh" 2>&1)"
    echo "$out"
    local jid
    jid="$(echo "$out" | grep -oE 'pt-[a-z0-9]+' | head -n 1 || true)"
    if [[ -n "$jid" ]]; then
        echo "${tag}=${jid}" >> "$JOB_LIST"
    fi
}

submit_5090 "loop2-orig" "/mnt/afs/260010107/models/YN-9b"                                      "yn9b-orig"  30201
submit_5090 "loop2-v1"   "/mnt/afs/260010107/projects/guojiamei/ssinfra/models/YN-9b-SocPsych"  "yn9b-v1"    30202
submit_5090 "loop2-v2a"  "/mnt/afs/260010107/projects/guojiamei/ssinfra/models/YN-9b-Gen-v2A"   "yn9b-v2a"   30203
submit_5090 "loop2-v2b"  "/mnt/afs/260010107/projects/guojiamei/ssinfra/models/YN-9b-Gen-v2B"   "yn9b-v2b"   30204

echo "=== LOOP 2 EVAL JOBS ==="
cat "$JOB_LIST"
