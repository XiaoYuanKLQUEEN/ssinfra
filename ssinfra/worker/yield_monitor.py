"""Non-intrusive local accelerator yield monitor & active-window check for lab machines.

Checks `nvidia-smi` (CUDA), `npu-smi` (Huawei Ascend), and `rocm-smi` (AMD) so volunteer
lab servers automatically pause pulling tasks when a colleague starts a local training job.
"""

from __future__ import annotations

from datetime import datetime
import shutil
import subprocess
from typing import Optional, Tuple


def is_within_active_hours(active_hours: Optional[str]) -> bool:
    """Return True if current local wall-clock time is inside 'HH:MM-HH:MM' (supports overnight)."""
    if not active_hours or "-" not in active_hours:
        return True
    try:
        start_s, end_s = [p.strip() for p in active_hours.split("-", 1)]
        now_mins = datetime.now().hour * 60 + datetime.now().minute
        sh, sm = [int(x) for x in start_s.split(":")]
        eh, em = [int(x) for x in end_s.split(":")]
        start_mins = sh * 60 + sm
        end_mins = eh * 60 + em
        if start_mins <= end_mins:
            return start_mins <= now_mins <= end_mins
        # Overnight window, e.g., 22:00-08:00
        return now_mins >= start_mins or now_mins <= end_mins
    except Exception:
        return True


def check_local_accelerator_busy(
    provider_type: str,
    util_threshold_pct: int = 75,
) -> Tuple[bool, str]:
    """Detect if another local job is heavily utilizing the GPU/NPU. Safely returns False if tool absent."""
    try:
        if provider_type == "local_cuda" and shutil.which("nvidia-smi"):
            out = subprocess.check_output(
                ["nvidia-smi", "--query-gpu=utilization.gpu", "--format=csv,noheader,nounits"],
                timeout=3,
                text=True,
            )
            utils = [int(x.strip()) for x in out.splitlines() if x.strip().isdigit()]
            if utils and max(utils) >= util_threshold_pct:
                return True, f"CUDA GPU busy ({max(utils)}% >= {util_threshold_pct}%)"

        elif provider_type == "local_npu" and shutil.which("npu-smi"):
            out = subprocess.check_output(["npu-smi", "info"], timeout=3, text=True)
            # Lightweight heuristic: check if AI Core usage exceeds threshold
            for line in out.splitlines():
                if "%" in line and "AICore" in line:
                    for token in line.split():
                        if token.endswith("%") and token[:-1].isdigit():
                            if int(token[:-1]) >= util_threshold_pct:
                                return True, f"Ascend NPU busy ({token})"

        elif provider_type == "local_rocm" and shutil.which("rocm-smi"):
            out = subprocess.check_output(["rocm-smi", "--showuse"], timeout=3, text=True)
            for line in out.splitlines():
                if "GPU use (%)" in line:
                    digits = "".join(ch for ch in line.split(":")[-1] if ch.isdigit())
                    if digits and int(digits) >= util_threshold_pct:
                        return True, f"AMD ROCm GPU busy ({digits}%)"
    except Exception:
        return False, "probe_skipped"

    return False, "idle"
