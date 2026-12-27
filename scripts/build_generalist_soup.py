"""Build Multi-Loop Generalist Model Soups (LoRA + FP32 Decision Head linear interpolation) on CPU in <5s.

Strictly READ-ONLY on all source checkpoints (including untouched `/data/models/YN-9b`).
Produces 3 genuinely distinct Multi-Loop Soups from diverse recipes/seeds (Orig, v1, v2A, v2B).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
from typing import Dict, List, Tuple

import torch
from safetensors.torch import load_file, save_file


def _load_lora_tensors(pkg_dir: Path) -> Dict[str, torch.Tensor]:
    st_path = pkg_dir / "adapter" / "adapter_model.safetensors"
    if st_path.exists():
        return load_file(str(st_path))
    bin_path = pkg_dir / "adapter" / "adapter_model.bin"
    if bin_path.exists():
        return torch.load(bin_path, map_location="cpu", weights_only=True)
    raise FileNotFoundError(f"No adapter weights found in {pkg_dir / 'adapter'}")


def build_soup(
    out_dir: Path,
    orig_pkg: Path,
    weighted_pkgs: List[Tuple[Path, float]],
    meta_note: str,
) -> None:
    total_w = sum(w for _, w in weighted_pkgs)
    norm_pkgs = [(p, w / total_w) for p, w in weighted_pkgs]

    lora_sum: Dict[str, torch.Tensor] = {}
    head_sum: torch.Tensor | None = None
    head_template = torch.load(orig_pkg / "head.pt", map_location="cpu", weights_only=True)

    for pkg, w in norm_pkgs:
        lt = _load_lora_tensors(pkg)
        for k, v in lt.items():
            if k not in lora_sum:
                lora_sum[k] = v.float() * w
            else:
                lora_sum[k] = lora_sum[k] + v.float() * w
        hd = torch.load(pkg / "head.pt", map_location="cpu", weights_only=True)
        hw = hd["head_state_dict"]["weight"].float()
        head_sum = hw * w if head_sum is None else head_sum + hw * w

    ref_lora = _load_lora_tensors(orig_pkg)
    lora_out = {k: v.to(dtype=ref_lora[k].dtype) for k, v in lora_sum.items()}

    out_dir.mkdir(parents=True, exist_ok=True)
    for fname in ("decision_config.json", "qwen_decision.py"):
        shutil.copy2(orig_pkg / fname, out_dir / fname)

    adp_out = out_dir / "adapter"
    if adp_out.exists():
        shutil.rmtree(adp_out)
    adp_out.mkdir(parents=True, exist_ok=True)
    shutil.copy2(orig_pkg / "adapter" / "adapter_config.json", adp_out / "adapter_config.json")
    save_file(lora_out, str(adp_out / "adapter_model.safetensors"))

    saved_head = dict(head_template)
    saved_head["head_state_dict"] = {"weight": head_sum.float()}
    torch.save(saved_head, out_dir / "head.pt")

    meta = {
        "note": meta_note,
        "recipe": [{"package": str(p), "weight": round(w, 4)} for p, w in norm_pkgs],
        "orig_untouched": str(orig_pkg),
    }
    (out_dir / "soup_meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[SOUP BUILT] {out_dir} <- {meta['recipe']}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--orig", default="/data/models/YN-9b")
    ap.add_argument("--v1", default="/data/projects/guojiamei/ssinfra/models/YN-9b-SocPsych")
    ap.add_argument("--v2a", default="/data/projects/guojiamei/ssinfra/models/YN-9b-Gen-v2A")
    ap.add_argument("--v2b", default="/data/projects/guojiamei/ssinfra/models/YN-9b-Gen-v2B")
    ap.add_argument("--models-root", default="/data/projects/guojiamei/ssinfra/models")
    args = ap.parse_args()

    orig, v1, v2a, v2b = Path(args.orig), Path(args.v1), Path(args.v2a), Path(args.v2b)
    mroot = Path(args.models_root)

    # Soup 1: 4-Way Multi-Loop Balanced Soup (Orig + v1 + v2A + v2B)
    build_soup(
        mroot / "YN-9b-Soup-L12-Balanced",
        orig,
        [(orig, 0.15), (v1, 0.35), (v2a, 0.25), (v2b, 0.25)],
        "4-Way Multi-Loop Generalist Soup combining v1 low-INV/Psych, v2A lowest-loss, v2B 100%-DIR, and Orig anchor.",
    )
    # Soup 2: Loop 2 Dual-Recipe Soup (Orig + v2A + v2B)
    build_soup(
        mroot / "YN-9b-Soup-V2AB",
        orig,
        [(orig, 0.10), (v2a, 0.45), (v2b, 0.45)],
        "Loop 2 Dual-Recipe Soup blending v2A plasticity and v2B L2-anchored stability.",
    )
    # Soup 3: Zero-Dilution v1 + v2B Generalist Soup
    build_soup(
        mroot / "YN-9b-Soup-V12B",
        orig,
        [(v1, 0.40), (v2b, 0.60)],
        "Zero-dilution cross-loop soup combining v1 (75% SocSci + 25% Psych) and v2B (L2-anchored + dynamic anchors).",
    )


if __name__ == "__main__":
    main()
