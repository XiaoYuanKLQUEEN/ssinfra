"""Continual LoRA + FP32 Decision-Head Fine-Tuning of S²-MAS YN-9b on SocSci210 (75%) + Psych-101 (25%).

Strictly READ-ONLY on `/mnt/afs/260010107/models/YN-9b` and `/mnt/afs/260010107/models/Qwen3.5-9B`.
Saves brand-new standalone YN-9b-compatible package to:
  `/mnt/afs/260010107/projects/guojiamei/ssinfra/models/YN-9b-SocPsych`
AND also saves a balanced LoRA+Head linear interpolation checkpoint (`alpha=0.55`) to:
  `/mnt/afs/260010107/projects/guojiamei/ssinfra/models/YN-9b-SocPsych-Merged`
so both pure adapted & merged checkpoints can be compared cleanly!
"""

from __future__ import annotations

import argparse
import copy
import json
import math
from pathlib import Path
import random
import shutil
import sys
import time
from typing import Any, Dict, List, Tuple

import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, Qwen3_5ForConditionalGeneration


def load_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def evaluate_val(
    backbone: Any,
    head: torch.nn.Linear,
    tokenizer: Any,
    rows: List[Dict[str, Any]],
    encode_rows_fn: Any,
    pooled_hidden_fn: Any,
    max_length: int,
    device: torch.device,
    max_eval: int = 320,
) -> Dict[str, Any]:
    backbone.eval()
    head.eval()
    subset = rows[:max_eval]
    by_src: Dict[str, Dict[str, float]] = {}
    total_loss = 0.0
    total_ok = 0
    total_n = 0

    with torch.inference_mode():
        for start in range(0, len(subset), 4):
            batch_rows = subset[start : start + 4]
            try:
                tokens, counts, _ = encode_rows_fn(batch_rows, tokenizer, max_length)
            except Exception:
                continue
            flat_scores = []
            for offset in range(0, tokens["input_ids"].shape[0], 24):
                chosen = slice(offset, offset + 24)
                blen = int(tokens["attention_mask"][chosen].sum(-1).max())
                b = {k: v[chosen, :blen].to(device) for k, v in tokens.items()}
                feats = pooled_hidden_fn(backbone, b)
                flat_scores.append(head(feats).squeeze(-1))
            scores = torch.cat(flat_scores)
            for row, logits in zip(batch_rows, scores.split(counts)):
                lbl_idx = row["candidate_ids"].index(row["label"])
                loss = float(F.cross_entropy(logits.unsqueeze(0), torch.tensor([lbl_idx], device=device)).item())
                pred_idx = int(logits.argmax().item())
                ok = int(pred_idx == lbl_idx)
                src = row.get("source", "all")
                if src not in by_src:
                    by_src[src] = {"loss": 0.0, "ok": 0.0, "n": 0.0}
                by_src[src]["loss"] += loss
                by_src[src]["ok"] += ok
                by_src[src]["n"] += 1
                total_loss += loss
                total_ok += ok
                total_n += 1

    out: Dict[str, Any] = {
        "n": total_n,
        "loss": round(total_loss / max(1, total_n), 4),
        "acc": round(100.0 * total_ok / max(1, total_n), 2),
        "by_source": {},
    }
    for s, d in by_src.items():
        out["by_source"][s] = {
            "n": int(d["n"]),
            "loss": round(d["loss"] / max(1, d["n"]), 4),
            "acc": round(100.0 * d["ok"] / max(1, d["n"]), 2),
        }
    return out


def save_yn9b_package(
    out_dir: Path,
    orig_pkg_dir: Path,
    backbone: Any,
    head_weight: torch.Tensor,
    head_meta: Dict[str, Any],
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    for fname in ("decision_config.json", "qwen_decision.py"):
        src = orig_pkg_dir / fname
        if src.exists():
            shutil.copy2(src, out_dir / fname)
    adapter_dir = out_dir / "adapter"
    if adapter_dir.exists():
        shutil.rmtree(adapter_dir)
    backbone.save_pretrained(str(adapter_dir))
    saved_head = dict(head_meta)
    saved_head["head_state_dict"] = {"weight": head_weight.detach().cpu().float()}
    torch.save(saved_head, out_dir / "head.pt")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--orig-package", default="/mnt/afs/260010107/models/YN-9b")
    ap.add_argument("--upstream-model", default="/mnt/afs/260010107/models/Qwen3.5-9B")
    ap.add_argument("--data-dir", default="/mnt/afs/260010107/projects/guojiamei/ssinfra/training/data_socpsych")
    ap.add_argument("--out-dir", default="/mnt/afs/260010107/projects/guojiamei/ssinfra/models/YN-9b-SocPsych")
    ap.add_argument("--merged-dir", default="/mnt/afs/260010107/projects/guojiamei/ssinfra/models/YN-9b-SocPsych-Merged")
    ap.add_argument("--merge-alpha", type=float, default=0.55)
    ap.add_argument("--max-train-rows", type=int, default=6000)
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--grad-accum", type=int, default=16)
    ap.add_argument("--lr-lora", type=float, default=2e-5)
    ap.add_argument("--lr-head", type=float, default=8e-5)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    orig_pkg = Path(args.orig_package)
    if str(orig_pkg) not in sys.path:
        sys.path.insert(0, str(orig_pkg))
    from qwen_decision import encode_rows, pooled_hidden, read_config  # type: ignore
    from peft import PeftModel  # type: ignore

    torch.manual_seed(args.seed)
    random.seed(args.seed)
    device = torch.device("cuda")

    cfg = read_config(orig_pkg)
    max_length = int(cfg["max_length"])
    saved_head = torch.load(orig_pkg / "head.pt", map_location="cpu", weights_only=True)
    width = int(saved_head["hidden_size"])
    orig_head_w = saved_head["head_state_dict"]["weight"].clone().float()

    print(f"[train] Loading base={args.upstream_model} + YN-9b LoRA from {orig_pkg} (READ-ONLY)...", flush=True)
    t0 = time.time()
    tokenizer = AutoTokenizer.from_pretrained(args.upstream_model, local_files_only=True)
    tokenizer.padding_side = "right"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    base_model = Qwen3_5ForConditionalGeneration.from_pretrained(
        args.upstream_model,
        local_files_only=True,
        dtype=torch.bfloat16,
        device_map={"": "cuda"},
        attn_implementation="sdpa",
    )
    base_model.requires_grad_(False)
    backbone = PeftModel.from_pretrained(base_model, orig_pkg / "adapter", is_trainable=True)
    backbone.enable_input_require_grads()
    backbone.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    # Keep a CPU snapshot of original trainable LoRA parameters for zero-retrain LoRA Merging!
    orig_lora_state = {
        k: v.detach().cpu().clone()
        for k, v in backbone.named_parameters()
        if v.requires_grad
    }

    head = torch.nn.Linear(width, 1, bias=False, dtype=torch.float32)
    head.load_state_dict(saved_head["head_state_dict"], strict=True)
    head.to(device)

    n_lora = sum(p.numel() for p in backbone.parameters() if p.requires_grad)
    print(f"[train] Loaded in {time.time()-t0:.1f}s | trainable LoRA params={n_lora:,} + head={width:,}", flush=True)

    data_dir = Path(args.data_dir)
    train_rows = load_jsonl(data_dir / "train.jsonl")
    val_rows = load_jsonl(data_dir / "val.jsonl")
    if args.max_train_rows > 0 and len(train_rows) > args.max_train_rows:
        train_rows = train_rows[: args.max_train_rows]

    print(f"[train] Evaluating BASELINE YN-9b on held-out val ({len(val_rows)} rows)...", flush=True)
    val_before = evaluate_val(backbone, head, tokenizer, val_rows, encode_rows, pooled_hidden, max_length, device)
    print(f"[VAL BEFORE] {json.dumps(val_before)}", flush=True)

    lora_params = [p for p in backbone.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(
        [
            {"params": lora_params, "lr": args.lr_lora, "weight_decay": args.weight_decay},
            {"params": head.parameters(), "lr": args.lr_head, "weight_decay": 0.0},
        ]
    )

    total_rows = len(train_rows) * args.epochs
    total_opt_steps = max(1, math.ceil(total_rows / args.grad_accum))
    warmup_steps = max(5, int(total_opt_steps * 0.06))

    def _lr_mult(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        prog = (step - warmup_steps) / max(1, total_opt_steps - warmup_steps)
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, _lr_mult)

    backbone.train()
    head.train()
    optimizer.zero_grad(set_to_none=True)

    opt_step = 0
    seen_rows = 0
    skipped_rows = 0
    running_loss = 0.0
    running_ok = 0
    running_n = 0
    train_log: List[Dict[str, Any]] = []
    t_train = time.time()

    for ep in range(args.epochs):
        rng = random.Random(args.seed + ep)
        rng.shuffle(train_rows)
        for row in train_rows:
            try:
                tokens, counts, seq_len = encode_rows([row], tokenizer, max_length)
            except Exception:
                skipped_rows += 1
                continue
            if seq_len > 1536:
                skipped_rows += 1
                continue

            batch = {k: v.to(device) for k, v in tokens.items()}
            feats = pooled_hidden(backbone, batch)
            logits = head(feats).squeeze(-1)
            lbl_idx = row["candidate_ids"].index(row["label"])
            loss = F.cross_entropy(logits.unsqueeze(0), torch.tensor([lbl_idx], device=device))
            (loss / args.grad_accum).backward()

            running_loss += float(loss.item())
            running_ok += int(int(logits.argmax().item()) == lbl_idx)
            running_n += 1
            seen_rows += 1

            if seen_rows % args.grad_accum == 0:
                torch.nn.utils.clip_grad_norm_(lora_params + list(head.parameters()), 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                opt_step += 1

                if opt_step % 25 == 0 or opt_step == total_opt_steps:
                    elapsed = time.time() - t_train
                    rec = {
                        "opt_step": opt_step,
                        "total_opt_steps": total_opt_steps,
                        "seen_rows": seen_rows,
                        "train_loss": round(running_loss / max(1, running_n), 4),
                        "train_acc": round(100.0 * running_ok / max(1, running_n), 2),
                        "lr_lora": round(optimizer.param_groups[0]["lr"], 7),
                        "elapsed_sec": round(elapsed, 1),
                        "rows_per_sec": round(seen_rows / max(elapsed, 1e-3), 2),
                    }
                    train_log.append(rec)
                    print(
                        f"  [step {opt_step:4d}/{total_opt_steps}] rows={seen_rows} | loss={rec['train_loss']:.4f} | "
                        f"acc={rec['train_acc']:.1f}% | {rec['rows_per_sec']:.2f} rows/s | {elapsed:.0f}s",
                        flush=True,
                    )
                    running_loss = 0.0
                    running_ok = 0
                    running_n = 0

    # Flush remainder gradients
    if seen_rows % args.grad_accum != 0:
        torch.nn.utils.clip_grad_norm_(lora_params + list(head.parameters()), 1.0)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)

    train_wall = round(time.time() - t_train, 1)
    print(f"[train] Finished {seen_rows} rows (skipped={skipped_rows}) in {train_wall}s. Evaluating held-out val...", flush=True)
    val_after = evaluate_val(backbone, head, tokenizer, val_rows, encode_rows, pooled_hidden, max_length, device)
    print(f"[VAL AFTER]  {json.dumps(val_after)}", flush=True)

    # 1. Save pure YN-9b-SocPsych checkpoint
    out_dir = Path(args.out_dir)
    save_yn9b_package(out_dir, orig_pkg, backbone, head.weight, saved_head)
    print(f"[SAVED] Pure new checkpoint -> {out_dir}", flush=True)

    # 2. Save balanced LoRA+Head Linear Merge checkpoint (zero extra training cost!)
    alpha = float(args.merge_alpha)
    new_head_w = head.weight.detach().cpu().float().clone()
    merged_head_w = alpha * new_head_w + (1.0 - alpha) * orig_head_w
    with torch.no_grad():
        for k, p in backbone.named_parameters():
            if k in orig_lora_state:
                p.copy_(alpha * p.detach().float() + (1.0 - alpha) * orig_lora_state[k].to(p.device).float())
        head.weight.copy_(merged_head_w.to(device))

    val_merged = evaluate_val(backbone, head, tokenizer, val_rows, encode_rows, pooled_hidden, max_length, device)
    print(f"[VAL MERGED alpha={alpha}] {json.dumps(val_merged)}", flush=True)
    merged_dir = Path(args.merged_dir)
    save_yn9b_package(merged_dir, orig_pkg, backbone, merged_head_w, saved_head)
    print(f"[SAVED] Merged checkpoint (alpha={alpha}) -> {merged_dir}", flush=True)

    summary = {
        "orig_package_untouched": str(orig_pkg),
        "new_package": str(out_dir),
        "merged_package": str(merged_dir),
        "merge_alpha": alpha,
        "seen_rows": seen_rows,
        "skipped_rows": skipped_rows,
        "train_wall_sec": train_wall,
        "val_before": val_before,
        "val_after_pure": val_after,
        "val_after_merged": val_merged,
        "train_log": train_log,
    }
    (out_dir / "training_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    (merged_dir / "training_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print("[TRAINING COMPLETE]", flush=True)


if __name__ == "__main__":
    main()
