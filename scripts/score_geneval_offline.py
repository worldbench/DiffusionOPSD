#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Decoupled offline GenEval scorer (Mask2Former + OpenCLIP).

Image generation (``scripts/cross_eval.py`` or ``scripts/native_eval.py``) runs
in the main Diffusers/PyTorch environment with ``--prompts data/geneval/test_metadata.jsonl``
and ``--rewards none --images_dir <images_dir>``. Scoring then runs in a
separate MMDetection 2.x environment so MMCV/MMDet never conflict with Diffusers:

    # 1. Generate 2,212 GenEval images (553 prompts x 4 seeds) in the main env:
    python scripts/cross_eval.py \\
      --config sd3_hpsv2 --config_file config/nft.py \\
      --ckpt <path/to/checkpoint/lora> \\
      --prompts data/geneval/test_metadata.jsonl \\
      --rewards none --images_dir outputs/geneval_imgs --out outputs/geneval_imgs/gen.json

    # 2. Score offline in the MMDetection 2.x GenEval env:
    REWARD_CKPT_PATH=/path/to/reward_ckpts \\
    python scripts/score_geneval_offline.py outputs/geneval_imgs

Also accepts a directory containing ``evaluation_results.jsonl`` (with
``sample_id``, ``image_path``, and ``metadata`` fields).

Reporting conventions:
  - ``geneval_overall`` / ``geneval_overall_strict``: official GenEval
    unweighted macro-average across the six subtasks (Ghosh et al., NeurIPS 2023).
  - ``geneval_overall_micro`` / ``geneval_overall_strict_micro``: sample-level
    micro-average across all evaluated images.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
import os
from pathlib import Path
import sys
from typing import Any

import numpy as np
from PIL import Image


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_METADATA = ROOT / "data" / "geneval" / "test_metadata.jsonl"
TAGS = ("single_object", "two_object", "counting", "colors", "position", "color_attr")


def load_eval_records(output_dir: str, metadata_path: str | Path = DEFAULT_METADATA) -> list[dict[str, Any]]:
    """Load (image_path, metadata) pairs from either prompts.jsonl or evaluation_results.jsonl."""
    eval_results_path = os.path.join(output_dir, "evaluation_results.jsonl")
    prompts_path = os.path.join(output_dir, "prompts.jsonl")

    if os.path.isfile(eval_results_path):
        with open(eval_results_path, "r", encoding="utf-8") as f:
            raw = [json.loads(line) for line in f if line.strip()]
        by_id: dict[Any, dict[str, Any]] = {}
        for row in raw:
            by_id[row["sample_id"]] = row
        return [by_id[k] for k in sorted(by_id)]

    if os.path.isfile(prompts_path):
        with open(metadata_path, "r", encoding="utf-8") as f:
            metadata_rows = [json.loads(line) for line in f if line.strip()]
        with open(prompts_path, "r", encoding="utf-8") as f:
            prompt_rows = [json.loads(line) for line in f if line.strip()]
        records: list[dict[str, Any]] = []
        for row in prompt_rows:
            idx = int(row["index"])
            if idx < 0 or idx >= len(metadata_rows):
                raise IndexError(
                    f"prompts.jsonl index {idx} out of range for metadata file {metadata_path} "
                    f"(len={len(metadata_rows)})"
                )
            meta = metadata_rows[idx]
            if row.get("prompt") != meta.get("prompt"):
                raise ValueError(
                    f"Prompt mismatch at index {idx}: prompts.jsonl has {row.get('prompt')!r}, "
                    f"metadata has {meta.get('prompt')!r}"
                )
            image_path = row.get("image_path") or os.path.join(output_dir, row["file"])
            records.append({"sample_id": idx, "image_path": image_path, "metadata": meta})
        records.sort(key=lambda r: int(r["sample_id"]))
        return records

    raise FileNotFoundError(
        f"Neither {eval_results_path} nor {prompts_path} found under {output_dir}. "
        "Generate images first with scripts/cross_eval.py or scripts/native_eval.py "
        "using --prompts data/geneval/test_metadata.jsonl --images_dir <dir> --rewards none."
    )


def aggregate_geneval_scores(
    rewards_all: list[float],
    strict_all: list[float],
    grouped: dict[str, list[float]],
    grouped_strict: dict[str, list[float]],
) -> dict[str, Any]:
    """Compute official 6-subtask macro-mean and sample-level micro-mean GenEval metrics."""

    def task_mean(d: dict[str, list[float]], tag: str) -> float:
        vals = [x for x in d.get(tag, []) if x != -10.0]
        return float(np.mean(vals)) if vals else float("nan")

    per_task = {t: task_mean(grouped, t) for t in TAGS if t in grouped}
    per_task_strict = {t: task_mean(grouped_strict, t) for t in TAGS if t in grouped_strict}

    macro_vals = [v for v in per_task.values() if np.isfinite(v)]
    macro_strict_vals = [v for v in per_task_strict.values() if np.isfinite(v)]
    overall_macro = float(np.mean(macro_vals)) if macro_vals else float("nan")
    overall_strict_macro = float(np.mean(macro_strict_vals)) if macro_strict_vals else float("nan")
    overall_micro = float(np.mean(rewards_all)) if rewards_all else float("nan")
    overall_strict_micro = float(np.mean(strict_all)) if strict_all else float("nan")

    return {
        "geneval_overall": overall_macro,
        "geneval_overall_strict": overall_strict_macro,
        "geneval_overall_micro": overall_micro,
        "geneval_overall_strict_micro": overall_strict_micro,
        "per_task": per_task,
        "per_task_strict": per_task_strict,
        "n_images": len(rewards_all),
    }


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Offline GenEval evaluator (Mask2Former + OpenCLIP).")
    p.add_argument("output_dir", help="Directory holding prompts.jsonl + PNGs (or evaluation_results.jsonl).")
    p.add_argument(
        "--metadata",
        default=str(DEFAULT_METADATA),
        help="GenEval metadata JSONL paired with prompts.jsonl (default: data/geneval/test_metadata.jsonl).",
    )
    p.add_argument("--batch_size", type=int, default=64, help="Detection batch size.")
    p.add_argument(
        "--device",
        default="cuda",
        help="Device type passed to GenEval (use 'cuda', not 'cuda:0', for torch 2.1 autocast compatibility).",
    )
    p.add_argument("--out", default="", help="Output JSON path (default: <output_dir>/geneval_score.json).")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    recs = load_eval_records(args.output_dir, args.metadata)
    print(f"Scoring {len(recs)} unique GenEval images from {args.output_dir}", file=sys.stderr)

    from diffusionopsd.gen_eval import load_geneval

    compute_geneval = load_geneval(args.device)

    bs = int(args.batch_size)
    rewards_all: list[float] = []
    strict_all: list[float] = []
    grouped: dict[str, list[float]] = defaultdict(list)
    grouped_strict: dict[str, list[float]] = defaultdict(list)
    for i in range(0, len(recs), bs):
        chunk = recs[i : i + bs]
        pil = [Image.open(r["image_path"]).convert("RGB") for r in chunk]
        metas = [r["metadata"] for r in chunk]
        _scores, rewards, strict_rewards, group_rewards, group_strict = compute_geneval(
            pil, metas, only_strict=False
        )
        rewards_all.extend(rewards)
        strict_all.extend(strict_rewards)
        for k, v in group_rewards.items():
            grouped[k].extend(v)
        for k, v in group_strict.items():
            grouped_strict[k].extend(v)
        print(f"  scored {min(i + bs, len(recs))}/{len(recs)}", file=sys.stderr)

    out = aggregate_geneval_scores(rewards_all, strict_all, grouped, grouped_strict)
    out_path = args.out or os.path.join(args.output_dir, "geneval_score.json")
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
        f.write("\n")

    print("\n=== GenEval ===")
    print(f"Overall (official 6-task macro):        {out['geneval_overall']:.4f}")
    print(f"Overall (strict, 6-task macro):         {out['geneval_overall_strict']:.4f}")
    print(f"Overall (sample-level micro):           {out['geneval_overall_micro']:.4f}")
    print(f"Overall (strict, sample-level micro):   {out['geneval_overall_strict_micro']:.4f}")
    for t in TAGS:
        if t in out["per_task"]:
            print(f"  {t:<14}: {out['per_task'][t]:.4f}")
    print(f"saved {out_path}")


if __name__ == "__main__":
    main()
