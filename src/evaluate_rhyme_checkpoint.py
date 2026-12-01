#!/usr/bin/env python3
"""Evaluate an SFT or GRPO checkpoint on Shakespearean rhyme quality.

This is evaluation-only: it performs no optimizer steps and does not modify
the checkpoint. It reuses the exact Dev evaluator from sonnet_grpo_rhyme.py
so SFT and GRPO checkpoints can be compared with identical metrics.
"""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import torch

from sonnet_generation import load_checkpoint
from sonnet_grpo_rhyme import evaluate, seed_everything


def parse_args():
    parser = argparse.ArgumentParser(
        description="Evaluation-only rhyme evaluation for an SFT/GRPO checkpoint."
    )
    parser.add_argument("--checkpoint", required=True,
                        help="SFT checkpoint or GRPO-Rhyme checkpoint")
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--dev_path", default="data/sonnets_held_out_dev.txt")
    parser.add_argument("--gold_path", default="data/TRUE_sonnets_held_out_dev.txt")
    parser.add_argument("--tokenizer_path", default=None)
    parser.add_argument("--use_gpu", action="store_true")
    parser.add_argument("--seed", type=int, default=11711)
    parser.add_argument("--eval_seed", type=int, default=27182)
    parser.add_argument("--eval_samples_per_prompt", type=int, default=16)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--top_p", type=float, default=1.0)
    parser.add_argument("--max_new_tokens", type=int, default=256)
    args = parser.parse_args()

    if args.eval_samples_per_prompt < 1:
        parser.error("--eval_samples_per_prompt must be >= 1")
    if args.temperature <= 0:
        parser.error("--temperature must be > 0")
    if not 0 < args.top_p <= 1:
        parser.error("--top_p must be in (0, 1]")
    if args.use_gpu and not torch.cuda.is_available():
        parser.error("--use_gpu requested but CUDA is unavailable")
    if not Path(args.checkpoint).is_file():
        parser.error("Checkpoint does not exist: {}".format(args.checkpoint))
    if not Path(args.dev_path).is_file():
        parser.error("Dev prompt file does not exist: {}".format(args.dev_path))
    if not Path(args.gold_path).is_file():
        parser.error("Gold file does not exist: {}".format(args.gold_path))
    return args


def main():
    args = parse_args()
    seed_everything(args.seed)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    if any(output_dir.iterdir()):
        raise RuntimeError(
            "Output directory is not empty: {}. Use a new directory.".format(output_dir)
        )

    device = torch.device("cuda" if args.use_gpu else "cpu")
    load_args = SimpleNamespace(
        checkpoint_path=args.checkpoint,
        tokenizer_path=args.tokenizer_path,
        use_gpu=False,
    )
    model = load_checkpoint(load_args).to(device).eval()

    # Reuse the same evaluation function used during GRPO-Rhyme training.
    eval_args = SimpleNamespace(
        dev_path=args.dev_path,
        gold_path=args.gold_path,
        eval_seed=args.eval_seed,
        eval_samples_per_prompt=args.eval_samples_per_prompt,
        temperature=args.temperature,
        top_p=args.top_p,
        max_new_tokens=args.max_new_tokens,
    )

    metrics, prediction_path = evaluate(
        eval_args, model, output_dir, update=0, device=device
    )

    summary = {
        "checkpoint": args.checkpoint,
        "device": str(device),
        "seed": args.seed,
        "eval_seed": args.eval_seed,
        "eval_samples_per_prompt": args.eval_samples_per_prompt,
        "temperature": args.temperature,
        "top_p": args.top_p,
        "max_new_tokens": args.max_new_tokens,
        "dev_path": args.dev_path,
        "gold_path": args.gold_path,
        "prediction_path": prediction_path,
        "metrics": metrics,
    }
    summary_path = output_dir / "summary.json"
    summary_path.write_text(
        json.dumps(summary, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )

    print("\n===== Rhyme Evaluation =====")
    for key in (
        "dev_rhyme_score",
        "dev_rhyme_exact_pair_rate",
        "dev_rhyme_perfect_scheme_rate",
        "dev_rhyme_pair_coverage",
        "dev_rhyme_near_pair_rate",
        "dev_rhyme_unique_endword_rate",
        "dev_prompt_rhyme_ci95_low",
        "dev_prompt_rhyme_ci95_high",
        "dev_chrf",
        "dev_14_line_rate",
    ):
        if key in metrics:
            print("{}: {:.4f}".format(key, metrics[key]))

    print("\nPer-pair rhyme scores:")
    for label in "BCDEFG":
        key = "dev_rhyme_pair_{}_score".format(label)
        exact_key = "dev_rhyme_pair_{}_exact_rate".format(label)
        if key in metrics:
            print("  {}: score={:.4f}, exact_rate={:.2%}".format(
                label, metrics[key], metrics.get(exact_key, 0.0)
            ))

    print("\nSaved predictions:", prediction_path)
    print("Saved metrics:", summary_path)


if __name__ == "__main__":
    main()
