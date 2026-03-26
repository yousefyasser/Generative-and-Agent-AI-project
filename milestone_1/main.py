"""
main.py
-------
Command-line entry point for MS1 evaluation.

Usage
-----
  # Run full evaluation on the MS1 split:
  python main.py evaluate \
      --split data/test.json \
      --checkpoint checkpoints/contractnli_qlora \
      --playbook playbook.yaml \
      --output output/

  # Re-compute metrics from existing RunTrace files (no model needed):
  python main.py metrics \
      --traces output/*.json \
      --output output/eval_metrics.csv

  # Fine-tune (offline, run once before evaluate):
  python main.py train \
      --split data/train.json \
      --output checkpoints/contractnli_qlora
"""

from __future__ import annotations
import argparse
import sys
from pathlib import Path


def cmd_evaluate(args: argparse.Namespace) -> None:
    """
    Load split → run pipeline → write RunTrace files + CSV.

    Input
    -----
    args.split      : str  — path to dataset split JSON
    args.checkpoint : str  — path to model checkpoint directory
    args.playbook   : str  — path to playbook.yaml
    args.output     : str  — output directory
    args.run_id     : str  — optional run ID (auto-generated if omitted)
    args.seed       : int  — random seed (default 42)

    Output
    ------
    Writes to args.output/:
      - {contract_id}.json   for each evaluated contract
      - eval_metrics.csv     aggregated metrics

    Notes
    -----
    Lazy-imports pipeline components to avoid loading torch at import time
    when the user is running `python main.py metrics` (no model needed).
    """
    raise NotImplementedError


def cmd_metrics(args: argparse.Namespace) -> None:
    """
    Re-derive metrics from existing RunTrace files.

    Input
    -----
    args.traces : list[str]  — glob-expanded paths to RunTrace JSON files
    args.output : str        — path to output CSV file

    Output
    ------
    Writes args.output (the evaluation CSV).
    Prints a summary table to stdout.
    """
    raise NotImplementedError


def cmd_train(args: argparse.Namespace) -> None:
    """
    Run QLoRA fine-tuning.

    Input
    -----
    args.split  : str  — path to training split JSON
    args.output : str  — checkpoint output directory
    args.seed   : int  — random seed (default 42)

    Output
    ------
    Saves trained adapter + tokenizer to args.output/.
    Prints final validation metrics to stdout.
    """
    raise NotImplementedError


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="contractnli_ms1",
        description="ContractNLI Milestone 1 — baseline NDA classifier",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # ── evaluate ──────────────────────────────────────────────────────────────
    ev = sub.add_parser("evaluate", help="Run full evaluation pipeline")
    ev.add_argument("--split",      required=True, help="Dataset split JSON path")
    ev.add_argument("--checkpoint", required=True, help="Model checkpoint directory")
    ev.add_argument("--playbook",   required=True, help="Path to playbook.yaml")
    ev.add_argument("--output",     required=True, help="Output directory")
    ev.add_argument("--run-id",     default=None,  help="Run ID (auto if omitted)")
    ev.add_argument("--seed",       type=int, default=42)

    # ── metrics ───────────────────────────────────────────────────────────────
    me = sub.add_parser("metrics", help="Recompute metrics from RunTrace files")
    me.add_argument("--traces", nargs="+", required=True,
                    help="Paths to RunTrace JSON files")
    me.add_argument("--output", required=True, help="Output CSV path")

    # ── train ─────────────────────────────────────────────────────────────────
    tr = sub.add_parser("train", help="Run QLoRA fine-tuning")
    tr.add_argument("--split",  required=True, help="Training split JSON path")
    tr.add_argument("--output", required=True, help="Checkpoint output directory")
    tr.add_argument("--seed",   type=int, default=42)

    return parser


if __name__ == "__main__":
    parser = build_parser()
    args   = parser.parse_args()

    dispatch = {
        "evaluate": cmd_evaluate,
        "metrics":  cmd_metrics,
        "train":    cmd_train,
    }
    dispatch[args.command](args)