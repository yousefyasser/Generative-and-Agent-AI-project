"""
runtrace_metrics.py
-------------------
Aggregate Milestone 3 runtrace metrics and write the final evaluation CSV.

Milestone 1 metrics are frozen (not recomputed). Only MS3 traces are loaded and aggregated.
"""

from __future__ import annotations

import argparse
import csv
import datetime
import json
import sys
from pathlib import Path
from typing import Any

# Allow: python milestone_3/runtrace/runtrace_metrics.py  (without -m)
_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from milestone_3.runtrace.runtrace_config import (
    HYPOTHESES_PER_CONTRACT,
    MS1_EVALUATION_BASELINE,
)

METRIC_COLUMNS = [
    "label_accuracy",
    "groundedness",
    "quote_integrity_pass_rate",
    "avg_latency_ms",
]

CSV_FIELDNAMES = [
    "milestone",
    *METRIC_COLUMNS,
    "evaluation_timestamp",
]


def load_ms3_runtraces(source: str | Path) -> list[dict[str, Any]]:
    path = Path(source)
    if path.is_file():
        with open(path, "r", encoding="utf-8") as fh:
            data = json.load(fh)
        return data if isinstance(data, list) else [data]

    traces: list[dict[str, Any]] = []
    for file_path in sorted(path.glob("contract_*_runtrace.json")):
        with open(file_path, "r", encoding="utf-8") as fh:
            traces.append(json.load(fh))
    if not traces:
        raise FileNotFoundError(f"No MS3 contract runtraces found in {path}")
    return traces


def extract_fields(trace: dict[str, Any]) -> dict[str, Any]:
    metrics = trace["metrics"]
    contract_id = trace.get("contract", {}).get("contract_id", "unknown")
    h_count = metrics.get("hypothesis_count")
    if h_count != HYPOTHESES_PER_CONTRACT:
        raise ValueError(
            f"Contract '{contract_id}': hypothesis_count is {h_count}, expected {HYPOTHESES_PER_CONTRACT}."
        )
    return {
        "contract_id": contract_id,
        "correct_count": metrics["correct_count"],
        "compliant_count": metrics["compliant_count"],
        "quote_integrity_count": metrics["quote_integrity_count"],
        "contract_latency_ms": metrics["contract_latency_ms"],
    }


def compute_ms3_aggregate_metrics(records: list[dict[str, Any]]) -> dict[str, Any]:
    n_contracts = len(records)
    n_total = n_contracts * HYPOTHESES_PER_CONTRACT

    total_correct = sum(r["correct_count"] for r in records)
    total_compliant = sum(r["compliant_count"] for r in records)
    total_qi = sum(r["quote_integrity_count"] for r in records)
    avg_latency_ms = sum(r["contract_latency_ms"] for r in records) / n_contracts

    return {
        "label_accuracy": round(total_correct / n_total, 6),
        "groundedness": round(total_compliant / n_total, 6),
        "quote_integrity_pass_rate": round(total_qi / n_total, 6),
        "avg_latency_ms": round(avg_latency_ms, 3),
        "_n_contracts": n_contracts,
    }


def write_evaluation_csv(
    ms3_agg: dict[str, Any],
    output_csv: str | Path,
) -> Path:
    ms3_timestamp = datetime.datetime.now(datetime.timezone.utc).isoformat().replace("+00:00", "Z")
    rows = [
        MS1_EVALUATION_BASELINE.to_row(),
        {
            "milestone": "MS3",
            "label_accuracy": ms3_agg["label_accuracy"],
            "groundedness": ms3_agg["groundedness"],
            "quote_integrity_pass_rate": ms3_agg["quote_integrity_pass_rate"],
            "avg_latency_ms": ms3_agg["avg_latency_ms"],
            "evaluation_timestamp": ms3_timestamp,
        },
    ]

    output_path = Path(output_csv)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=CSV_FIELDNAMES)
        writer.writeheader()
        writer.writerows(rows)
    return output_path


def final_metrics(
    ms3_source: str | Path = "artifacts/runtraces_ms3",
    output_csv: str | Path = "evaluation_metrics.csv",
) -> dict[str, Any]:
    records = [extract_fields(t) for t in load_ms3_runtraces(ms3_source)]
    ms3_agg = compute_ms3_aggregate_metrics(records)
    output_path = write_evaluation_csv(ms3_agg, output_csv)

    print(f"MS3 contracts evaluated : {ms3_agg['_n_contracts']}")
    print(f"MS3 label_accuracy       : {ms3_agg['label_accuracy']:.4f}")
    print(f"MS3 groundedness         : {ms3_agg['groundedness']:.4f}")
    print(f"MS3 quote_integrity      : {ms3_agg['quote_integrity_pass_rate']:.4f}")
    print(f"MS3 avg_latency_ms       : {ms3_agg['avg_latency_ms']:.1f}")
    print(f"MS1 metrics (frozen)     : accuracy={MS1_EVALUATION_BASELINE.label_accuracy}")
    print(f"CSV written to           : {output_path}")

    return {"ms1": MS1_EVALUATION_BASELINE.to_row(), "ms3": ms3_agg, "output_csv": str(output_path)}


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Write evaluation_metrics.csv: frozen MS1 row + aggregated MS3 row.",
    )
    parser.add_argument("--ms3-source", default="artifacts/runtraces_ms3")
    parser.add_argument("--output-csv", default="evaluation_metrics.csv")
    return parser


def main() -> None:
    args = _build_parser().parse_args()
    root = Path(__file__).resolve().parents[2]
    final_metrics(
        ms3_source=root / args.ms3_source,
        output_csv=root / args.output_csv,
    )


if __name__ == "__main__":
    main()
