# This notebook implements the four evaluation metrics defined in the project specification and produces the required final evaluation CSV.

# ### Inputs expected (read from RunTrace directory)
# Each RunTrace file is a JSON document that is schema-valid against `runtrace_ms1_schema.json`.
# The metrics section reads **only** the following fields from each file:
#
# | Field path | Used for |
# |---|---|
# | `metrics.hypothesis_count` | sanity check (must equal 17) |
# | `metrics.correct_count` | label accuracy numerator |
# | `metrics.compliant_count` | groundedness numerator |
# | `metrics.quote_integrity_count` | quote-integrity numerator |
# | `metrics.contract_latency_ms` | per-contract latency |
#
# ### Metric equations (from spec)
# | # | Metric | Equation |
# |---|---|---|
# | 1 | Label Accuracy | correct_count_total / (N_contracts × 17) |
# | 2 | Groundedness | compliant_count_total / (N_contracts × 17) |
# | 3 | Quote-Integrity Pass Rate | quote_integrity_count_total / (N_contracts × 17) |
# | 4 | Average Latency (ms) | mean of per-contract latency values |


import json
import os
import glob
import csv
import datetime
from pathlib import Path
from typing import List, Dict, Any

# ── Configuration ────────────────────────────────────────────────────────────
# Point this at the directory that holds the RunTrace JSON files produced by
# the rest of the pipeline.  Each file must be named  <contract_id>.json  (or
# any *.json name) and be schema-valid against runtrace_ms1_schema.json.
RUNTRACE_DIR            = "./artifacts/runtraces"   # ← change if your directory is elsewhere
OUTPUT_CSV              = "evaluation_metrics.csv"
HYPOTHESES_PER_CONTRACT = 17                        # fixed by ContractNLI spec

CSV_COLUMNS = [
    "label_accuracy",
    "groundedness",
    "quote_integrity_pass_rate",
    "avg_latency_ms",
    "evaluation_timestamp",
]

# ── Step 1: Load ─────────────────────────────────────────────────────────────

def load_runtraces(directory: str) -> List[Dict[str, Any]]:
    """
    Reads every *.json file in `directory` and returns a list of parsed
    RunTrace dicts.  Raises an informative error if the directory is empty
    or if a file is missing the required `metrics` block.
    """
    pattern = os.path.join(directory, "*.json")
    paths   = sorted(glob.glob(pattern))

    if not paths:
        raise FileNotFoundError(
            f"No JSON files found in '{directory}'.\n"
            "Make sure the RunTrace files from the pipeline are placed there,"
            " or update RUNTRACE_DIR above."
        )

    traces = []
    for p in paths:
        with open(p, "r", encoding="utf-8") as fh:
            data = json.load(fh)

        if "metrics" not in data:
            raise KeyError(f"File '{p}' is missing the top-level 'metrics' block.")

        traces.append(data)
        print(f"  ✓ loaded  {Path(p).name}")

    print(f"\nTotal RunTrace files loaded: {len(traces)}")
    return traces


# ── Step 2: Extract ──────────────────────────────────────────────────────────

def extract_fields(trace: Dict[str, Any]) -> Dict[str, Any]:
    """
    Pulls the five metric fields the spec requires from a single RunTrace.
    Returns a flat dict with those values plus a contract identifier.
    """
    m   = trace["metrics"]
    cid = trace.get("contract", {}).get("contract_id", "unknown")

    h_count = m.get("hypothesis_count", None)
    if h_count != HYPOTHESES_PER_CONTRACT:
        raise ValueError(
            f"Contract '{cid}': hypothesis_count is {h_count}, expected {HYPOTHESES_PER_CONTRACT}."
        )

    return {
        "contract_id"           : cid,
        "correct_count"         : m["correct_count"],
        "compliant_count"       : m["compliant_count"],
        "quote_integrity_count" : m["quote_integrity_count"],
        "contract_latency_ms"   : m["contract_latency_ms"],
        "hypothesis_count"      : h_count,
    }


# ── Step 3: Aggregate ────────────────────────────────────────────────────────

def compute_aggregate_metrics(records: List[Dict[str, Any]]) -> Dict[str, Any]:
    """
    Aggregates per-contract records into the four milestone metrics.

    Equations
    ---------
    N_total = N_contracts × 17

    1. label_accuracy          = Σ correct_count   / N_total
    2. groundedness            = Σ compliant_count / N_total
    3. quote_integrity_rate    = Σ qi_count        / N_total
    4. avg_latency_ms          = mean(contract_latency_ms)
    """
    n_contracts = len(records)
    if n_contracts == 0:
        raise ValueError("No records to aggregate.")

    n_total = n_contracts * HYPOTHESES_PER_CONTRACT

    total_correct   = sum(r["correct_count"]        for r in records)
    total_compliant = sum(r["compliant_count"]       for r in records)
    total_qi        = sum(r["quote_integrity_count"] for r in records)
    avg_latency_ms  = sum(r["contract_latency_ms"]  for r in records) / n_contracts

    return {
        "label_accuracy"            : round(total_correct   / n_total, 6),
        "groundedness"              : round(total_compliant / n_total, 6),
        "quote_integrity_pass_rate" : round(total_qi        / n_total, 6),
        "avg_latency_ms"            : round(avg_latency_ms,            3),
        "evaluation_timestamp"      : datetime.datetime.utcnow().isoformat() + "Z",
        # ── diagnostic info (not required by spec but useful) ────────────────
        "_n_contracts"              : n_contracts,
        "_n_total_hypotheses"       : n_total,
        "_total_correct"            : total_correct,
        "_total_compliant"          : total_compliant,
        "_total_qi_pass"            : total_qi,
    }


# ── Step 4: Write CSV ────────────────────────────────────────────────────────

def write_metrics_csv(agg: Dict[str, Any], output_path: str = OUTPUT_CSV) -> None:
    """
    Writes the required evaluation columns to a CSV file at `output_path`.
    Columns written are defined by CSV_COLUMNS (spec Section 5).
    """
    row = {col: agg[col] for col in CSV_COLUMNS}

    with open(output_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        writer.writerow(row)

    print(f"CSV written to: {output_path}")
    print()
    print("Contents:")
    with open(output_path, "r") as f:
        print(f.read())


# ── Pipeline entry point ─────────────────────────────────────────────────────

def final_metrics(
    runtrace_dir: str = RUNTRACE_DIR,
    output_csv: str   = OUTPUT_CSV,
) -> Dict[str, Any]:
    print(f"RunTrace directory : {runtrace_dir}")
    print(f"Output CSV         : {output_csv}")

    # Step 1 — load
    runtraces = load_runtraces(runtrace_dir)

    # Step 2 — extract
    records = [extract_fields(t) for t in runtraces]

    print("\nPer-contract extraction preview:")
    print(f"{'Contract':<45} {'correct':>8} {'compliant':>10} {'qi_pass':>8} {'latency_ms':>12}")
    print("-" * 90)
    for r in records:
        print(
            f"{r['contract_id']:<45} "
            f"{r['correct_count']:>8} "
            f"{r['compliant_count']:>10} "
            f"{r['quote_integrity_count']:>8} "
            f"{r['contract_latency_ms']:>12.1f}"
        )

    # Step 3 — aggregate
    agg = compute_aggregate_metrics(records)

    print("\n" + "=" * 55)
    print("  AGGREGATE METRICS")
    print("=" * 55)
    print(f"  Contracts evaluated     : {agg['_n_contracts']}")
    print(f"  Total hypotheses        : {agg['_n_total_hypotheses']}")
    print(f"  Correct predictions     : {agg['_total_correct']}")
    print(f"  Compliant predictions   : {agg['_total_compliant']}")
    print(f"  QI-pass predictions     : {agg['_total_qi_pass']}")
    print("-" * 55)
    print(f"  label_accuracy          : {agg['label_accuracy']:.4f}")
    print(f"  groundedness            : {agg['groundedness']:.4f}")
    print(f"  quote_integrity_pass_rate: {agg['quote_integrity_pass_rate']:.4f}")
    print(f"  avg_latency_ms          : {agg['avg_latency_ms']:.1f} ms")
    print(f"  evaluation_timestamp    : {agg['evaluation_timestamp']}")
    # Step 4 — write CSV
    print()
    write_metrics_csv(agg, output_csv)

    return agg


# ── Run when executed directly ───────────────────────────────────────────────

if __name__ == "__main__":
    final_metrics()