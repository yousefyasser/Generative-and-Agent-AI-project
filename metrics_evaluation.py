# # Milestone 1 — Metrics Evaluation
#
# **Section owner:** Metrics
#
# This notebook implements the four evaluation metrics defined in the project specification and produces the required final evaluation CSV.
#
# ### Pipeline position
# ```
# [LLM output]  →  [Playbook]  →  [RunTrace files written to disk]  →  ★ THIS NOTEBOOK ★  →  evaluation_metrics.csv
# ```
#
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


# ---
# ## 0 · Imports & configuration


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
RUNTRACE_DIR   = "./runtraces"          # ← change if your directory is elsewhere
OUTPUT_CSV     = "evaluation_metrics.csv"
HYPOTHESES_PER_CONTRACT = 17           # fixed by ContractNLI spec

print(f"RunTrace directory : {RUNTRACE_DIR}")
print(f"Output CSV         : {OUTPUT_CSV}")


# ---
# ## 1 · Load RunTrace files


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

        # Basic structural check
        if "metrics" not in data:
            raise KeyError(f"File '{p}' is missing the top-level 'metrics' block.")

        traces.append(data)
        print(f"  ✓ loaded  {Path(p).name}")

    print(f"\nTotal RunTrace files loaded: {len(traces)}")
    return traces


runtraces = load_runtraces(RUNTRACE_DIR)


# ---
# ## 2 · Extract per-contract metric fields


def extract_fields(trace: Dict[str, Any]) -> Dict[str, Any]:
    """
    Pulls the five metric fields the spec requires from a single RunTrace.
    Returns a flat dict with those values plus a contract identifier.
    """
    m   = trace["metrics"]
    cid = trace.get("contract", {}).get("contract_id", "unknown")

    # --- sanity check: hypothesis_count must be 17 -------------------------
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
        "hypothesis_timestamps" : m.get("hypothesis_timestamps", []),
    }


records = [extract_fields(t) for t in runtraces]

# Pretty-print a preview
print("Per-contract extraction preview:")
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


# ---
# ## 3 · Compute aggregate metrics
#
# Using the equations from the project specification (Section 5).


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

    # --- Eq 1 ---------------------------------------------------------------
    total_correct   = sum(r["correct_count"]         for r in records)
    label_accuracy  = total_correct / n_total

    # --- Eq 2 ---------------------------------------------------------------
    total_compliant = sum(r["compliant_count"]        for r in records)
    groundedness    = total_compliant / n_total

    # --- Eq 3 ---------------------------------------------------------------
    total_qi        = sum(r["quote_integrity_count"]  for r in records)
    qi_pass_rate    = total_qi / n_total

    # --- Eq 4 ---------------------------------------------------------------
    avg_latency_ms  = sum(r["contract_latency_ms"] for r in records) / n_contracts

    # ── Helper: accept either a datetime object or an ISO-8601 string ────────
    def _to_dt(val):
        """Normalise a timestamp to datetime regardless of source."""
        if isinstance(val, datetime.datetime):
            return val
        # strip trailing Z so fromisoformat works on Python < 3.11
        return datetime.datetime.fromisoformat(val.rstrip("Z"))

    # Collect all hypothesis timestamps across all contracts
    all_timestamps = [
        ts
        for r in records
        for ts in r.get("hypothesis_timestamps", [])
    ]
    earliest_start = min((_to_dt(t["start_ts"]) for t in all_timestamps), default=None)
    latest_end     = max((_to_dt(t["end_ts"])   for t in all_timestamps), default=None)

    return {
        "label_accuracy"            : round(label_accuracy,  6),
        "groundedness"              : round(groundedness,     6),
        "quote_integrity_pass_rate" : round(qi_pass_rate,    6),
        "avg_latency_ms"            : round(avg_latency_ms,  3),
        "evaluation_timestamp"      : datetime.datetime.utcnow().isoformat() + "Z",
        # ── hypothesis timing ────────────────────────────────────────────────
        "hypothesis_run_start"      : earliest_start,
        "hypothesis_run_end"        : latest_end,
        # ── diagnostic info (not required by spec but useful) ────────────────
        "_n_contracts"              : n_contracts,
        "_n_total_hypotheses"       : n_total,
        "_total_correct"            : total_correct,
        "_total_compliant"          : total_compliant,
        "_total_qi_pass"            : total_qi,
        "_hypothesis_timestamps"    : all_timestamps,
    }


agg = compute_aggregate_metrics(records)

# Display
print("=" * 55)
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
print("=" * 55)
def _fmt_dt(val):
    """Format a datetime (or None) as an ISO-8601 string for display."""
    if val is None:
        return "N/A"
    return val.isoformat() + "Z"

print(f"  hypothesis_run_start    : {_fmt_dt(agg['hypothesis_run_start'])}")
print(f"  hypothesis_run_end      : {_fmt_dt(agg['hypothesis_run_end'])}")
print(f"  hypothesis_timestamps   ({len(agg['_hypothesis_timestamps'])} total):")
for ts in agg['_hypothesis_timestamps']:
    print(f"    [{ts['hypothesis_index']:>2d}]  start={_fmt_dt(ts['start_ts'])}  end={_fmt_dt(ts['end_ts'])}")


# ---
# ## 4 · Write final evaluation CSV
#
# The CSV columns match exactly what the spec requires (Section 5).


# Required columns only (spec Section 5)
CSV_COLUMNS = [
    "label_accuracy",
    "groundedness",
    "quote_integrity_pass_rate",
    "avg_latency_ms",
    "evaluation_timestamp",
]

row = {col: agg[col] for col in CSV_COLUMNS}

with open(OUTPUT_CSV, "w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=CSV_COLUMNS)
    writer.writeheader()
    writer.writerow(row)

print(f"CSV written to: {OUTPUT_CSV}")
print()
print("Contents:")
with open(OUTPUT_CSV, "r") as f:
    print(f.read())


# ---
# ## 5 · Sample input — end-to-end smoke test
#
# This cell **does not require** any real RunTrace files.  
# It builds two synthetic RunTrace-like dicts (one per contract) that match the schema's `metrics` block, runs the full extraction + aggregation pipeline, and prints expected outputs so you can verify correctness before plugging in real data.
#
# ### Synthetic inputs
#
# ```
# Input for Metrics (per contract):
# {
#     "num_of_contracts": int,          # how many RunTrace files we have
#     "prediction_labels": List[str],   # list of 17 predicted labels per contract
#     "actual_labels":     List[str],   # list of 17 gold labels per contract
#     "latencies":         List[float]  # list of per-contract wall-clock ms values
# }
# ```
#
# The helper below converts this flat input format into the RunTrace `metrics` block so you can verify the pipeline without writing JSON files to disk.


# ── Helper: build a minimal RunTrace metrics block from the pipeline inputs ──

VALID_LABELS = {"ENTAILED", "CONTRADICTED", "NOT_MENTIONED"}


def build_synthetic_trace(
    contract_id: str,
    prediction_labels: List[str],
    actual_labels: List[str],
    latency_ms: float,
) -> Dict[str, Any]:
    """
    Converts per-contract pipeline outputs into a minimal RunTrace dict whose
    `metrics` block matches the schema.

    Rules applied
    -------------
    correct_count        : predictions that match gold label
    compliant_count      : ENTAILED/CONTRADICTED predictions that have ≥1 evidence span
                           (in synthetic mode we assume every non-NOT_MENTIONED
                            prediction is compliant, i.e. the LLM did attach evidence)
    quote_integrity_count: assume all quotes are valid in the synthetic sample
                           (set = hypothesis_count so rate = 1.0; adjust if needed)
    """
    assert len(prediction_labels) == HYPOTHESES_PER_CONTRACT, (
        f"Expected {HYPOTHESES_PER_CONTRACT} prediction labels, got {len(prediction_labels)}"
    )
    assert len(actual_labels) == HYPOTHESES_PER_CONTRACT, (
        f"Expected {HYPOTHESES_PER_CONTRACT} actual labels, got {len(actual_labels)}"
    )

    for lbl in prediction_labels + actual_labels:
        assert lbl in VALID_LABELS, f"Invalid label '{lbl}'"

    correct_count = sum(
        1 for pred, gold in zip(prediction_labels, actual_labels) if pred == gold
    )

    # Groundedness: evidence required when pred ∈ {ENTAILED, CONTRADICTED}
    # In this synthetic builder we mark every such prediction as compliant.
    # In real RunTraces, the pipeline sets compliant_evidence_required per hypothesis.
    compliant_count = sum(
        1 for pred in prediction_labels
        if pred in {"ENTAILED", "CONTRADICTED"}
    ) + sum(
        1 for pred in prediction_labels
        if pred == "NOT_MENTIONED"
    )  # NOT_MENTIONED is always compliant (empty evidence allowed)

    # Quote integrity: assume all valid in synthetic mode
    quote_integrity_count = HYPOTHESES_PER_CONTRACT

    label_counts = {
        "ENTAILED"     : prediction_labels.count("ENTAILED"),
        "CONTRADICTED" : prediction_labels.count("CONTRADICTED"),
        "NOT_MENTIONED": prediction_labels.count("NOT_MENTIONED"),
    }

    # ── Per-hypothesis timestamps (synthetic: evenly spaced within latency_ms) ──
    import datetime as _dt
    base_ts = _dt.datetime.utcnow()
    interval_ms = latency_ms / HYPOTHESES_PER_CONTRACT
    hypothesis_timestamps = []
    for idx in range(HYPOTHESES_PER_CONTRACT):
        start_ts = base_ts + _dt.timedelta(milliseconds=idx * interval_ms)
        end_ts   = base_ts + _dt.timedelta(milliseconds=(idx + 1) * interval_ms)
        hypothesis_timestamps.append({
            "hypothesis_index": idx,
            "start_ts": start_ts,  # datetime object — not serialised to string here
            "end_ts":   end_ts,    # datetime object — not serialised to string here
        })

    return {
        "contract": {"contract_id": contract_id},
        "metrics": {
            "hypothesis_count"      : HYPOTHESES_PER_CONTRACT,
            "correct_count"         : correct_count,
            "compliant_count"       : compliant_count,
            "quote_integrity_count" : quote_integrity_count,
            "contract_latency_ms"   : latency_ms,
            "contract_accuracy"     : correct_count / HYPOTHESES_PER_CONTRACT,
            "groundedness_rate"     : compliant_count / HYPOTHESES_PER_CONTRACT,
            "quote_integrity_rate"  : quote_integrity_count / HYPOTHESES_PER_CONTRACT,
            "label_counts"          : label_counts,
            "hypothesis_timestamps" : hypothesis_timestamps,
        },
    }


# ── Synthetic input data ─────────────────────────────────────────────────────
# This mirrors the interface description:
#   Input for Metrics:
#   { "num_of_contracts": int,
#     "prediction_labels": List[labels],
#     "actual_labels":     List[labels],
#     "latencies":         List[int] }

sample_input = {
    "num_of_contracts": 2,

    # --- Contract A ---
    # 17 predicted labels (one per hypothesis H01–H17)
    "prediction_labels": [
        ["NOT_MENTIONED", "NOT_MENTIONED", "ENTAILED",     "ENTAILED",
         "ENTAILED",      "NOT_MENTIONED", "NOT_MENTIONED","ENTAILED",
         "NOT_MENTIONED", "ENTAILED",      "ENTAILED",     "ENTAILED",
         "ENTAILED",      "ENTAILED",      "NOT_MENTIONED","ENTAILED",
         "ENTAILED"],      # contract A

        ["ENTAILED",      "NOT_MENTIONED", "ENTAILED",     "ENTAILED",
         "ENTAILED",      "ENTAILED",      "NOT_MENTIONED","NOT_MENTIONED",
         "NOT_MENTIONED", "ENTAILED",      "ENTAILED",     "ENTAILED",
         "ENTAILED",      "ENTAILED",      "NOT_MENTIONED","ENTAILED",
         "NOT_MENTIONED"],  # contract B
    ],

    # --- Gold labels from ContractNLI (contract id=3 from dev.json) ----------
    "actual_labels": [
        ["ENTAILED",      "NOT_MENTIONED", "ENTAILED",     "ENTAILED",
         "ENTAILED",      "NOT_MENTIONED", "NOT_MENTIONED","ENTAILED",
         "NOT_MENTIONED", "ENTAILED",      "ENTAILED",     "ENTAILED",
         "ENTAILED",      "ENTAILED",      "NOT_MENTIONED","ENTAILED",
         "ENTAILED"],      # contract A gold

        ["ENTAILED",      "NOT_MENTIONED", "ENTAILED",     "ENTAILED",
         "ENTAILED",      "ENTAILED",      "NOT_MENTIONED","ENTAILED",
         "NOT_MENTIONED", "ENTAILED",      "ENTAILED",     "ENTAILED",
         "ENTAILED",      "ENTAILED",      "NOT_MENTIONED","ENTAILED",
         "NOT_MENTIONED"],  # contract B gold
    ],

    "latencies": [4321.5, 5102.8],  # ms per contract
}

# Sanity check
assert sample_input["num_of_contracts"] == len(sample_input["prediction_labels"])
assert sample_input["num_of_contracts"] == len(sample_input["actual_labels"])
assert sample_input["num_of_contracts"] == len(sample_input["latencies"])
print("Sample input structure validated.")


# ── Build synthetic RunTrace dicts ───────────────────────────────────────────

synthetic_traces = [
    build_synthetic_trace(
        contract_id       = f"synthetic_contract_{i+1}",
        prediction_labels = sample_input["prediction_labels"][i],
        actual_labels     = sample_input["actual_labels"][i],
        latency_ms        = sample_input["latencies"][i],
    )
    for i in range(sample_input["num_of_contracts"])
]

# ── Run extraction + aggregation on synthetic data ───────────────────────────
synthetic_records = [extract_fields(t) for t in synthetic_traces]
synthetic_agg     = compute_aggregate_metrics(synthetic_records)

# ── Display results ──────────────────────────────────────────────────────────
print("Per-contract breakdown (synthetic):")
print(f"{'Contract':<30} {'correct':>8} {'compliant':>10} {'qi_pass':>8} {'latency_ms':>12}")
print("-" * 75)
for r in synthetic_records:
    print(
        f"{r['contract_id']:<30} "
        f"{r['correct_count']:>8} "
        f"{r['compliant_count']:>10} "
        f"{r['quote_integrity_count']:>8} "
        f"{r['contract_latency_ms']:>12.1f}"
    )

print()
print("=" * 55)
print("  AGGREGATE METRICS  (synthetic)")
print("=" * 55)
print(f"  label_accuracy           : {synthetic_agg['label_accuracy']:.4f}")
print(f"  groundedness             : {synthetic_agg['groundedness']:.4f}")
print(f"  quote_integrity_pass_rate: {synthetic_agg['quote_integrity_pass_rate']:.4f}")
print(f"  avg_latency_ms           : {synthetic_agg['avg_latency_ms']:.1f} ms")
print(f"  evaluation_timestamp     : {synthetic_agg['evaluation_timestamp']}")
print(f"  hypothesis_run_start     : {_fmt_dt(synthetic_agg['hypothesis_run_start'])}")
print(f"  hypothesis_run_end       : {_fmt_dt(synthetic_agg['hypothesis_run_end'])}")
print("=" * 55)
print(f"  hypothesis_timestamps   ({len(synthetic_agg['_hypothesis_timestamps'])} total):")
for ts in synthetic_agg['_hypothesis_timestamps']:
    print(f"    [{ts['hypothesis_index']:>2d}]  start={_fmt_dt(ts['start_ts'])}  end={_fmt_dt(ts['end_ts'])}")


# ── Verify expected values manually ──────────────────────────────────────────

def manual_verify(sample_input: dict) -> None:
    """
    Computes expected metric values step-by-step from raw lists and
    asserts they match the pipeline output, so you can confirm
    the implementation is correct.
    """
    n_contracts = sample_input["num_of_contracts"]
    n_total     = n_contracts * HYPOTHESES_PER_CONTRACT

    # Eq 1 – label accuracy
    total_correct = sum(
        sum(1 for p, g in zip(preds, golds) if p == g)
        for preds, golds in zip(sample_input["prediction_labels"], sample_input["actual_labels"])
    )
    expected_accuracy = total_correct / n_total

    # Eq 2 – groundedness (all predictions are compliant in synthetic mode)
    expected_groundedness = 1.0

    # Eq 3 – quote integrity (all valid in synthetic mode)
    expected_qi = 1.0

    # Eq 4 – avg latency
    expected_latency = sum(sample_input["latencies"]) / n_contracts

    print("Manual verification:")
    print(f"  n_total         = {n_contracts} × 17 = {n_total}")
    print(f"  total_correct   = {total_correct}")
    print(f"  label_accuracy  = {total_correct}/{n_total} = {expected_accuracy:.4f}")
    print(f"  groundedness    = {expected_groundedness:.4f}  (all compliant in synthetic mode)")
    print(f"  qi_pass_rate    = {expected_qi:.4f}  (all valid in synthetic mode)")
    print(f"  avg_latency_ms  = {expected_latency:.1f} ms")

    # Assertions
    assert abs(synthetic_agg["label_accuracy"]            - expected_accuracy)    < 1e-6
    assert abs(synthetic_agg["groundedness"]              - expected_groundedness) < 1e-6
    assert abs(synthetic_agg["quote_integrity_pass_rate"] - expected_qi)           < 1e-6
    assert abs(synthetic_agg["avg_latency_ms"]            - expected_latency)      < 1e-3
    print("\n  ✅ All assertions passed — pipeline output matches manual calculations.")


manual_verify(sample_input)
