"""
evaluator.py
------------
Computes the four Milestone 1 evaluation metrics from ContractResult
objects and writes the final aggregated CSV.

No model calls, no I/O beyond reading RunTrace files and writing the CSV.

Metric equations (from project spec):
  label_accuracy          = Σ correct_i        / N_total
  groundedness            = Σ compliant_i       / N_total
  quote_integrity_rate    = Σ qi_pass_i         / N_total
  avg_latency_ms          = Σ contract_latency  / N_contracts

where N_total = N_contracts × 17.

Public API
----------
Evaluator.score_hypothesis(h_result: HypothesisResult) -> HypothesisMetrics
Evaluator.score_contract(result: ContractResult) -> list[HypothesisMetrics]
Evaluator.aggregate(all_metrics: list[HypothesisMetrics],
                    contract_latencies: list[float]) -> RunMetrics
Evaluator.write_csv(metrics: RunMetrics, output_path: str) -> None
Evaluator.from_runtrace_files(trace_paths: list[str]) -> RunMetrics
"""

from __future__ import annotations
import csv
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from pipeline.types import (
    HypothesisResult, ContractResult,
    HypothesisMetrics, RunMetrics, NLILabel,
)


class Evaluator:
    """
    Stateless metric computation and CSV output.

    All public methods are functionally pure (no side effects) except
    write_csv() and from_runtrace_files().
    """

    # ──────────────────────────────────────────────────────────────────────────
    # Per-hypothesis scoring
    # ──────────────────────────────────────────────────────────────────────────

    def score_hypothesis(
        self,
        h_result: HypothesisResult,
    ) -> HypothesisMetrics:
        """
        Derive per-hypothesis correctness flags from a HypothesisResult.

        Input
        -----
        h_result : HypothesisResult

        Output
        ------
        HypothesisMetrics
            - hypothesis_id        : copied from h_result
            - correct              : prediction.predicted_label == gold_label
            - compliant            : True if (predicted_label NOT_MENTIONED)
                                     OR (predicted_label in {ENTAILED, CONTRADICTED}
                                         AND supporting_evidence is non-empty)
            - quote_integrity_pass : copied from h_result.quote_integrity_pass
            - latency_ms           : copied from h_result.latency_ms

        Notes
        -----
        "compliant" maps to Equation 2 in the spec:
          if ŷ ∈ {ENTAILED, CONTRADICTED} → at least one evidence span required
          if ŷ = NOT_MENTIONED           → empty evidence is allowed (always compliant)
        """
        raise NotImplementedError

    # ──────────────────────────────────────────────────────────────────────────
    # Per-contract scoring
    # ──────────────────────────────────────────────────────────────────────────

    def score_contract(
        self,
        result: ContractResult,
    ) -> list[HypothesisMetrics]:
        """
        Score all 17 hypotheses for a single contract.

        Input
        -----
        result : ContractResult
            Must contain exactly 17 HypothesisResults.

        Output
        ------
        list[HypothesisMetrics]
            Length 17, in the same order as result.hypothesis_results.
            Each element is the output of score_hypothesis() for the
            corresponding HypothesisResult.

        Notes
        -----
        Raises ValueError if len(result.hypothesis_results) != 17.
        """
        raise NotImplementedError

    # ──────────────────────────────────────────────────────────────────────────
    # Aggregate across all contracts
    # ──────────────────────────────────────────────────────────────────────────

    def aggregate(
        self,
        all_metrics:        list[HypothesisMetrics],
        contract_latencies: list[float],
    ) -> RunMetrics:
        """
        Compute run-level metrics from all per-hypothesis metrics.

        Input
        -----
        all_metrics : list[HypothesisMetrics]
            Flat list of all hypothesis metrics across all evaluated contracts.
            Length = N_contracts × 17.
        contract_latencies : list[float]
            Wall-clock latency (ms) for each contract.
            Length = N_contracts.

        Output
        ------
        RunMetrics
            Populated with the four spec-defined metrics:
              label_accuracy          = correct_count   / len(all_metrics)
              groundedness_rate       = compliant_count / len(all_metrics)
              quote_integrity_rate    = qi_count        / len(all_metrics)
              avg_latency_ms          = sum(contract_latencies) / len(contract_latencies)
            Plus:
              hypothesis_count        = 17  (constant per schema)
              correct_count           = Σ correct
              compliant_count         = Σ compliant
              quote_integrity_count   = Σ quote_integrity_pass
              label_counts            = { "ENTAILED": N, "CONTRADICTED": N, "NOT_MENTIONED": N }
              confusion_counts        = { "ENTAILED->NOT_MENTIONED": N, … } (mismatches only)
              evaluation_timestamp    = current UTC ISO-8601 string

        Notes
        -----
        - Raises ValueError if all_metrics is empty.
        - Raises ValueError if len(all_metrics) % 17 != 0.
        - confusion_counts only includes keys where count > 0.
        """
        raise NotImplementedError

    # ──────────────────────────────────────────────────────────────────────────
    # CSV output
    # ──────────────────────────────────────────────────────────────────────────

    def write_csv(
        self,
        metrics:     RunMetrics,
        output_path: str | Path,
    ) -> None:
        """
        Write the final evaluation CSV with the five required columns.

        Input
        -----
        metrics     : RunMetrics
        output_path : str | Path — destination .csv file

        Output
        ------
        None. Writes a single-row CSV to output_path.

        CSV columns (in order, matching project spec):
          label_accuracy, groundedness, quote_integrity_pass_rate,
          avg_latency_ms, evaluation_timestamp

        Notes
        -----
        - Uses csv.DictWriter with a header row.
        - Floats are written with 6 decimal places.
        - Creates parent directories if they do not exist.
        - Overwrites an existing file without warning.
        - "groundedness" maps to metrics.groundedness_rate.
        - "quote_integrity_pass_rate" maps to metrics.quote_integrity_rate.
        """
        raise NotImplementedError

    # ──────────────────────────────────────────────────────────────────────────
    # Load from RunTrace files (alternative entry point)
    # ──────────────────────────────────────────────────────────────────────────

    def from_runtrace_files(
        self,
        trace_paths: list[str | Path],
    ) -> RunMetrics:
        """
        Re-derive RunMetrics by parsing a set of RunTrace JSON files.

        This is the grading-time entry point: given the submitted RunTrace
        files, recompute all metrics from scratch without re-running the model.

        Input
        -----
        trace_paths : list[str | Path]
            Paths to RunTrace JSON files (one per evaluated contract).

        Output
        ------
        RunMetrics
            Computed from the hypothesis_traces in the provided files.
            Identical to what aggregate() would return if called with the
            same data.

        Notes
        -----
        - For each file, iterate hypothesis_traces and extract:
            gold_label         : trace["gold_label"]
            predicted_label    : trace["decision"]["label"]
            supporting_evidence: trace["decision"]["evidence"]["supporting"]
            quote_integrity    : trace["quote_integrity_pass"]
            latency_ms         : trace["latency_ms"]
          Plus contract_latency from metrics["contract_latency_ms"].
        - Raises FileNotFoundError for any missing path.
        - Raises ValueError if a file fails schema validation
          (missing required keys).
        - The evaluation_timestamp in the returned RunMetrics is set to
          the current UTC time, NOT the timestamps in the files.
        """
        raise NotImplementedError

    # ──────────────────────────────────────────────────────────────────────────
    # Private helpers
    # ──────────────────────────────────────────────────────────────────────────

    def _check_quote_integrity(
        self,
        h_result: HypothesisResult,
        full_text: str,
    ) -> bool:
        """
        Verify that every evidence quote exactly matches the referenced
        span in the original contract text.

        Input
        -----
        h_result  : HypothesisResult
        full_text : the full contract text (for substring look-up)

        Output
        ------
        bool : True iff every EvidenceSpan.quote is found verbatim in
               full_text[span.char_start : span.char_end] (or anywhere in
               full_text if char offsets are absent).

        Notes
        -----
        - Returns True if there are no evidence spans (no quotes to check).
        - Returns True for NOT_MENTIONED predictions (no evidence required).
        - A quote passes if quote.strip() == full_text[char_start:char_end].strip()
          OR if quote.strip() in full_text (fallback when offsets are unreliable).
        """
        raise NotImplementedError

    def _build_confusion_counts(
        self,
        all_metrics: list[HypothesisMetrics],
        all_results: list[HypothesisResult],
    ) -> dict[str, int]:
        """
        Build a confusion matrix as a flat dict of mismatch counts.

        Input
        -----
        all_metrics : list[HypothesisMetrics]
        all_results : list[HypothesisResult]
            Must be the same length and order as all_metrics.

        Output
        ------
        dict[str, int]
            Keys: "{gold_label}->{predicted_label}" for all mismatched pairs.
            Values: count of occurrences.
            Example: {"ENTAILED->NOT_MENTIONED": 3, "CONTRADICTED->ENTAILED": 1}
            Keys where count == 0 are omitted.
        """
        raise NotImplementedError