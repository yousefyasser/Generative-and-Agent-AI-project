"""
runtrace_builder.py
-------------------
Assembles a schema-valid RunTrace JSON document from the pipeline's
typed outputs, following runtrace_ms1.schema.json exactly.

This module is pure data transformation — no model calls, no I/O,
no business logic. It knows only how to map internal types to the
JSON schema's shape.

Public API
----------
RunTraceBuilder(run_config: RunConfig, playbook_mapper: PlaybookMapper)
RunTraceBuilder.build_trace(contract: ContractNLIEntry,
                             result: ContractResult) -> dict
RunTraceBuilder.write_trace(trace: dict, output_path: str) -> None
"""

from __future__ import annotations
import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from pipeline.types import (
    ContractNLIEntry, ContractResult, HypothesisResult,
    NLILabel, RiskSeverity, ReviewAction,
)
from playbook.playbook_mapper import PlaybookMapper


# ──────────────────────────────────────────────────────────────────────────────
# Run configuration (top-level "run" block in the trace)
# ──────────────────────────────────────────────────────────────────────────────

@dataclass
class RunConfig:
    """
    Static metadata about the pipeline run.
    Mapped 1-to-1 to the RunTrace "run" object.

    Fields match runtrace_ms1.schema.json → run → parameters.
    """
    run_id:                     str    # UUID or timestamp-based ID (≥8 chars)
    framework:                  str = "single_model_pipeline"
    base_model:                 str = ""
    quantization:               str = "4bit"
    adapter_method:             str = "qlora"
    seed:                       int = 42
    learning_rate:              float | None = None
    batch_size:                 int   | None = None
    gradient_accumulation_steps:int   | None = None
    max_steps:                  int   | None = None
    max_seq_length:             int   | None = None
    temperature:                float = 0.0
    deterministic:              bool  = True


# ──────────────────────────────────────────────────────────────────────────────
# Builder
# ──────────────────────────────────────────────────────────────────────────────

class RunTraceBuilder:
    """
    Converts ContractResult + ContractNLIEntry → RunTrace dict.

    Parameters
    ----------
    run_config      : RunConfig
        Static run-level metadata (model, hyperparams, seed …).
    playbook_mapper : PlaybookMapper
        Used to embed playbook metadata (playbook_id, version, ruleset_hash)
        in the trace.
    schema_version  : str
        Must be "1.0-ms1" per the schema enum.
    """

    SCHEMA_VERSION = "1.0-ms1"

    def __init__(
        self,
        run_config:      RunConfig,
        playbook_mapper: PlaybookMapper,
    ):
        self.run_config      = run_config
        self.playbook_mapper = playbook_mapper
        self._started_at: str | None = None   # set when build_trace() is called

    # ──────────────────────────────────────────────────────────────────────────
    # Primary entry point
    # ──────────────────────────────────────────────────────────────────────────

    def build_trace(
        self,
        contract: ContractNLIEntry,
        result:   ContractResult,
    ) -> dict[str, Any]:
        """
        Assemble a complete RunTrace dict for one contract evaluation.

        Input
        -----
        contract : ContractNLIEntry
            The input contract (used to populate the "contract" block).
        result   : ContractResult
            All 17 HypothesisResults + contract-level latency.

        Output
        ------
        dict
            A fully populated RunTrace dict that is valid against
            runtrace_ms1.schema.json. Top-level keys:
              schema_version, run, contract, playbook,
              hypothesis_traces, metrics, run_validations

        Notes
        -----
        - "run.started_at" is set to the current UTC time when this method
          is first called; "run.ended_at" is set after all traces are built.
        - hypothesis_traces must have exactly 17 entries (minItems/maxItems=17).
        - metrics are computed inline via _compute_metrics().
        - run_validations are populated via _validate_trace().
        """
        raise NotImplementedError

    def write_trace(self, trace: dict[str, Any], output_path: str | Path) -> None:
        """
        Serialise a RunTrace dict to a JSON file.

        Input
        -----
        trace       : dict  — as returned by build_trace()
        output_path : str | Path — destination file path

        Output
        ------
        None. Writes output_path to disk.

        Notes
        -----
        - Uses json.dumps with indent=2 and ensure_ascii=False.
        - Creates parent directories if they do not exist.
        - Overwrites an existing file without warning.
        - Raises TypeError if trace contains non-serialisable values
          (enums must be converted to .value before this call).
        """
        raise NotImplementedError

    # ──────────────────────────────────────────────────────────────────────────
    # Block builders (each maps to one top-level key in the schema)
    # ──────────────────────────────────────────────────────────────────────────

    def _build_run_block(
        self,
        started_at: str,
        ended_at:   str,
    ) -> dict[str, Any]:
        """
        Build the "run" block from RunConfig.

        Input
        -----
        started_at : ISO-8601 datetime string (UTC)
        ended_at   : ISO-8601 datetime string (UTC)

        Output
        ------
        dict matching schema → run:
          { run_id, started_at, ended_at, framework, deterministic, parameters }
          where parameters contains all non-None fields from RunConfig.
        """
        raise NotImplementedError

    def _build_contract_block(self, contract: ContractNLIEntry) -> dict[str, Any]:
        """
        Build the "contract" block from a ContractNLIEntry.

        Input
        -----
        contract : ContractNLIEntry

        Output
        ------
        dict matching schema → contract:
          { contract_id, source_type, source_name, language, hash_sha256, chunks }
          Each chunk: { chunk_id, text, span: {char_start, char_end},
                        page (optional), section_path (optional) }
        """
        raise NotImplementedError

    def _build_playbook_block(self) -> dict[str, Any]:
        """
        Build the "playbook" block from the PlaybookMapper instance.

        Output
        ------
        dict matching schema → playbook:
          { playbook_id, version, ruleset_hash, rule_params (optional) }
        """
        raise NotImplementedError

    def _build_hypothesis_trace(
        self,
        h_result: HypothesisResult,
    ) -> dict[str, Any]:
        """
        Build one entry in "hypothesis_traces" from a HypothesisResult.

        Input
        -----
        h_result : HypothesisResult

        Output
        ------
        dict matching schema → HypothesisTrace:
          { hypothesis_id, hypothesis_text, gold_label, latency_ms,
            compliant_evidence_required, quote_integrity_pass,
            steps, decision, validations }

        Notes
        -----
        "steps" must contain at least one TraceStep. The pipeline produces
        these steps in order:
          1. load_inputs   — producer: pipeline
          2. nli_infer     — producer: model
          3. evidence_map  — producer: model
          4. playbook_map  — producer: playbook
          5. format_response — producer: pipeline

        Each step: { step_id, step_type, producer, started_at, ended_at,
                     inputs, outputs }

        "decision" must include:
          { label, confidence, evidence: {supporting, counter},
            justification: {claim, inference, limitations},
            risk: {severity, criticality, playbook_rule_ids, recommended_action} }

        "validations": list of ValidationResult dicts (from _validate_hypothesis()).
        """
        raise NotImplementedError

    def _build_decision_block(self, h_result: HypothesisResult) -> dict[str, Any]:
        """
        Build the "decision" sub-object inside a HypothesisTrace.

        Input
        -----
        h_result : HypothesisResult

        Output
        ------
        dict matching schema → Decision:
          label, confidence, evidence {supporting[], counter[]},
          justification {claim, inference, limitations},
          risk {severity, criticality, playbook_rule_ids, recommended_action,
                negotiation_notes?, suggested_redline?}

        Notes
        -----
        - justification.claim      : one-sentence statement of what was decided
        - justification.inference  : brief explanation of why
        - justification.limitations: known weaknesses (e.g. "single-chunk evidence")
        - Each EvidenceSpan → { chunk_id, quote, relevance_score, span? }
        """
        raise NotImplementedError

    def _build_steps(self, h_result: HypothesisResult) -> list[dict[str, Any]]:
        """
        Build the "steps" list for a HypothesisTrace.

        Input
        -----
        h_result : HypothesisResult

        Output
        ------
        list of TraceStep dicts, each:
          { step_id, step_type, producer: {component, component_id?},
            started_at, ended_at, inputs, outputs, tool_calls? }

        Step order and content:
          1. load_inputs   : inputs={contract_id, hypothesis_id},
                             outputs={chunk_count, hypothesis_text}
          2. nli_infer     : inputs={hypothesis_text, chunk_count},
                             outputs={predicted_label, confidence}
          3. evidence_map  : inputs={predicted_label},
                             outputs={supporting_count, counter_count}
          4. playbook_map  : inputs={hypothesis_id, predicted_label},
                             outputs={status, severity, action, rationale}
          5. format_response: inputs={decision},
                             outputs={trace_ready: true}

        Notes
        -----
        - step_id format: "{hypothesis_id}_step_{N:02d}"
        - started_at/ended_at: use the hypothesis result's latency to
          approximate step timing (divide latency evenly across steps).
        - All timestamps are ISO-8601 UTC strings.
        """
        raise NotImplementedError

    # ──────────────────────────────────────────────────────────────────────────
    # Metrics
    # ──────────────────────────────────────────────────────────────────────────

    def _compute_metrics(self, result: ContractResult) -> dict[str, Any]:
        """
        Compute the "metrics" block from a ContractResult.

        Input
        -----
        result : ContractResult

        Output
        ------
        dict matching schema → metrics:
          { hypothesis_count (=17), correct_count, compliant_count,
            quote_integrity_count,
            contract_accuracy, groundedness_rate, quote_integrity_rate,
            contract_latency_ms, label_counts, confusion_counts? }

        Notes
        -----
        - correct_count     = Σ (predicted_label == gold_label)
        - compliant_count   = Σ compliant_evidence_required implies evidence present
        - contract_accuracy = correct_count / 17
        - groundedness_rate = compliant_count / 17
        - label_counts["ENTAILED"]      = count of ENTAILED predictions
        - label_counts["CONTRADICTED"]  = count of CONTRADICTED predictions
        - label_counts["NOT_MENTIONED"] = count of NOT_MENTIONED predictions
        - confusion_counts keys: "{gold}->{predicted}" for mismatches
        """
        raise NotImplementedError

    # ──────────────────────────────────────────────────────────────────────────
    # Validation
    # ──────────────────────────────────────────────────────────────────────────

    def _validate_hypothesis(
        self,
        h_result: HypothesisResult,
    ) -> list[dict[str, Any]]:
        """
        Run per-hypothesis validation checks and return ValidationResult dicts.

        Input
        -----
        h_result : HypothesisResult

        Output
        ------
        list of ValidationResult dicts:
          { validator_id, status ("PASS"|"FAIL"|"WARN"), message,
            related_hypothesis_id?, related_chunk_ids? }

        Checks to run:
          1. "evidence_present_when_required"
             FAIL if predicted_label ∈ {ENTAILED, CONTRADICTED}
             and supporting_evidence is empty.
          2. "quote_integrity"
             FAIL if quote_integrity_pass == False.
          3. "label_schema"
             FAIL if predicted_label is not a valid NLILabel value.
          4. "confidence_range"
             WARN if confidence < 0.5 (low-confidence prediction).
        """
        raise NotImplementedError

    def _validate_trace(
        self,
        trace: dict[str, Any],
        contract_result: ContractResult,
    ) -> list[dict[str, Any]]:
        """
        Run run-level validation checks after the full trace is assembled.

        Input
        -----
        trace          : the assembled trace dict (not yet written to disk)
        contract_result: ContractResult

        Output
        ------
        list of ValidationResult dicts for the "run_validations" key.

        Checks to run:
          1. "hypothesis_count_check"
             FAIL if len(hypothesis_traces) != 17.
          2. "all_hypotheses_covered"
             FAIL if any of H01–H17 is missing from hypothesis_traces.
          3. "metrics_consistent"
             WARN if metrics.correct_count doesn't match
             the count of passing hypothesis traces.
          4. "schema_version_check"
             FAIL if schema_version != "1.0-ms1".
        """
        raise NotImplementedError