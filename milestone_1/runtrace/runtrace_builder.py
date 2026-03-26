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
    NLILabel,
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
        if len(result.hypothesis_results) != 17:
            raise ValueError("ContractResult must contain exactly 17 hypothesis results.")

        if self._started_at is None:
            self._started_at = datetime.now(timezone.utc).isoformat()
        ended_at = datetime.now(timezone.utc).isoformat()

        trace: dict[str, Any] = {
            "schema_version": self.SCHEMA_VERSION,
            "run": self._build_run_block(started_at=self._started_at, ended_at=ended_at),
            "contract": self._build_contract_block(contract),
            "playbook": self._build_playbook_block(),
            "hypothesis_traces": [
                self._build_hypothesis_trace(h_result)
                for h_result in result.hypothesis_results
            ],
            "metrics": self._compute_metrics(result),
        }
        trace["run_validations"] = self._validate_trace(trace, result)
        return trace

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
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(
            json.dumps(trace, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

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
        parameters: dict[str, Any] = {
            "base_model": self.run_config.base_model,
            "quantization": self.run_config.quantization,
            "adapter_method": self.run_config.adapter_method,
            "seed": self.run_config.seed,
            "temperature": self.run_config.temperature,
        }
        optional_fields = (
            "learning_rate",
            "batch_size",
            "gradient_accumulation_steps",
            "max_steps",
            "max_seq_length",
        )
        for field in optional_fields:
            value = getattr(self.run_config, field)
            if value is not None:
                parameters[field] = value

        return {
            "run_id": self.run_config.run_id,
            "started_at": started_at,
            "ended_at": ended_at,
            "framework": self.run_config.framework,
            "deterministic": self.run_config.deterministic,
            "parameters": parameters,
        }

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
        chunks = []
        for chunk in contract.chunks:
            chunk_obj: dict[str, Any] = {
                "chunk_id": chunk.chunk_id,
                "text": chunk.text,
                "span": {
                    "char_start": chunk.char_start,
                    "char_end": chunk.char_end,
                },
            }
            if chunk.page is not None:
                chunk_obj["page"] = chunk.page
            if chunk.section_path is not None:
                chunk_obj["section_path"] = chunk.section_path
            chunks.append(chunk_obj)

        return {
            "contract_id": contract.contract_id,
            "source_type": contract.source_type,
            "source_name": contract.source_name,
            "language": contract.language,
            "hash_sha256": contract.hash_sha256,
            "chunks": chunks,
        }

    def _build_playbook_block(self) -> dict[str, Any]:
        """
        Build the "playbook" block from the PlaybookMapper instance.

        Output
        ------
        dict matching schema → playbook:
          { playbook_id, version, ruleset_hash, rule_params (optional) }
        """
        return {
            "playbook_id": self.playbook_mapper.playbook_id,
            "version": self.playbook_mapper.version,
            "ruleset_hash": self.playbook_mapper.ruleset_hash,
        }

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
        return {
            "hypothesis_id": h_result.hypothesis_id,
            "dataset_hypothesis_key": h_result.hypothesis_id,
            "hypothesis_text": h_result.prediction.hypothesis_text,
            "gold_label": h_result.gold_label.value,
            "latency_ms": h_result.latency_ms,
            "compliant_evidence_required": (
                h_result.prediction.predicted_label
                in {NLILabel.ENTAILED, NLILabel.CONTRADICTED}
            ),
            "quote_integrity_pass": h_result.quote_integrity_pass,
            "steps": self._build_steps(h_result),
            "decision": self._build_decision_block(h_result),
            "validations": self._validate_hypothesis(h_result),
        }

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
        def _evidence_item(span: Any) -> dict[str, Any]:
            item: dict[str, Any] = {
                "chunk_id": span.chunk_id,
                "quote": span.quote,
                "relevance_score": span.relevance_score,
            }
            span_obj: dict[str, Any] = {}
            if span.char_start is not None:
                span_obj["char_start"] = span.char_start
            if span.char_end is not None:
                span_obj["char_end"] = span.char_end
            if span_obj:
                item["span"] = span_obj
            return item

        label = h_result.prediction.predicted_label.value
        confidence = h_result.prediction.confidence

        risk: dict[str, Any] = {
            "severity": h_result.decision.severity.value,
            "criticality": h_result.decision.criticality.value,
            "playbook_rule_ids": h_result.decision.playbook_rule_ids,
            "recommended_action": h_result.decision.recommended_action.value,
        }
        if h_result.decision.negotiation_notes is not None:
            risk["negotiation_notes"] = h_result.decision.negotiation_notes
        if h_result.decision.suggested_redline is not None:
            risk["suggested_redline"] = h_result.decision.suggested_redline

        return {
            "label": label,
            "confidence": confidence,
            "evidence": {
                "supporting": [_evidence_item(s) for s in h_result.prediction.supporting_evidence],
                "counter": [_evidence_item(s) for s in h_result.prediction.counter_evidence],
            },
            "justification": {
                "claim": f"{h_result.hypothesis_id} is {label}.",
                "inference": h_result.decision.rationale,
                "limitations": (
                    "No supporting evidence extracted."
                    if not h_result.prediction.supporting_evidence
                    else "Evidence may not cover the full contract context."
                ),
            },
            "risk": risk,
        }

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
        now = datetime.now(timezone.utc)
        step_types = [
            ("load_inputs", "pipeline"),
            ("nli_infer", "model"),
            ("evidence_map", "model"),
            ("playbook_map", "playbook"),
            ("format_response", "pipeline"),
        ]
        latency_sec = max(h_result.latency_ms, 0.0) / 1000.0
        step_delta = latency_sec / len(step_types) if step_types else 0.0
        start_base = now

        chunk_ids = {
            s.chunk_id for s in (
                h_result.prediction.supporting_evidence + h_result.prediction.counter_evidence
            )
        }
        chunk_count = len(chunk_ids)
        label = h_result.prediction.predicted_label.value

        step_inputs_outputs = [
            (
                {"hypothesis_id": h_result.hypothesis_id},
                {"chunk_count": chunk_count, "hypothesis_text": h_result.prediction.hypothesis_text},
            ),
            (
                {"hypothesis_text": h_result.prediction.hypothesis_text, "chunk_count": chunk_count},
                {"predicted_label": label, "confidence": h_result.prediction.confidence},
            ),
            (
                {"predicted_label": label},
                {
                    "supporting_count": len(h_result.prediction.supporting_evidence),
                    "counter_count": len(h_result.prediction.counter_evidence),
                },
            ),
            (
                {"hypothesis_id": h_result.hypothesis_id, "predicted_label": label},
                {
                    "status": h_result.decision.status,
                    "severity": h_result.decision.severity.value,
                    "action": h_result.decision.recommended_action.value,
                    "rationale": h_result.decision.rationale,
                },
            ),
            (
                {"decision_label": label},
                {"trace_ready": True},
            ),
        ]

        steps: list[dict[str, Any]] = []
        for idx, ((step_type, producer), (inputs, outputs)) in enumerate(
            zip(step_types, step_inputs_outputs),
            start=1,
        ):
            step_start = start_base.timestamp() + (idx - 1) * step_delta
            step_end = start_base.timestamp() + idx * step_delta
            steps.append(
                {
                    "step_id": f"{h_result.hypothesis_id}_step_{idx:02d}",
                    "step_type": step_type,
                    "producer": {"component": producer},
                    "started_at": datetime.fromtimestamp(step_start, tz=timezone.utc).isoformat(),
                    "ended_at": datetime.fromtimestamp(step_end, tz=timezone.utc).isoformat(),
                    "inputs": inputs,
                    "outputs": outputs,
                }
            )
        return steps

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
        hypothesis_count = len(result.hypothesis_results)
        correct_count = 0
        compliant_count = 0
        quote_integrity_count = 0
        label_counts = {
            NLILabel.ENTAILED.value: 0,
            NLILabel.CONTRADICTED.value: 0,
            NLILabel.NOT_MENTIONED.value: 0,
        }
        confusion_counts: dict[str, int] = {}

        for h_result in result.hypothesis_results:
            predicted = h_result.prediction.predicted_label
            gold = h_result.gold_label
            label_counts[predicted.value] += 1

            if predicted == gold:
                correct_count += 1
            else:
                key = f"{gold.value}->{predicted.value}"
                confusion_counts[key] = confusion_counts.get(key, 0) + 1

            evidence_required = predicted in {NLILabel.ENTAILED, NLILabel.CONTRADICTED}
            has_supporting = len(h_result.prediction.supporting_evidence) > 0
            if (not evidence_required) or has_supporting:
                compliant_count += 1

            if h_result.quote_integrity_pass:
                quote_integrity_count += 1

        denom = float(hypothesis_count) if hypothesis_count else 1.0
        metrics: dict[str, Any] = {
            "hypothesis_count": 17,
            "correct_count": correct_count,
            "compliant_count": compliant_count,
            "quote_integrity_count": quote_integrity_count,
            "contract_accuracy": correct_count / denom,
            "groundedness_rate": compliant_count / denom,
            "quote_integrity_rate": quote_integrity_count / denom,
            "contract_latency_ms": result.contract_latency_ms,
            "label_counts": label_counts,
        }
        if confusion_counts:
            metrics["confusion_counts"] = confusion_counts
        return metrics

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
        validations: list[dict[str, Any]] = []
        predicted = h_result.prediction.predicted_label
        supporting = h_result.prediction.supporting_evidence
        evidence_required = predicted in {NLILabel.ENTAILED, NLILabel.CONTRADICTED}
        related_chunk_ids = [span.chunk_id for span in supporting]

        validations.append(
            {
                "validator_id": "evidence_present_when_required",
                "status": "FAIL" if evidence_required and not supporting else "PASS",
                "message": (
                    "Supporting evidence missing for evidence-required label."
                    if evidence_required and not supporting
                    else "Evidence compliance check passed."
                ),
                "related_hypothesis_id": h_result.hypothesis_id,
                "related_chunk_ids": related_chunk_ids,
            }
        )

        validations.append(
            {
                "validator_id": "quote_integrity",
                "status": "PASS" if h_result.quote_integrity_pass else "FAIL",
                "message": (
                    "Quote integrity passed."
                    if h_result.quote_integrity_pass
                    else "One or more evidence quotes failed integrity checks."
                ),
                "related_hypothesis_id": h_result.hypothesis_id,
                "related_chunk_ids": related_chunk_ids,
            }
        )

        valid_labels = {label.value for label in NLILabel}
        label_ok = predicted.value in valid_labels
        validations.append(
            {
                "validator_id": "label_schema",
                "status": "PASS" if label_ok else "FAIL",
                "message": "Label is valid." if label_ok else "Predicted label is outside NLILabel enum.",
                "related_hypothesis_id": h_result.hypothesis_id,
            }
        )

        low_conf = h_result.prediction.confidence < 0.5
        validations.append(
            {
                "validator_id": "confidence_range",
                "status": "WARN" if low_conf else "PASS",
                "message": (
                    "Low confidence prediction (<0.5)."
                    if low_conf
                    else "Confidence is within expected range."
                ),
                "related_hypothesis_id": h_result.hypothesis_id,
            }
        )
        return validations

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
        validations: list[dict[str, Any]] = []
        hypothesis_traces = trace.get("hypothesis_traces", [])

        count_ok = len(hypothesis_traces) == 17
        validations.append(
            {
                "validator_id": "hypothesis_count_check",
                "status": "PASS" if count_ok else "FAIL",
                "message": (
                    "Hypothesis trace count is 17."
                    if count_ok
                    else f"Hypothesis trace count is {len(hypothesis_traces)}; expected 17."
                ),
            }
        )

        expected_ids = {f"H{i:02d}" for i in range(1, 18)}
        found_ids = {h.get("hypothesis_id") for h in hypothesis_traces}
        missing_ids = sorted(expected_ids - found_ids)
        coverage_ok = not missing_ids
        validations.append(
            {
                "validator_id": "all_hypotheses_covered",
                "status": "PASS" if coverage_ok else "FAIL",
                "message": (
                    "All hypothesis IDs H01-H17 are present."
                    if coverage_ok
                    else f"Missing hypothesis IDs: {', '.join(missing_ids)}."
                ),
            }
        )

        expected_correct = sum(
            1 for h in contract_result.hypothesis_results
            if h.prediction.predicted_label == h.gold_label
        )
        trace_correct = trace.get("metrics", {}).get("correct_count")
        consistent = trace_correct == expected_correct
        validations.append(
            {
                "validator_id": "metrics_consistent",
                "status": "PASS" if consistent else "WARN",
                "message": (
                    "Metrics are consistent with hypothesis results."
                    if consistent
                    else f"correct_count mismatch: trace={trace_correct}, expected={expected_correct}."
                ),
            }
        )

        schema_ok = trace.get("schema_version") == self.SCHEMA_VERSION
        validations.append(
            {
                "validator_id": "schema_version_check",
                "status": "PASS" if schema_ok else "FAIL",
                "message": (
                    "Schema version is valid."
                    if schema_ok
                    else f"Invalid schema_version: {trace.get('schema_version')!r}."
                ),
            }
        )
        return validations
