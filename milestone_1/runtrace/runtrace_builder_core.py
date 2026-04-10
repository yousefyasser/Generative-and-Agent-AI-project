"""
runtrace_builder_core.py
------------------------
Core RunTrace builder orchestration and schema block builders.
"""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from pipeline.types import ContractNLIEntry, ContractResult, HypothesisResult, NLILabel
from runtrace.runtrace_artifact_helpers import RunTraceArtifactMixin
from runtrace.runtrace_config import RunConfig
from runtrace.runtrace_metrics import RunTraceMetricsMixin
from runtrace.runtrace_validation import RunTraceValidationMixin


class RunTraceBuilder(
    RunTraceArtifactMixin,
    RunTraceMetricsMixin,
    RunTraceValidationMixin,
):
    """Converts ContractResult + ContractNLIEntry into a RunTrace dict."""

    SCHEMA_VERSION = "1.0-ms1"

    def __init__(
        self,
        run_config: RunConfig,
        playbook: dict[str, Any],
    ):
        self.run_config = run_config
        self.playbook = playbook
        self._started_at: str | None = None

    def build_trace(
        self,
        contract: ContractNLIEntry,
        result: ContractResult,
        model_output: dict[str, Any] | None = None,
        playbook_output: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        if len(result.hypothesis_results) != 17:
            raise ValueError("ContractResult must contain exactly 17 hypothesis results.")

        if self._started_at is None:
            self._started_at = datetime.now(timezone.utc).isoformat()
        ended_at = datetime.now(timezone.utc).isoformat()

        model_annotations = self._extract_model_annotations(model_output)
        playbook_by_hypothesis = self._index_playbook_output(playbook_output)
        gold_annotations = self._extract_gold_annotations(contract)

        hypothesis_ids = [h.hypothesis_id for h in result.hypothesis_results]
        dataset_to_hypothesis, hypothesis_to_dataset = self._build_hypothesis_key_maps(
            hypothesis_ids=hypothesis_ids,
            model_annotations=model_annotations,
            gold_annotations=gold_annotations,
        )

        if model_annotations:
            self._validate_required_dataset_keys(
                model_annotations,
                dataset_to_hypothesis,
                source_name="model_output.annotations",
            )
        if gold_annotations:
            self._validate_required_dataset_keys(
                gold_annotations,
                dataset_to_hypothesis,
                source_name="annotation_set",
            )

        trace: dict[str, Any] = {
            "schema_version": self.SCHEMA_VERSION,
            "run": self._build_run_block(started_at=self._started_at, ended_at=ended_at),
            "contract": self._build_contract_block(contract),
            "playbook": self._build_playbook_block(),
            "hypothesis_traces": [
                self._build_hypothesis_trace(
                    h_result,
                    dataset_hypothesis_key=hypothesis_to_dataset.get(h_result.hypothesis_id),
                    model_annotation=model_annotations.get(
                        hypothesis_to_dataset.get(h_result.hypothesis_id, h_result.hypothesis_id)
                    ),
                    playbook_entry=playbook_by_hypothesis.get(h_result.hypothesis_id),
                )
                for h_result in result.hypothesis_results
            ],
            "metrics": self._compute_metrics(
                result,
                model_annotations=model_annotations,
                gold_annotations=gold_annotations,
                hypothesis_to_dataset=hypothesis_to_dataset,
            ),
        }

        expected_correct = self._compute_expected_correct(
            result,
            model_annotations=model_annotations,
            gold_annotations=gold_annotations,
            hypothesis_to_dataset=hypothesis_to_dataset,
        )
        trace["run_validations"] = self._validate_trace(
            trace,
            result,
            expected_correct_count=expected_correct,
        )
        trace["run_validations"].extend(
            self._validate_artifact_consistency(
                model_annotations=model_annotations,
                playbook_by_hypothesis=playbook_by_hypothesis,
                gold_annotations=gold_annotations,
                dataset_to_hypothesis=dataset_to_hypothesis,
            )
        )
        return trace

    def write_trace(self, trace: dict[str, Any], output_path: str | Path) -> None:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(
            json.dumps(trace, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

    def _build_run_block(
        self,
        started_at: str,
        ended_at: str,
    ) -> dict[str, Any]:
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
        return {
            "playbook_id": self.playbook["playbook_id"],
            "version": str(self.playbook["version"]),
            "ruleset_hash": self.playbook["ruleset_hash"],
        }

    def _build_hypothesis_trace(
        self,
        h_result: HypothesisResult,
        dataset_hypothesis_key: str | None = None,
        model_annotation: dict[str, Any] | None = None,
        playbook_entry: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        return {
            "hypothesis_id": h_result.hypothesis_id,
            "dataset_hypothesis_key": dataset_hypothesis_key or h_result.hypothesis_id,
            "hypothesis_text": h_result.prediction.hypothesis_text,
            "gold_label": h_result.gold_label.value,
            "latency_ms": h_result.latency_ms,
            "compliant_evidence_required": (
                self._resolve_predicted_label(h_result, model_annotation)
                in {NLILabel.ENTAILED, NLILabel.CONTRADICTED}
            ),
            "quote_integrity_pass": h_result.quote_integrity_pass,
            "steps": self._build_steps(h_result, model_annotation=model_annotation),
            "decision": self._build_decision_block(
                h_result,
                model_annotation=model_annotation,
                playbook_entry=playbook_entry,
            ),
            "validations": self._validate_hypothesis(h_result),
        }

    def _build_decision_block(
        self,
        h_result: HypothesisResult,
        model_annotation: dict[str, Any] | None = None,
        playbook_entry: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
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

        predicted_label = self._resolve_predicted_label(h_result, model_annotation)
        label = predicted_label.value
        confidence = h_result.prediction.confidence
        decision_rationale = h_result.decision.rationale
        if playbook_entry:
            decision_rationale = str(playbook_entry.get("rationale", decision_rationale))

        risk: dict[str, Any] = {
            "severity": str(playbook_entry.get("severity", h_result.decision.severity.value))
            if playbook_entry else h_result.decision.severity.value,
            "criticality": str(playbook_entry.get("criticality", h_result.decision.criticality.value))
            if playbook_entry else h_result.decision.criticality.value,
            "playbook_rule_ids": h_result.decision.playbook_rule_ids,
            "recommended_action": str(playbook_entry.get("action", h_result.decision.recommended_action.value))
            if playbook_entry else h_result.decision.recommended_action.value,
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
                "inference": decision_rationale,
                "limitations": (
                    "No supporting evidence extracted."
                    if not h_result.prediction.supporting_evidence
                    else "Evidence may not cover the full contract context."
                ),
            },
            "risk": risk,
        }

    def _build_steps(
        self,
        h_result: HypothesisResult,
        model_annotation: dict[str, Any] | None = None,
    ) -> list[dict[str, Any]]:
        step_types = [
            ("model_inference", "model"),
            ("playbook_mapping", "playbook"),
        ]
        started_at, ended_at = self._resolve_step_window(h_result, model_annotation)
        total_window = ended_at - started_at
        if total_window.total_seconds() < 0:
            total_window = timedelta(0)
        step_delta = total_window / len(step_types) if step_types else timedelta(0)

        chunk_ids = {
            s.chunk_id for s in (
                h_result.prediction.supporting_evidence + h_result.prediction.counter_evidence
            )
        }
        chunk_count = len(chunk_ids)
        label = h_result.prediction.predicted_label.value

        step_inputs_outputs = [
            (
                {
                    "hypothesis_id": h_result.hypothesis_id,
                    "hypothesis_text": h_result.prediction.hypothesis_text,
                    "chunk_count": chunk_count,
                },
                {"predicted_label": label, "confidence": h_result.prediction.confidence},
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
        ]

        steps: list[dict[str, Any]] = []
        total_steps = len(step_types)
        for idx, ((step_type, producer), (inputs, outputs)) in enumerate(
            zip(step_types, step_inputs_outputs),
            start=1,
        ):
            step_start = started_at + (idx - 1) * step_delta
            step_end = ended_at if idx == total_steps else (started_at + idx * step_delta)
            steps.append(
                {
                    "step_id": f"{h_result.hypothesis_id}_step_{idx:02d}",
                    "step_type": step_type,
                    "producer": {"component": producer},
                    "started_at": step_start.isoformat(),
                    "ended_at": step_end.isoformat(),
                    "inputs": inputs,
                    "outputs": outputs,
                }
            )
        return steps

    def _resolve_step_window(
        self,
        h_result: HypothesisResult,
        model_annotation: dict[str, Any] | None,
    ) -> tuple[datetime, datetime]:
        fallback_start = datetime.now(timezone.utc)
        fallback_end = fallback_start + timedelta(milliseconds=max(h_result.latency_ms, 0.0))
        if not model_annotation:
            return fallback_start, fallback_end

        start_raw = model_annotation.get("start_time")
        end_raw = model_annotation.get("end_time")
        if start_raw is None or end_raw is None:
            return fallback_start, fallback_end

        try:
            start_dt = datetime.fromisoformat(str(start_raw))
            end_dt = datetime.fromisoformat(str(end_raw))
        except ValueError:
            return fallback_start, fallback_end

        if end_dt < start_dt:
            return start_dt, start_dt
        return start_dt, end_dt
