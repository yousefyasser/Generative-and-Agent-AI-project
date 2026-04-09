"""
runtrace_validation.py
---------------------
Validation helpers for hypothesis-level and run-level checks.
"""

from __future__ import annotations

from typing import Any

from pipeline.types import ContractResult, HypothesisResult, NLILabel


class RunTraceValidationMixin:
    def _validate_hypothesis(
        self,
        h_result: HypothesisResult,
    ) -> list[dict[str, Any]]:
        validations: list[dict[str, Any]] = []
        predicted = h_result.prediction.predicted_label
        supporting = h_result.prediction.supporting_evidence
        counter = h_result.prediction.counter_evidence
        evidence_required = predicted in {NLILabel.ENTAILED, NLILabel.CONTRADICTED}
        all_evidence = supporting + counter
        related_chunk_ids = [span.chunk_id for span in all_evidence]

        validations.append(
            {
                "validator_id": "evidence_present_when_required",
                "status": "FAIL" if evidence_required and not all_evidence else "PASS",
                "message": (
                    "Evidence missing for evidence-required label."
                    if evidence_required and not all_evidence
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
        expected_correct_count: int | None = None,
    ) -> list[dict[str, Any]]:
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

        expected_correct = expected_correct_count
        if expected_correct is None:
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

    def _validate_artifact_consistency(
        self,
        model_annotations: dict[str, dict[str, Any]],
        playbook_by_hypothesis: dict[str, dict[str, Any]],
        gold_annotations: dict[str, dict[str, Any]],
        dataset_to_hypothesis: dict[str, str],
    ) -> list[dict[str, Any]]:
        validations: list[dict[str, Any]] = []

        if model_annotations and gold_annotations:
            validations.append(
                {
                    "validator_id": "annotation_coverage_for_all_17",
                    "status": "PASS" if len(gold_annotations) >= 17 else "FAIL",
                    "message": (
                        "Gold annotation coverage is complete for 17 hypotheses."
                        if len(gold_annotations) >= 17
                        else f"Gold annotation coverage is {len(gold_annotations)}; expected at least 17."
                    ),
                }
            )

        if model_annotations and playbook_by_hypothesis:
            mismatches: list[str] = []
            for dataset_key, hypothesis_id in dataset_to_hypothesis.items():
                model_item = model_annotations.get(dataset_key)
                playbook_item = playbook_by_hypothesis.get(hypothesis_id)
                if not model_item or not playbook_item:
                    continue
                model_label = self._normalize_label(model_item.get("choice")).value
                playbook_label = self._normalize_label(playbook_item.get("label")).value
                if model_label != playbook_label:
                    mismatches.append(
                        f"{hypothesis_id}: model={model_label}, playbook={playbook_label}"
                    )

            validations.append(
                {
                    "validator_id": "model_vs_playbook_label_consistency",
                    "status": "PASS" if not mismatches else "WARN",
                    "message": (
                        "Model and playbook labels are consistent."
                        if not mismatches
                        else f"Label mismatches detected: {'; '.join(mismatches)}"
                    ),
                }
            )

        return validations
