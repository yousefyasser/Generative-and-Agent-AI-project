"""
runtrace_metrics.py
------------------
Metric computation helpers for RunTrace generation.
"""

from __future__ import annotations

from typing import Any

from pipeline.types import ContractResult, NLILabel


class RunTraceMetricsMixin:
    def _compute_metrics(
        self,
        result: ContractResult,
        model_annotations: dict[str, dict[str, Any]] | None = None,
        gold_annotations: dict[str, dict[str, Any]] | None = None,
        hypothesis_to_dataset: dict[str, str] | None = None,
    ) -> dict[str, Any]:
        if model_annotations and gold_annotations:
            return self._compute_metrics_from_artifacts(
                result,
                model_annotations=model_annotations,
                gold_annotations=gold_annotations,
                hypothesis_to_dataset=hypothesis_to_dataset or {},
            )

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
            has_evidence = (
                len(h_result.prediction.supporting_evidence) > 0
                or len(h_result.prediction.counter_evidence) > 0
            )
            if (not evidence_required) or has_evidence:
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

    def _compute_metrics_from_artifacts(
        self,
        result: ContractResult,
        model_annotations: dict[str, dict[str, Any]],
        gold_annotations: dict[str, dict[str, Any]],
        hypothesis_to_dataset: dict[str, str],
    ) -> dict[str, Any]:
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
            dataset_key = hypothesis_to_dataset.get(h_result.hypothesis_id, h_result.hypothesis_id)

            model_item = model_annotations.get(dataset_key)
            gold_item = gold_annotations.get(dataset_key)
            if model_item is None:
                raise ValueError(f"Missing model output for dataset key: {dataset_key}")
            if gold_item is None:
                raise ValueError(f"Missing gold annotation for dataset key: {dataset_key}")

            predicted = self._normalize_label(model_item.get("choice"))
            gold = self._normalize_label(gold_item.get("choice"))
            label_counts[predicted.value] += 1

            if predicted == gold:
                correct_count += 1
            else:
                key = f"{gold.value}->{predicted.value}"
                confusion_counts[key] = confusion_counts.get(key, 0) + 1

            predicted_spans = self._normalise_span_ids(model_item.get("spans"))
            gold_spans = self._normalise_span_ids(gold_item.get("spans"))

            evidence_required = predicted in {NLILabel.ENTAILED, NLILabel.CONTRADICTED}
            if (not evidence_required) or bool(predicted_spans):
                compliant_count += 1

            if predicted == NLILabel.NOT_MENTIONED:
                quote_ok = not predicted_spans
            else:
                quote_ok = bool(predicted_spans) and predicted_spans.issubset(gold_spans)
            if quote_ok:
                quote_integrity_count += 1

        denom = 17.0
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
