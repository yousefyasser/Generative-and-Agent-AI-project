"""
runtrace_artifact_helpers.py
----------------------------
Helper methods for parsing artifact payloads and normalizing labels/keys.
"""

from __future__ import annotations

from typing import Any

from pipeline.types import ContractNLIEntry, HypothesisResult, NLILabel


class RunTraceArtifactMixin:
    def _extract_model_annotations(
        self,
        model_output: dict[str, Any] | None,
    ) -> dict[str, dict[str, Any]]:
        if not model_output:
            return {}
        annotations = model_output.get("annotations", model_output)
        if not isinstance(annotations, dict):
            raise ValueError("model_output must be a dict with an 'annotations' object.")
        return {
            str(key): value
            for key, value in annotations.items()
            if isinstance(value, dict)
        }

    def _index_playbook_output(
        self,
        playbook_output: list[dict[str, Any]] | None,
    ) -> dict[str, dict[str, Any]]:
        if not playbook_output:
            return {}
        indexed: dict[str, dict[str, Any]] = {}
        for item in playbook_output:
            hypothesis_id = str(item.get("hypothesis_id", "")).strip()
            if hypothesis_id:
                indexed[hypothesis_id] = item
        return indexed

    def _extract_gold_annotations(
        self,
        contract: ContractNLIEntry,
    ) -> dict[str, dict[str, Any]]:
        return {
            ann.hypothesis_id: {
                "choice": ann.gold_label.value,
                "spans": list(ann.evidence_span_ids),
            }
            for ann in contract.annotations
        }

    def _build_hypothesis_key_maps(
        self,
        hypothesis_ids: list[str],
        model_annotations: dict[str, dict[str, Any]],
        gold_annotations: dict[str, dict[str, Any]],
    ) -> tuple[dict[str, str], dict[str, str]]:
        expected_ids = sorted(hypothesis_ids)
        reference_keys = model_annotations.keys() or gold_annotations.keys()

        if reference_keys and all(str(key).upper().startswith("H") for key in reference_keys):
            dataset_to_hypothesis = {h_id: h_id for h_id in expected_ids}
            hypothesis_to_dataset = {h_id: h_id for h_id in expected_ids}
            return dataset_to_hypothesis, hypothesis_to_dataset

        sorted_dataset_keys = sorted(
            [str(key) for key in reference_keys],
            key=self._dataset_key_sort_key,
        )
        if not sorted_dataset_keys:
            dataset_to_hypothesis = {h_id: h_id for h_id in expected_ids}
            hypothesis_to_dataset = {h_id: h_id for h_id in expected_ids}
            return dataset_to_hypothesis, hypothesis_to_dataset

        if len(sorted_dataset_keys) < len(expected_ids):
            raise ValueError(
                f"Expected at least {len(expected_ids)} dataset hypothesis keys, got {len(sorted_dataset_keys)}."
            )

        dataset_to_hypothesis = {
            dataset_key: hypothesis_id
            for dataset_key, hypothesis_id in zip(sorted_dataset_keys, expected_ids)
        }
        hypothesis_to_dataset = {
            hypothesis_id: dataset_key
            for dataset_key, hypothesis_id in dataset_to_hypothesis.items()
        }
        return dataset_to_hypothesis, hypothesis_to_dataset

    def _validate_required_dataset_keys(
        self,
        source: dict[str, dict[str, Any]],
        dataset_to_hypothesis: dict[str, str],
        source_name: str,
    ) -> None:
        required_keys = set(dataset_to_hypothesis.keys())
        found_keys = set(source.keys())
        missing = sorted(required_keys - found_keys, key=self._dataset_key_sort_key)
        if missing:
            raise ValueError(f"Missing keys in {source_name}: {', '.join(missing)}")

    def _dataset_key_sort_key(self, key: str) -> tuple[int, str]:
        token = str(key).strip().lower()
        if token.startswith("nda-"):
            suffix = token.split("-", maxsplit=1)[1]
            if suffix.isdigit():
                return (int(suffix), token)
        if token.startswith("h") and token[1:].isdigit():
            return (int(token[1:]), token)
        return (10_000, token)

    def _normalise_span_ids(self, spans: Any) -> set[int]:
        if spans is None:
            return set()
        if not isinstance(spans, list):
            raise ValueError("Span IDs must be provided as a list.")
        normalised: set[int] = set()
        for span in spans:
            try:
                normalised.add(int(span))
            except (TypeError, ValueError) as exc:
                raise ValueError(f"Invalid span ID value: {span!r}") from exc
        return normalised

    def _normalize_label(self, raw_label: Any) -> NLILabel:
        token = str(raw_label).strip().upper().replace(" ", "_")
        mapping = {
            "ENTAILMENT": NLILabel.ENTAILED,
            "ENTAILS": NLILabel.ENTAILED,
            "ENTAILED": NLILabel.ENTAILED,
            "CONTRADICTION": NLILabel.CONTRADICTED,
            "CONTRADICTS": NLILabel.CONTRADICTED,
            "CONTRADICTED": NLILabel.CONTRADICTED,
            "NOTMENTIONED": NLILabel.NOT_MENTIONED,
            "NOT_MENTIONED": NLILabel.NOT_MENTIONED,
        }
        if token not in mapping:
            raise ValueError(f"Unknown label token: {raw_label!r}")
        return mapping[token]

    def _resolve_predicted_label(
        self,
        h_result: HypothesisResult,
        model_annotation: dict[str, Any] | None,
    ) -> NLILabel:
        if not model_annotation:
            return h_result.prediction.predicted_label
        return self._normalize_label(model_annotation.get("choice"))

    def _compute_expected_correct(
        self,
        result,
        model_annotations: dict[str, dict[str, Any]],
        gold_annotations: dict[str, dict[str, Any]],
        hypothesis_to_dataset: dict[str, str],
    ) -> int | None:
        if not model_annotations or not gold_annotations:
            return None

        expected = 0
        for h_result in result.hypothesis_results:
            dataset_key = hypothesis_to_dataset.get(h_result.hypothesis_id, h_result.hypothesis_id)
            model_item = model_annotations.get(dataset_key)
            gold_item = gold_annotations.get(dataset_key)
            if model_item is None or gold_item is None:
                continue
            if self._normalize_label(model_item.get("choice")) == self._normalize_label(gold_item.get("choice")):
                expected += 1
        return expected
