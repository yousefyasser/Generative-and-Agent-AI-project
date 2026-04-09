from __future__ import annotations

import argparse
import hashlib
import json
import sys
import types
from pathlib import Path
from typing import Any

import yaml

NDA_TO_HID = {
    "nda-1": "H01",
    "nda-2": "H02",
    "nda-3": "H03",
    "nda-4": "H04",
    "nda-5": "H05",
    "nda-7": "H06",
    "nda-8": "H07",
    "nda-10": "H08",
    "nda-11": "H09",
    "nda-12": "H10",
    "nda-13": "H11",
    "nda-15": "H12",
    "nda-16": "H13",
    "nda-17": "H14",
    "nda-18": "H15",
    "nda-19": "H16",
    "nda-20": "H17",
}


def _inject_playbook_stub() -> None:
    playbook_pkg = types.ModuleType("playbook")
    mapper_mod = types.ModuleType("playbook.playbook_mapper")

    class PlaybookMapper:  # pragma: no cover - runtime stub for import compatibility
        pass

    mapper_mod.PlaybookMapper = PlaybookMapper
    sys.modules.setdefault("playbook", playbook_pkg)
    sys.modules["playbook.playbook_mapper"] = mapper_mod


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Generate one runtrace from existing model/playbook outputs.",
    )
    parser.add_argument(
        "--dataset",
        default="contract-nli/contract-nli/test.json",
        help="Path to ContractNLI split JSON.",
    )
    parser.add_argument(
        "--playbook",
        default="artifacts/playbook.yaml",
        help="Path to playbook.yaml.",
    )
    parser.add_argument(
        "--model-output",
        default="artifacts/model_output.json",
        help="Path to model output JSON.",
    )
    parser.add_argument(
        "--playbook-output",
        default="artifacts/playbook_output.json",
        help="Path to playbook output JSON.",
    )
    parser.add_argument(
        "--contract-index",
        type=int,
        default=0,
        help="Zero-based index in dataset['documents'].",
    )
    parser.add_argument(
        "--output",
        default="artifacts/runtrace.json",
        help="Output runtrace JSON path.",
    )
    return parser


def _normalize_label(raw_label: str) -> str:
    token = str(raw_label).strip().upper().replace(" ", "_")
    mapping = {
        "ENTAILMENT": "ENTAILED",
        "ENTAILS": "ENTAILED",
        "ENTAILED": "ENTAILED",
        "CONTRADICTION": "CONTRADICTED",
        "CONTRADICTS": "CONTRADICTED",
        "CONTRADICTED": "CONTRADICTED",
        "NOTMENTIONED": "NOT_MENTIONED",
        "NOT_MENTIONED": "NOT_MENTIONED",
    }
    if token not in mapping:
        raise ValueError(f"Unsupported label token: {raw_label!r}")
    return mapping[token]


def _load_json(path: Path) -> Any:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def main() -> None:
    args = _build_parser().parse_args()

    repo_root = Path(__file__).resolve().parents[2]
    ms1_root = repo_root / "milestone_1"
    sys.path.insert(0, str(ms1_root))
    _inject_playbook_stub()

    from pipeline.types import (  # pylint: disable=import-outside-toplevel
        ContractChunk,
        ContractNLIEntry,
        ContractResult,
        Criticality,
        EvidenceSpan,
        GoldAnnotation,
        HypothesisResult,
        NLILabel,
        NLIPrediction,
        PlaybookDecision,
        ReviewAction,
        RiskSeverity,
    )
    from runtrace.runtrace_builder import (  # pylint: disable=import-outside-toplevel
        RunConfig,
        RunTraceBuilder,
    )

    dataset_path = repo_root / args.dataset
    playbook_path = repo_root / args.playbook
    model_output_path = repo_root / args.model_output
    playbook_output_path = repo_root / args.playbook_output
    output_path = repo_root / args.output

    playbook_bytes = playbook_path.read_bytes()
    playbook = yaml.safe_load(playbook_bytes)
    checks_by_id: dict[str, dict[str, Any]] = {
        check["hypothesis_id"]: check for check in playbook["checks"]
    }

    dataset = _load_json(dataset_path)
    model_output = _load_json(model_output_path)
    playbook_output = _load_json(playbook_output_path)

    if "documents" not in dataset or not isinstance(dataset["documents"], list):
        raise ValueError("Dataset JSON must contain a 'documents' list.")
    if not (0 <= args.contract_index < len(dataset["documents"])):
        raise ValueError(
            f"contract-index {args.contract_index} is out of range for {len(dataset['documents'])} documents."
        )
    if "annotations" not in model_output or not isinstance(model_output["annotations"], dict):
        raise ValueError("Model output must contain an 'annotations' object.")
    if not isinstance(playbook_output, list):
        raise ValueError("Playbook output must be a list of objects.")

    playbook_by_hid = {
        str(item.get("hypothesis_id")): item
        for item in playbook_output
        if isinstance(item, dict) and item.get("hypothesis_id")
    }

    model_output_for_builder = {
        "annotations": {
            hid: (
                model_output["annotations"].get(nda_key)
                or model_output["annotations"].get(hid)
            )
            for nda_key, hid in NDA_TO_HID.items()
            if (nda_key in model_output["annotations"]) or (hid in model_output["annotations"])
        }
    }

    doc = dataset["documents"][args.contract_index]
    contract_id = f"contractnli_test_{doc['id']:03d}"
    full_text = doc["text"]

    chunks: list[ContractChunk] = []
    for i, span in enumerate(doc["spans"]):
        char_start, char_end = span
        chunks.append(
            ContractChunk(
                chunk_id=f"{contract_id}_chunk_{i:03d}",
                text=full_text[char_start:char_end],
                char_start=char_start,
                char_end=char_end,
                section_path=f"Sentence {i + 1}",
            )
        )

    annotations: list[GoldAnnotation] = []
    hypothesis_results: list[HypothesisResult] = []

    raw_annos = doc["annotation_sets"][0]["annotations"]
    label_to_status = playbook["global_defaults"]["label_to_status"]
    defaults = playbook["global_defaults"]["label_to_default_decision"]

    for nda_key, hid in NDA_TO_HID.items():
        check = checks_by_id[hid]
        raw_anno = raw_annos[nda_key]

        gold_label = NLILabel(_normalize_label(raw_anno["choice"]))
        gold_spans = [str(span_id) for span_id in raw_anno["spans"]]
        annotations.append(
            GoldAnnotation(
                hypothesis_id=hid,
                gold_label=gold_label,
                evidence_span_ids=gold_spans,
            )
        )

        model_row = model_output["annotations"].get(nda_key) or model_output["annotations"].get(hid)
        if model_row is None:
            raise ValueError(f"Missing model output for dataset key: {nda_key}")

        predicted_label = NLILabel(_normalize_label(model_row.get("choice")))
        predicted_spans = model_row.get("spans", [])

        supporting: list[EvidenceSpan] = []
        counter: list[EvidenceSpan] = []
        if predicted_label in {NLILabel.ENTAILED, NLILabel.CONTRADICTED}:
            target = supporting if predicted_label == NLILabel.ENTAILED else counter
            for span_idx in predicted_spans:
                chunk = chunks[int(span_idx)]
                target.append(
                    EvidenceSpan(
                        chunk_id=chunk.chunk_id,
                        quote=chunk.text,
                        relevance_score=0.95,
                        char_start=chunk.char_start,
                        char_end=chunk.char_end,
                    )
                )

        confidence = float(model_row.get("confidence", 0.92))
        prediction = NLIPrediction(
            hypothesis_id=hid,
            hypothesis_text=check["hypothesis_text"],
            predicted_label=predicted_label,
            confidence=confidence,
            supporting_evidence=supporting,
            counter_evidence=counter,
            latency_ms=float(model_row.get("latency_ms", 120.0)),
        )

        pred_key = predicted_label.value
        playbook_row = playbook_by_hid.get(hid)

        if playbook_row:
            status = str(playbook_row.get("status", label_to_status[pred_key]))
            severity_key = str(playbook_row.get("severity", defaults[pred_key]["severity"]))
            action_key = str(playbook_row.get("action", defaults[pred_key]["action"]))
            rationale = str(playbook_row.get("rationale", ""))
            rule_ids = [hid, "playbook_output"]
        else:
            status = label_to_status[pred_key]
            override = (check.get("overrides") or {}).get(pred_key)
            if override:
                severity_key = override["severity"]
                action_key = override["action"]
                rule_ids = [hid]
            else:
                severity_key = defaults[pred_key]["severity"]
                action_key = defaults[pred_key]["action"]
                rule_ids = [hid, "global_defaults"]

            rationale_template = check["rationale_templates"][status]
            rationale = (
                rationale_template.replace("{HYPOTHESIS_TITLE}", check["title"])
                .replace("{SEVERITY}", severity_key)
                .replace("{ACTION}", action_key)
                .replace("{EVIDENCE_SUMMARY}", "Generated from model output spans.")
                .replace(
                    "{TOP_CITATION}",
                    (supporting[0].chunk_id if supporting else (counter[0].chunk_id if counter else "N/A")),
                )
                .replace("{CONFIDENCE}", f"{prediction.confidence:.2f}")
            )

        decision = PlaybookDecision(
            hypothesis_id=hid,
            status=status,
            severity=RiskSeverity(severity_key),
            recommended_action=ReviewAction(action_key),
            criticality=Criticality(check["criticality"]),
            rationale=rationale,
            playbook_rule_ids=rule_ids,
        )

        hypothesis_results.append(
            HypothesisResult(
                hypothesis_id=hid,
                gold_label=gold_label,
                prediction=prediction,
                decision=decision,
                compliant_evidence_required=predicted_label in {NLILabel.ENTAILED, NLILabel.CONTRADICTED},
                quote_integrity_pass=True,
                latency_ms=float(model_row.get("latency_ms", 150.0)),
            )
        )

    contract = ContractNLIEntry(
        contract_id=contract_id,
        source_name=doc["file_name"],
        full_text=full_text,
        hash_sha256=hashlib.sha256(full_text.encode("utf-8")).hexdigest(),
        chunks=chunks,
        annotations=annotations,
        source_type="pdf" if str(doc["file_name"]).endswith(".pdf") else "txt",
        language="en",
    )

    result = ContractResult(
        contract_id=contract.contract_id,
        hypothesis_results=hypothesis_results,
        contract_latency_ms=2500.0,
    )

    class FilePlaybookMapper:
        playbook_id = playbook["playbook_id"]
        version = str(playbook["version"])
        ruleset_hash = hashlib.sha256(playbook_bytes).hexdigest()

    builder = RunTraceBuilder(
        run_config=RunConfig(
            run_id=f"run_{hashlib.md5(playbook_bytes).hexdigest()[:8]}",
            base_model="integrated-model",
        ),
        playbook_mapper=FilePlaybookMapper(),
    )

    trace = builder.build_trace(
        contract,
        result,
        model_output=model_output_for_builder,
        playbook_output=playbook_output,
    )
    builder.write_trace(trace, output_path)

    print(f"Dataset used: {dataset_path}")
    print(f"Model output used: {model_output_path}")
    print(f"Playbook output used: {playbook_output_path}")
    print(f"Runtrace written to: {output_path}")


if __name__ == "__main__":
    main()
