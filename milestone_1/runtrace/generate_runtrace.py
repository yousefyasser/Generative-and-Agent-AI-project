from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime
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


def _ensure_ms1_imports(repo_root: Path) -> None:
    ms1_root = repo_root / "milestone_1"
    if str(ms1_root) not in sys.path:
        sys.path.insert(0, str(ms1_root))


def _build_single_contract_trace(
    repo_root: Path,
    dataset_doc: dict[str, Any],
    model_output: dict[str, Any],
    playbook_rows_for_contract: list[dict[str, Any]],
    playbook: dict[str, Any],
    playbook_bytes: bytes,
) -> dict[str, Any]:
    _ensure_ms1_imports(repo_root)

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

    checks_by_id: dict[str, dict[str, Any]] = {
        check["hypothesis_id"]: check for check in playbook["checks"]
    }
    label_to_status = playbook["global_defaults"]["label_to_status"]
    defaults = playbook["global_defaults"]["label_to_default_decision"]

    playbook_by_hid = {
        str(item.get("hypothesis_id")): item
        for item in playbook_rows_for_contract
        if isinstance(item, dict) and item.get("hypothesis_id")
    }

    model_annotations = model_output.get("annotations")
    if not isinstance(model_annotations, dict) or not model_annotations:
        raise ValueError("model_output must contain a non-empty annotations dict.")

    model_start_values: list[datetime] = []
    model_end_values: list[datetime] = []
    for row in model_annotations.values():
        if not isinstance(row, dict):
            continue
        start_raw = row.get("start_time")
        end_raw = row.get("end_time")
        if start_raw is None or end_raw is None:
            continue
        model_start_values.append(datetime.fromisoformat(str(start_raw)))
        model_end_values.append(datetime.fromisoformat(str(end_raw)))

    if not model_start_values or not model_end_values:
        raise ValueError("Model annotations must include start_time and end_time for latency computation.")

    contract_start_dt = min(model_start_values)
    contract_end_dt = max(model_end_values)
    contract_latency_ms = max(0.0, (contract_end_dt - contract_start_dt).total_seconds() * 1000.0)

    contract_id = f"contractnli_test_{dataset_doc['id']:03d}"
    full_text = dataset_doc["text"]

    chunks: list[ContractChunk] = []
    for i, span in enumerate(dataset_doc["spans"]):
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

    raw_annos = dataset_doc["annotation_sets"][0]["annotations"]
    annotations: list[GoldAnnotation] = []
    hypothesis_results: list[HypothesisResult] = []

    # Builder expects hypothesis-keyed annotations when gold annotations are hypothesis-keyed.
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

    for nda_key, hid in NDA_TO_HID.items():
        check = checks_by_id[hid]
        raw_anno = raw_annos[nda_key]

        gold_label = NLILabel(_normalize_label(raw_anno["choice"]))
        annotations.append(
            GoldAnnotation(
                hypothesis_id=hid,
                gold_label=gold_label,
                evidence_span_ids=[str(span_id) for span_id in raw_anno["spans"]],
            )
        )

        model_row = model_output["annotations"].get(nda_key) or model_output["annotations"].get(hid)
        if model_row is None:
            raise ValueError(f"Missing model output for dataset key: {nda_key}")

        predicted_label = NLILabel(_normalize_label(model_row.get("choice")))
        predicted_spans = model_row.get("spans", [])
        annotation_relevance = float(model_row.get("relevance_score", model_row.get("confidence", 0.92)))

        supporting: list[EvidenceSpan] = []
        counter: list[EvidenceSpan] = []
        if predicted_label in {NLILabel.ENTAILED, NLILabel.CONTRADICTED}:
            target = supporting if predicted_label == NLILabel.ENTAILED else counter
            for span_idx in predicted_spans:
                chunk = chunks[int(span_idx) % len(chunks)]
                target.append(
                    EvidenceSpan(
                        chunk_id=chunk.chunk_id,
                        quote=chunk.text,
                        relevance_score=annotation_relevance,
                        char_start=chunk.char_start,
                        char_end=chunk.char_end,
                    )
                )

        model_start_raw = model_row.get("start_time")
        model_end_raw = model_row.get("end_time")
        if model_start_raw is None or model_end_raw is None:
            raise ValueError(f"Missing start/end timestamp for dataset key: {nda_key}")
        model_start_dt = datetime.fromisoformat(str(model_start_raw))
        model_end_dt = datetime.fromisoformat(str(model_end_raw))
        hypothesis_latency_ms = max(0.0, (model_end_dt - model_start_dt).total_seconds() * 1000.0)

        prediction = NLIPrediction(
            hypothesis_id=hid,
            hypothesis_text=check["hypothesis_text"],
            predicted_label=predicted_label,
            confidence=float(model_row.get("confidence", 0.92)),
            supporting_evidence=supporting,
            counter_evidence=counter,
            latency_ms=hypothesis_latency_ms,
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
                latency_ms=hypothesis_latency_ms,
            )
        )

    contract = ContractNLIEntry(
        contract_id=contract_id,
        source_name=dataset_doc["file_name"],
        full_text=full_text,
        hash_sha256=hashlib.sha256(full_text.encode("utf-8")).hexdigest(),
        chunks=chunks,
        annotations=annotations,
        source_type="pdf" if str(dataset_doc["file_name"]).endswith(".pdf") else "txt",
        language="en",
    )

    result = ContractResult(
        contract_id=contract.contract_id,
        hypothesis_results=hypothesis_results,
        contract_latency_ms=contract_latency_ms,
    )

    builder = RunTraceBuilder(
        run_config=RunConfig(
            run_id=f"run_{hashlib.md5(playbook_bytes).hexdigest()[:8]}",
            base_model="integrated-model",
        ),
        playbook={
            "playbook_id": playbook["playbook_id"],
            "version": str(playbook["version"]),
            "ruleset_hash": hashlib.sha256(playbook_bytes).hexdigest(),
        },
    )

    return builder.build_trace(
        contract,
        result,
        model_output=model_output_for_builder,
        playbook_output=playbook_rows_for_contract,
    )


def generate_runtraces_from_outputs(
    model_outputs: list[dict[str, Any]],
    playbook_results: list[list[dict[str, Any]]],
    dataset_path: str = "contract-nli/contract-nli/test.json",
    playbook_path: str = "artifacts/playbook.yaml",
    output_dir: str = "artifacts/runtraces",
) -> list[str]:
    """
    Build one runtrace per model output/playbook result pair and write JSON files.

    Returns list of absolute output paths.
    """
    repo_root = Path(__file__).resolve().parents[2]
    dataset_abs = repo_root / dataset_path
    playbook_abs = repo_root / playbook_path
    output_abs = repo_root / output_dir
    output_abs.mkdir(parents=True, exist_ok=True)

    if len(model_outputs) != len(playbook_results):
        raise ValueError(
            f"Length mismatch: model_outputs={len(model_outputs)} vs playbook_results={len(playbook_results)}"
        )

    with open(dataset_abs, "r", encoding="utf-8") as f:
        dataset = json.load(f)
    if "documents" not in dataset or not isinstance(dataset["documents"], list):
        raise ValueError("Dataset JSON must contain a 'documents' list.")
    if len(model_outputs) > len(dataset["documents"]):
        raise ValueError("More model outputs provided than dataset documents available.")

    playbook_bytes = playbook_abs.read_bytes()
    playbook = yaml.safe_load(playbook_bytes)

    written_paths: list[str] = []
    for idx, model_out in enumerate(model_outputs):
        if "annotations" not in model_out or not isinstance(model_out["annotations"], dict):
            raise ValueError(f"model_outputs[{idx}] must contain an 'annotations' dict.")

        trace = _build_single_contract_trace(
            repo_root=repo_root,
            dataset_doc=dataset["documents"][idx],
            model_output=model_out,
            playbook_rows_for_contract=playbook_results[idx],
            playbook=playbook,
            playbook_bytes=playbook_bytes,
        )
        out_path = output_abs / f"contract_{idx:03d}_runtrace.json"
        out_path.write_text(json.dumps(trace, indent=2, ensure_ascii=False), encoding="utf-8")
        written_paths.append(str(out_path))

    return written_paths


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Generate runtrace files from JSON artifact files.")
    parser.add_argument("--model-output", default="artifacts/model_output.json")
    parser.add_argument("--playbook-output", default="artifacts/playbook_output.json")
    parser.add_argument("--dataset", default="contract-nli/contract-nli/test.json")
    parser.add_argument("--playbook", default="artifacts/playbook.yaml")
    parser.add_argument("--output-dir", default="artifacts/runtraces")
    return parser


def main() -> None:
    args = _build_parser().parse_args()
    repo_root = Path(__file__).resolve().parents[2]

    with open(repo_root / args.model_output, "r", encoding="utf-8") as f:
        model_output_raw = json.load(f)
    with open(repo_root / args.playbook_output, "r", encoding="utf-8") as f:
        playbook_output_raw = json.load(f)

    # Accept either single-contract payloads or list payloads.
    if isinstance(model_output_raw, dict):
        model_outputs = [model_output_raw]
    elif isinstance(model_output_raw, list):
        model_outputs = model_output_raw
    else:
        raise ValueError("Unsupported model output JSON format.")

    if isinstance(playbook_output_raw, list) and playbook_output_raw and isinstance(playbook_output_raw[0], dict):
        playbook_results = [playbook_output_raw]
    elif isinstance(playbook_output_raw, list):
        playbook_results = playbook_output_raw
    else:
        raise ValueError("Unsupported playbook output JSON format.")

    written = generate_runtraces_from_outputs(
        model_outputs=model_outputs,
        playbook_results=playbook_results,
        dataset_path=args.dataset,
        playbook_path=args.playbook,
        output_dir=args.output_dir,
    )
    print(f"Generated {len(written)} runtrace file(s)")
    for p in written:
        print(p)


if __name__ == "__main__":
    main()
