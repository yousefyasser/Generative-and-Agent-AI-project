"""Load contract text from dataset ID or uploaded file."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path

from data_loader import build_contract_chunks, load_data


@dataclass
class LoadedContract:
    contract_id: str
    source_type: str
    source_name: str
    text: str
    spans: list[list[int]]
    chunks: list[dict]
    hash_sha256: str


def _hash_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def load_contract_from_dataset(contract_id: int, split: str = "test") -> LoadedContract:
    dataset_documents, _ = load_data()
    split_docs = dataset_documents[split]
    doc = next((d for d in split_docs if d["id"] == contract_id), None)
    if doc is None:
        raise ValueError(f"Contract id {contract_id} not found in split '{split}'.")

    chunks = build_contract_chunks(dataset_documents, split_name=split, contract_id=contract_id)
    text = doc["text"]
    return LoadedContract(
        contract_id=f"contractnli_{split}_{contract_id:03d}",
        source_type="pdf",
        source_name=doc.get("file_name") or f"contract_{contract_id}",
        text=text,
        spans=doc["spans"],
        chunks=chunks,
        hash_sha256=_hash_text(text),
    )


def load_contract_from_file(path: str | Path) -> LoadedContract:
    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(f"Contract file not found: {file_path}")

    text = file_path.read_text(encoding="utf-8")
    suffix = file_path.suffix.lower().lstrip(".")
    source_type = suffix if suffix in {"txt", "pdf", "docx"} else "txt"

    # Uploaded contracts are treated as a single span for indexing.
    spans = [[0, len(text)]]
    contract_id = f"upload_{file_path.stem}"
    chunks = [
        {
            "contract_id": contract_id,
            "chunk_id": f"{contract_id}_chunk_000",
            "text": text,
            "char_start": 0,
            "char_end": len(text),
            "labels": {},
            "span_index": 0,
        }
    ]
    return LoadedContract(
        contract_id=contract_id,
        source_type=source_type,
        source_name=file_path.name,
        text=text,
        spans=spans,
        chunks=chunks,
        hash_sha256=_hash_text(text),
    )
