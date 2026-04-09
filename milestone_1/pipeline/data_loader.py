"""
data_loader.py
--------------
Responsible for reading the ContractNLI dataset from disk and returning
fully-typed ContractNLIEntry objects.

All I/O is isolated here. Nothing downstream touches raw JSON or files.

Public API
----------
DataLoader.load_entry(raw: dict) -> ContractNLIEntry
DataLoader.load_split(split_file: str) -> list[ContractNLIEntry]
DataLoader.chunk_contract(full_text: str, contract_id: str,
                          max_chunk_chars: int) -> list[ContractChunk]
"""

from __future__ import annotations
import hashlib
import json
from pathlib import Path
from typing import Any

from .types import (
    ContractNLIEntry, ContractChunk, GoldAnnotation, NLILabel
)


class DataLoader:
    """
    Loads and preprocesses ContractNLI dataset entries.

    Parameters
    ----------
    max_chunk_chars : int
        Maximum character length per chunk. Chunks are split on
        sentence boundaries when possible.
    hypothesis_labels : dict[str, str]
        Mapping from dataset hypothesis key → hypothesis_id ("H01"…"H17").
        Loaded from the dataset's `labels` metadata field.
    """

    def __init__(
        self,
        max_chunk_chars: int = 2000,
        hypothesis_labels: dict[str, str] | None = None,
    ):
        self.max_chunk_chars    = max_chunk_chars
        self.hypothesis_labels  = hypothesis_labels or {}

    # ──────────────────────────────────────────────────────────────────────────
    # Primary entry points
    # ──────────────────────────────────────────────────────────────────────────

    def load_entry(self, raw: dict[str, Any]) -> ContractNLIEntry:
        """
        Parse one raw ContractNLI JSON object into a ContractNLIEntry.

        Input
        -----
        raw : dict
            One entry from the ContractNLI JSON file with keys:
              - "id"            : str  — dataset-assigned document id
              - "file_name"     : str  — original filename
              - "text"          : str  — full contract text
              - "spans"         : list[dict] — canonical span objects
                                    { "id": str, "start": int, "end": int, "text": str }
              - "annotation_sets": list[dict]
                  annotation_sets[0]["annotations"] : dict
                      { <hypothesis_key>: {"choice": str, "spans": list[int]} }

        Output
        ------
        ContractNLIEntry
            Fully populated entry ready for the pipeline.

        Notes
        -----
        - Only annotation_sets[0] is used (first annotator, which is the
          gold standard in ContractNLI).
        - Chunks are produced by DataLoader.chunk_contract().
        - The SHA-256 hash is computed over the UTF-8 bytes of full_text.
        """
        raise NotImplementedError

    def load_split(self, split_file: str | Path) -> list[ContractNLIEntry]:
        """
        Load every contract in a dataset split file.

        Input
        -----
        split_file : str | Path
            Path to a ContractNLI JSON split file (e.g. "test.json").
            The file is a JSON object with a "documents" key whose value
            is a list of raw contract entries (same format as load_entry).

        Output
        ------
        list[ContractNLIEntry]
            One entry per document in the split, in file order.
            Length = number of NDAs in the split.

        Notes
        -----
        - Calls load_entry() for each document.
        - Raises FileNotFoundError if split_file does not exist.
        - Raises ValueError if the JSON structure is unexpected.
        """
        raise NotImplementedError

    # ──────────────────────────────────────────────────────────────────────────
    # Chunking
    # ──────────────────────────────────────────────────────────────────────────

    def chunk_contract(
        self,
        full_text: str,
        contract_id: str,
        max_chunk_chars: int | None = None,
    ) -> list[ContractChunk]:
        """
        Split a contract's full text into overlapping fixed-size windows.

        Input
        -----
        full_text : str
            Complete raw text of one NDA.
        contract_id : str
            Used to generate deterministic chunk_ids
            ("contract_id_chunk_NNN").
        max_chunk_chars : int | None
            Override the instance default if provided.

        Output
        ------
        list[ContractChunk]
            Ordered list of chunks covering the entire contract.
            - chunk_id  : "{contract_id}_chunk_{index:03d}"
            - char_start/char_end : absolute offsets into full_text
            - text      : substring full_text[char_start:char_end]
            - Chunks do not overlap by default; add stride < window for
              sliding-window overlap.

        Notes
        -----
        - Chunk boundaries are snapped to the nearest sentence boundary
          (period + whitespace) to avoid mid-sentence splits when possible.
        - The last chunk may be shorter than max_chunk_chars.
        - Empty strings produce an empty list.
        """
        raise NotImplementedError

    # ──────────────────────────────────────────────────────────────────────────
    # Helpers
    # ──────────────────────────────────────────────────────────────────────────

    def _parse_annotations(
        self,
        raw_annotations: dict[str, Any],
        raw_spans: list[dict[str, Any]],
    ) -> list[GoldAnnotation]:
        """
        Convert raw annotation_sets[0]["annotations"] into GoldAnnotation objects.

        Input
        -----
        raw_annotations : dict
            { <hypothesis_key>: {"choice": str, "spans": list[int]} }
            where "choice" ∈ {"Entails", "Contradicts", "NotMentioned"}
            and "spans" is a list of span IDs (integers indexing raw_spans).
        raw_spans : list[dict]
            The document's "spans" list, each entry:
            { "id": int | str, "start": int, "end": int, "text": str }

        Output
        ------
        list[GoldAnnotation]
            One GoldAnnotation per hypothesis key found in raw_annotations.
            hypothesis_id is mapped via self.hypothesis_labels;
            gold_label is normalised to NLILabel.

        Notes
        -----
        - Dataset uses "Entails" → NLILabel.ENTAILED,
                        "Contradicts" → NLILabel.CONTRADICTED,
                        "NotMentioned" → NLILabel.NOT_MENTIONED.
        - evidence_span_ids are stored as strings for schema compatibility.
        - Hypotheses not present in raw_annotations are silently skipped.
        """
        raise NotImplementedError

    def _sha256(self, text: str) -> str:
        """
        Compute SHA-256 hex digest of text encoded as UTF-8.

        Input  : str
        Output : 64-character lowercase hex string
        """
        raise NotImplementedError

    def _snap_to_sentence(self, text: str, pos: int, direction: str = "left") -> int:
        """
        Snap a character offset to the nearest sentence boundary.

        Input
        -----
        text      : full contract text
        pos       : raw offset to snap
        direction : "left"  → find the closest boundary at or before pos
                    "right" → find the closest boundary at or after pos

        Output
        ------
        int : adjusted offset (always within [0, len(text)])

        Notes
        -----
        A sentence boundary is defined as ". " or ".\n" in the text.
        Falls back to pos unchanged if no boundary is found within 200 chars.
        """
        raise NotImplementedError