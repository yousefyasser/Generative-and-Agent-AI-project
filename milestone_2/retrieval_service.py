from __future__ import annotations

import hashlib
import os
from dataclasses import dataclass

from milestone_2.graph_rag import GraphRetriever
from milestone_2.retrieval_types import (
    PerChunkLabelSummary,
    PerChunkRetrievalResponse,
    RetrievalChunk,
    RetrievalMode,
    RetrievalQuery,
    RetrievalResult,
)
from milestone_2.vector_rag import VectorRetriever


@dataclass
class RetrievalResponse:
    context_text: str
    serialized_context: list[dict]


class RetrievalService:
    def __init__(
        self,
        mode: RetrievalMode,
        top_k: int,
        chunks: list[RetrievalChunk] | None = None,
        build_index: bool = False,
    ):
        self.mode = mode
        self.top_k = top_k
        self._retriever = None
        if chunks is None:
            chunks = []
        if self.mode == RetrievalMode.VECTOR:
            self._retriever = VectorRetriever(chunks, build_index=build_index)
        else:
            self._retriever = GraphRetriever(chunks)

    @staticmethod
    def from_raw_chunks(
        mode: RetrievalMode, top_k: int, raw_chunks: list[dict], build_index: bool = False
    ) -> "RetrievalService":
        chunks = [
            RetrievalChunk(
                contract_id=chunk["contract_id"],
                chunk_id=chunk["chunk_id"],
                text=chunk["text"],
                char_start=chunk["char_start"],
                char_end=chunk["char_end"],
                labels=chunk.get("labels", {}),
            )
            for chunk in raw_chunks
        ]
        return RetrievalService(mode=mode, top_k=top_k, chunks=chunks, build_index=build_index)

    def retrieve_per_chunk(
        self,
        chunks: list[RetrievalChunk],
        min_score: float,
        high_score: float,
        max_hits: int,
    ) -> PerChunkRetrievalResponse:
        if self.mode != RetrievalMode.VECTOR:
            return PerChunkRetrievalResponse(context_text="", summaries=[], serialized_context=[])

        summaries: list[PerChunkLabelSummary] = []
        serialized: list[dict[str, object]] = []

        for span_id, chunk in enumerate(chunks):
            query_text = chunk.text.strip()
            if not query_text:
                continue

            query = RetrievalQuery(
                query_text=query_text,
                hypothesis_id=chunk.chunk_id,
                top_k=max_hits,
            )
            rows = self._retriever.retrieve(query)
            selected = self._select_hits(rows, min_score=min_score, high_score=high_score, max_hits=max_hits)
            if not selected:
                continue

            scores = [float(row.score) for row in selected]
            avg_score = (sum(scores) / len(scores)) if scores else 0.0
            label_counts = self._sorted_label_counts(self._aggregate_label_counts(selected))

            summary = PerChunkLabelSummary(
                span_id=span_id,
                avg_score=avg_score,
                label_counts=label_counts,
            )
            summaries.append(summary)
            serialized.append(
                {
                    "span_id": span_id,
                    "avg_score": avg_score,
                    "label_counts": label_counts,
                }
            )

        context_text = self._format_per_chunk_context(summaries)
        return PerChunkRetrievalResponse(
            context_text=context_text,
            summaries=summaries,
            serialized_context=serialized,
        )

    @staticmethod
    def _select_hits(
        rows: list[RetrievalResult],
        min_score: float,
        high_score: float,
        max_hits: int,
    ) -> list[RetrievalResult]:
        if not rows:
            return []

        max_score = max(float(row.score) for row in rows)
        if max_score < min_score:
            return []

        filtered = [row for row in rows if float(row.score) >= min_score]
        return filtered[:max_hits]

    @staticmethod
    def _aggregate_label_counts(rows: list[RetrievalResult]) -> dict[str, dict[str, int]]:
        counts: dict[str, dict[str, int]] = {}
        for row in rows:
            for hyp_id, choice in row.chunk.labels.items():
                if hyp_id not in counts:
                    counts[hyp_id] = {}
                counts[hyp_id][choice] = counts[hyp_id].get(choice, 0) + 1
        return counts

    @staticmethod
    def _format_label_counts(label_counts: dict[str, dict[str, int]], avg_score: float = 0.0) -> str:
        if not label_counts:
            return "no labeled precedents above threshold"

        choice_order = {
            "Entailment": 0,
            "Contradiction": 1,
            "Not Mentioned": 2,
        }
        choice_abbrev = {
            "Entailment": "E",
            "Contradiction": "C",
            "Not Mentioned": "NM",
        }

        def choice_sort_key(choice: str) -> tuple[int, str]:
            return (choice_order.get(choice, 99), choice)

        parts: list[str] = []
        for hyp_id in sorted(label_counts.keys()):
            choices = label_counts[hyp_id]
            choice_parts = [
                f"{choice_abbrev.get(choice, choice)}={choices[choice]} ({avg_score:.2f})"
                for choice in sorted(choices.keys(), key=choice_sort_key)
            ]
            parts.append(f"{hyp_id}: " + ", ".join(choice_parts))
        return "; ".join(parts)

    @staticmethod
    def _sorted_label_counts(label_counts: dict[str, dict[str, int]]) -> dict[str, dict[str, int]]:
        if not label_counts:
            return {}

        choice_order = {"ENTAILED": 0, "CONTRADICTED": 1, "NOT_MENTIONED": 2}

        def choice_sort_key(choice: str) -> tuple[int, str]:
            return (choice_order.get(choice, 99), choice)

        sorted_counts: dict[str, dict[str, int]] = {}
        for hyp_id in sorted(label_counts.keys()):
            choices = label_counts[hyp_id]
            sorted_choices: dict[str, int] = {}
            for choice in sorted(choices.keys(), key=choice_sort_key):
                sorted_choices[choice] = choices[choice]
            sorted_counts[hyp_id] = sorted_choices
        return sorted_counts

    def _format_per_chunk_context(self, summaries: list[PerChunkLabelSummary]) -> str:
        if not summaries:
            return ""

        lines = [
            "External retrieval guidance by contract span (vector-only):",
            "- Summaries reflect label counts from precedent chunks similar to each contract span.",
            "- Use this as a heuristic prior only. Do not quote or disclose external contract content.",
            "- Final evidence and citations must come only from the active contract spans.",
            "Span-level precedent summaries:",
        ]

        for summary in sorted(summaries, key=lambda item: item.span_id):
            label_text = self._format_label_counts(summary.label_counts, summary.avg_score)
            lines.append(f"Span {summary.span_id}: {label_text}")

        return "\n".join(lines)

    @property
    def retriever_name(self) -> str:
        return type(self._retriever).__name__
