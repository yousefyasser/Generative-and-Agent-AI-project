from __future__ import annotations

import hashlib
import os
from dataclasses import dataclass

from milestone_2.graph_rag import GraphRetriever
from milestone_2.retrieval_types import RetrievalChunk, RetrievalMode, RetrievalQuery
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
    def _score_band(score: float) -> str:
        if score >= 0.85:
            return "high"
        if score >= 0.65:
            return "medium"
        return "low"

    @staticmethod
    def _masked_ref(contract_id: str, chunk_id: str) -> str:
        digest = hashlib.sha256(f"{contract_id}:{chunk_id}".encode("utf-8")).hexdigest()
        return digest[:12]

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

    def retrieve_for_hypothesis(self, user_prompt: str, hypothesis_id: str, hypothesis_text: str) -> RetrievalResponse:
        query = RetrievalQuery(
            query_text=f"{user_prompt}\nHypothesis: {hypothesis_text}",
            hypothesis_id=hypothesis_id,
            top_k=self.top_k,
        )
        rows = self._retriever.retrieve(query)
        if not rows:
            return RetrievalResponse(context_text="", serialized_context=[])

        top_scores = [float(row.score) for row in rows[: self.top_k]]
        max_score = max(top_scores) if top_scores else 0.0
        avg_score = (sum(top_scores) / len(top_scores)) if top_scores else 0.0

        lines = [
            "External retrieval guidance (sanitized):",
            (
                f"- Retrieved {len(rows)} precedent matches for hypothesis {hypothesis_id} "
                f"(top score={max_score:.4f}, avg score={avg_score:.4f})."
            ),
            "- Use this as a heuristic prior only. Do not quote or disclose external contract content.",
            "- Final evidence and citations must come only from the active contract spans.",
            "Precedents (Anonymized Logic):",
        ]

        serialized = []
        for idx, row in enumerate(rows, start=1):
            masked_ref = self._masked_ref(row.chunk.contract_id, row.chunk.chunk_id)
            band = self._score_band(float(row.score))
            
            # Step 1: Anonymized Logic Snippets
            # Extract the label choice for THIS hypothesis from the retrieved chunk document
            choice = row.chunk.labels.get(hypothesis_id, "UNKNOWN")
            
            precedent_logic = f"{idx}. match_ref={masked_ref} confidence={band} score={row.score:.4f}"
            if choice != "UNKNOWN":
                precedent_logic += f" -> In similar context, this logic was ruled as {choice}."
            
            lines.append(precedent_logic)
            serialized.append(
                {
                    "match_ref": masked_ref,
                    "score": row.score,
                    "confidence_band": band,
                    "reason": row.reason,
                    "hypothesis_id": hypothesis_id,
                    "choice_in_precedent": choice,
                }
            )
            

        return RetrievalResponse(context_text="\n".join(lines), serialized_context=serialized)

    @property
    def retriever_name(self) -> str:
        return type(self._retriever).__name__
