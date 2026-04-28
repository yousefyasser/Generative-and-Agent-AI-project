from __future__ import annotations

import json
import os
import time
from typing import Any
from pinecone import Pinecone
from dotenv import load_dotenv

load_dotenv()

from milestone_2.retrieval_types import (
    RetrievalChunk,
    RetrievalDiagnostics,
    RetrievalMode,
    RetrievalQuery,
    RetrievalResult,
)


class VectorRetriever:
    """Pinecone-backed dense retriever using integrated server-side embeddings and server-side reranking."""

    def __init__(self, chunks: list[RetrievalChunk], build_index: bool = False):
        self._chunks_by_id: dict[str, RetrievalChunk] = {chunk.chunk_id: chunk for chunk in chunks}
        self._diag = RetrievalDiagnostics(mode=RetrievalMode.VECTOR, index_size=0)
        self._pc = None
        self._index = None
        self._namespace = self._resolve_namespace(chunks)
        self._batch_size = int("90")
        self._text_field = "chunk_text"
        self._integrated_model = "llama-text-embed-v2"
        self._rerank_model = "bge-reranker-v2-m3"
        self._init_backend()
        if build_index:
            self._build(chunks)

    @staticmethod
    def _resolve_namespace(chunks: list[RetrievalChunk]) -> str:
        return "contractnli-train"

    def _init_backend(self) -> None:
        api_key = os.getenv("PINECONE_API_KEY")
        if not api_key:
            raise RuntimeError("PINECONE_API_KEY is required for VectorRetriever.")

        index_name = "contractnli-rag"
        cloud = "aws"
        region = "us-east-1"

        self._pc = Pinecone(api_key=api_key)
        if not self._pc.has_index(index_name):
            created = False
            # Preferred signature on recent Pinecone clients.
            try:
                self._pc.create_index_for_model(
                    name=index_name,
                    cloud=cloud,
                    region=region,
                    embed={
                        "model": self._integrated_model,
                        "field_map": {"text": self._text_field},
                    },
                )
                created = True
            except TypeError:
                raise RuntimeError("Failed to create Pinecone integrated embedding index.")

        self._index = self._pc.Index(index_name)

    def _build(self, chunks: list[RetrievalChunk]) -> None:
        if not chunks:
            self._diag.index_size = 0
            return

        records: list[dict[str, Any]] = []
        for chunk in chunks:
            records.append(
                {
                    "_id": chunk.chunk_id,
                    self._text_field: chunk.text,
                    "contract_id": chunk.contract_id,
                    "chunk_id": chunk.chunk_id,
                    "char_start": chunk.char_start,
                    "char_end": chunk.char_end,
                    "labels": json.dumps(chunk.labels),
                }
            )

        for start in range(0, len(records), self._batch_size):
            batch = records[start : start + self._batch_size]
            self._index.upsert_records(self._namespace, batch)

        self._diag.index_size = len(chunks)

    def retrieve(self, query: RetrievalQuery) -> list[RetrievalResult]:
        started = time.perf_counter()

        # Step 3 Upgrade: Fetch more candidates (e.g., top_k * 4) then rerank
        initial_top_k = query.top_k * 4
        fields = ["contract_id", "chunk_id", "char_start", "char_end", "labels", self._text_field]

        raw = self._index.search(
            namespace=self._namespace,
            query={"inputs": {"text": query.query_text}, "top_k": initial_top_k},
            fields=fields,
        )
    
        hits = self._extract_hits(raw)
        if not hits:
            return []

        # Prepare for Step 3: Server-side reranking
        documents_to_rerank = []
        for idx, hit in enumerate(hits):
            if isinstance(hit, dict):
                metadata = hit.get("fields") or hit.get("metadata") or {}
            else:
                metadata = getattr(hit, "fields", None) or getattr(hit, "metadata", None) or {}
            
            chunk_text = metadata.get(self._text_field, "")
            documents_to_rerank.append({"id": str(idx), "text": chunk_text})

        try:
            rerank_response = self._pc.inference.rerank(
                model=self._rerank_model,
                query=query.query_text,
                documents=documents_to_rerank,
                top_n=query.top_k,
                return_documents=False
            )
            reranked_hits = getattr(rerank_response, "data", [])
        except Exception as e:
            print(f"Warning: Pinecone reranking failed: {e}. Falling back to vector search order.")
            reranked_hits = [{"index": i, "score": 0.0} for i in range(min(len(hits), query.top_k))]

        scored: list[RetrievalResult] = []
        for r_hit in reranked_hits:
            # Use index to map back to original hits
            hit_idx = r_hit.get("index") if isinstance(r_hit, dict) else getattr(r_hit, "index", None)
            if hit_idx is None or hit_idx >= len(hits):
                continue
            
            orig_hit = hits[hit_idx]
            if isinstance(orig_hit, dict):
                match_id = str(orig_hit.get("_id") or orig_hit.get("id") or "")
                metadata = orig_hit.get("fields") or orig_hit.get("metadata") or {}
            else:
                match_id = str(getattr(orig_hit, "_id", "") or getattr(orig_hit, "id", ""))
                metadata = getattr(orig_hit, "fields", None) or getattr(orig_hit, "metadata", None) or {}

            score = r_hit.get("score") if isinstance(r_hit, dict) else getattr(r_hit, "score", 0.0)

            labels_raw = metadata.get("labels", "{}")
            try:
                labels = json.loads(labels_raw)
            except (json.JSONDecodeError, TypeError):
                labels = {}

            chunk = RetrievalChunk(
                contract_id=str(metadata.get("contract_id", "unknown")),
                chunk_id=str(metadata.get("chunk_id", match_id)),
                text=metadata.get(self._text_field, ""),
                char_start=int(metadata.get("char_start", 0)),
                char_end=int(metadata.get("char_end", 0)),
                labels=labels,
            )

            scored.append(RetrievalResult(chunk=chunk, score=float(score), reason="pinecone_rerank"))

        elapsed_ms = (time.perf_counter() - started) * 1000.0

        self._diag.query_count += 1
        n = self._diag.query_count
        self._diag.avg_latency_ms = ((self._diag.avg_latency_ms * (n - 1)) + elapsed_ms) / n

        return scored

    @staticmethod
    def _extract_hits(raw: Any) -> list[Any]:
        if isinstance(raw, dict):
            if "result" in raw and isinstance(raw["result"], dict):
                return list(raw["result"].get("hits", []))
            return list(raw.get("hits", []))

        result_obj = getattr(raw, "result", None)
        if result_obj is not None:
            return list(getattr(result_obj, "hits", []) or [])

        return list(getattr(raw, "hits", []) or [])

    @property
    def diagnostics(self) -> RetrievalDiagnostics:
        return self._diag
