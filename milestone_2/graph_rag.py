from __future__ import annotations

import re
import time
from collections import Counter, defaultdict

from milestone_2.retrieval_types import (
    RetrievalChunk,
    RetrievalDiagnostics,
    RetrievalMode,
    RetrievalQuery,
    RetrievalResult,
)

TOKEN_RE = re.compile(r"[a-zA-Z0-9_]+")


def _tokenize(text: str) -> list[str]:
    return [t.lower() for t in TOKEN_RE.findall(text)]


class GraphRetriever:
    """Lightweight graph retrieval using token-node to chunk-node connections."""

    def __init__(self, chunks: list[RetrievalChunk], min_token_length: int = 4):
        self._chunks = chunks
        self._chunk_by_id = {c.chunk_id: c for c in chunks}
        self._token_to_chunks: dict[str, set[str]] = defaultdict(set)
        self._diag = RetrievalDiagnostics(mode=RetrievalMode.GRAPH, index_size=0)
        self._min_token_length = min_token_length
        self._build_graph()

    def _build_graph(self) -> None:
        raise NotImplementedError("GraphRetriever._build_graph is not implemented yet.")

    def retrieve(self, query: RetrievalQuery) -> list[RetrievalResult]:
        raise NotImplementedError("GraphRetriever.retrieve is not implemented yet.")

    @property
    def diagnostics(self) -> RetrievalDiagnostics:
        return self._diag
