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
    ...existing code...
