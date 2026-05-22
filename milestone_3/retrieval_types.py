from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum


class RetrievalMode(str, Enum):
    VECTOR = "vector"
    GRAPH = "graph"


@dataclass
class RetrievalChunk:
    contract_id: str
    chunk_id: str
    text: str
    char_start: int
    char_end: int
    labels: dict[str, str] = field(default_factory=dict)


@dataclass
class RetrievalResult:
    chunk: RetrievalChunk
    score: float
    reason: str = ""


@dataclass
class PerChunkLabelSummary:
    span_id: int
    avg_score: float
    label_counts: dict[str, dict[str, int]] = field(default_factory=dict)


@dataclass
class RetrievalDiagnostics:
    mode: RetrievalMode
    index_size: int
    query_count: int = 0
    avg_latency_ms: float = 0.0
    extra: dict[str, float | int | str] = field(default_factory=dict)


@dataclass
class PerChunkRetrievalResponse:
    context_text: str
    summaries: list[PerChunkLabelSummary]
    serialized_context: list[dict[str, object]]


@dataclass
class RetrievalQuery:
    query_text: str
    hypothesis_id: str
    top_k: int = 5
