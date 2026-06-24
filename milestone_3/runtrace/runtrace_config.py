"""
runtrace_config.py
------------------
Configuration for Milestone 3 runtrace mapping and evaluation.
"""

from __future__ import annotations

from dataclasses import dataclass

SCHEMA_VERSION = "2.0-ms2"
CONVERSATION_SCHEMA_VERSION = "2.0-ms2-conversation"

DEFAULT_RETRIEVAL_MODE = "vector"
DEFAULT_RETRIEVAL_SPLIT = "train"
DEFAULT_TOP_K = 5

HYPOTHESES_PER_CONTRACT = 17


@dataclass(frozen=True)
class MS1EvaluationBaseline:
    """
    Frozen Milestone 1 evaluation metrics (from evaluation_metrics.csv at commit 5862f4c).
    Do not recompute from runtraces — only MS3 metrics are aggregated at evaluation time.
    """

    label_accuracy: float = 0.461502
    groundedness: float = 0.894309
    quote_integrity_pass_rate: float = 0.05165
    avg_latency_ms: float = 1988.59
    evaluation_timestamp: str = "2026-04-10T20:14:03.852499Z"

    def to_row(self) -> dict[str, str | float]:
        return {
            "milestone": "MS1",
            "label_accuracy": self.label_accuracy,
            "groundedness": self.groundedness,
            "quote_integrity_pass_rate": self.quote_integrity_pass_rate,
            "avg_latency_ms": self.avg_latency_ms,
            "evaluation_timestamp": self.evaluation_timestamp,
        }


MS1_EVALUATION_BASELINE = MS1EvaluationBaseline()
