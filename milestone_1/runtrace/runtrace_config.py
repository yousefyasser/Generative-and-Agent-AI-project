"""
runtrace_config.py
------------------
Configuration dataclasses for RunTrace generation.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class RunConfig:
    """
    Static metadata about the pipeline run.
    Mapped 1-to-1 to the RunTrace "run" object.

    Fields match runtrace_ms1.schema.json -> run -> parameters.
    """

    run_id: str  # UUID or timestamp-based ID (>=8 chars)
    framework: str = "single_model_pipeline"
    base_model: str = ""
    quantization: str = "4bit"
    adapter_method: str = "qlora"
    seed: int = 42
    learning_rate: float | None = None
    batch_size: int | None = None
    gradient_accumulation_steps: int | None = None
    max_steps: int | None = None
    max_seq_length: int | None = None
    temperature: float = 0.0
    deterministic: bool = True
