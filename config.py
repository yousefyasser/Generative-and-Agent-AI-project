import torch
import os
from dataclasses import dataclass
from transformers import BitsAndBytesConfig

BASE_MODEL_ID = "Qwen/Qwen2.5-3B-Instruct"
ADAPTER_DIR = r"Qwen2.5-3B"


@dataclass
class Milestone2RuntimeConfig:
    retrieval_mode: str = "vector"
    evaluation_split: str = "test"
    retrieval_split: str = "train"
    top_k: int = 5
    per_chunk_min_score: float = 0.5
    per_chunk_high_score: float = 0.8
    per_chunk_max_hits: int = 5

def load_m2_runtime_config_from_env() -> Milestone2RuntimeConfig:
    mode = os.getenv("M2_RETRIEVAL_MODE", "vector").strip().lower()
    if mode not in {"vector", "graph"}:
        raise ValueError(f"Unsupported M2_RETRIEVAL_MODE value: {mode}")
    
    return Milestone2RuntimeConfig(
        retrieval_mode=mode,
    )

def get_quantization_config():
    compute_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    
    quant_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_use_double_quant=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=compute_dtype,
    )
    
    return quant_config, compute_dtype
