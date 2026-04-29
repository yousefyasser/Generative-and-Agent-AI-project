from __future__ import annotations

import argparse
from dataclasses import dataclass

from config import load_m2_runtime_config_from_env
from milestone_2.retrieval_types import RetrievalMode


@dataclass
class RuntimeArgs:
    contract_id: int
    build_index: bool
    retrieval_mode: RetrievalMode
    eval_split: str
    retrieval_split: str
    top_k: int
    per_chunk_min_score: float
    per_chunk_high_score: float
    per_chunk_max_hits: int
    user_prompt: str
    test_memory: bool = False

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Milestone 1/2 NDA pipeline entrypoint")
    parser.add_argument("--user-prompt", default="Perform NDA hypothesis review.")
    parser.add_argument("--contract-id", default=1, type=int, help="Specific contract ID to process.")
    parser.add_argument("--build-index", action="store_true", default=False, help="Whether to build/upsert the retrieval index")
    parser.add_argument("--retrieval-mode", choices=["none", "vector", "graph"], default=None)
    parser.add_argument("--top-k", type=int, default=None, help="Top-k retrieval chunks")
    parser.add_argument("--continue", dest="continue_thread", action="store_true", default=False, help="Continue from the previous conversation history stored in the DB.")
    parser.add_argument("--test-memory", dest="test_memory", action="store_true", default=False, help="Ask the agent to recall the first operation it performed (memory test).")
    return parser


def resolve_runtime_args(raw_args: argparse.Namespace) -> RuntimeArgs:
    env_cfg = load_m2_runtime_config_from_env()
    chosen_mode = raw_args.retrieval_mode if raw_args.retrieval_mode else env_cfg.retrieval_mode

    return RuntimeArgs(
        contract_id=raw_args.contract_id,
        build_index=raw_args.build_index,
        retrieval_mode=RetrievalMode(chosen_mode),
        eval_split=env_cfg.evaluation_split,
        retrieval_split=env_cfg.retrieval_split,
        top_k=int(raw_args.top_k) if raw_args.top_k else int(env_cfg.top_k),
        per_chunk_min_score=env_cfg.per_chunk_min_score,
        per_chunk_high_score=env_cfg.per_chunk_high_score,
        per_chunk_max_hits=env_cfg.per_chunk_max_hits,
        user_prompt=raw_args.user_prompt,
        test_memory=raw_args.test_memory,
    )
