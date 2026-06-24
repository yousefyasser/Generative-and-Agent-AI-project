import sys
from pathlib import Path

from neo4j import GraphDatabase

_repo_root = Path(__file__).resolve().parents[2]
if str(_repo_root) not in sys.path:
    sys.path.insert(0, str(_repo_root))

import milestone_3  # noqa: F401 — configure imports via milestone_3.__init__

import argparse
import os
from pathlib import Path

import dotenv
from langchain_openai import ChatOpenAI
from langchain_ollama import ChatOllama

from milestone_3.conversation_agents.agents import initialize_conversation_graph
from milestone_3.conversation_agents.orchestrator import (
    OrchestratorConfig,
    run_orchestrator_cli,
)
from milestone_3.retrieval_types import RetrievalMode

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run Agent WALL-E conversation orchestrator.")
    parser.add_argument("--contract-id", type=int, default=1, help="ContractNLI contract ID to analyze.")
    parser.add_argument("--contract-file", default=None, help="Optional uploaded contract text file path.")
    parser.add_argument("--retrieval-mode", choices=["vector", "graph"], default="vector")
    parser.add_argument("--build-index", action="store_true", default=False)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--continue", dest="continue_thread", action="store_true", default=True)
    parser.add_argument("--thread-id", default="nda-agent-thread")
    parser.add_argument(
        "--session-logs-dir",
        default="artifacts/session_logs",
        help="Directory where WALL-E writes MS3-compatible session logs.",
    )
    return parser


if __name__ == "__main__":
    dotenv.load_dotenv()

    args = build_parser().parse_args()

    driver = GraphDatabase.driver(
        os.getenv("NEO4J_URL", "neo4j://127.0.0.1:7687"),
        auth=(os.getenv("NEO4J_USER", "neo4j"), "123456789"),
    )

    api_key = os.environ.get("OPENROUTER_API_KEY")
    if not api_key:
        raise ValueError("Please set the OPENROUTER_API_KEY environment variable in your .env file.")

    model_args = dict(
        model="qwen2.5:3b",
        # openai_api_key=api_key,
        # openai_api_base="https://openrouter.ai/api/v1",
        temperature=0
    )
    
    wall_e_model = ChatOllama(**model_args)

    model_args_conversation = dict(
        model="google/gemma-4-31b-it:free",
        openai_api_key=api_key,
        openai_api_base="https://openrouter.ai/api/v1",
        temperature=0
    )
    models = {
        "Polaris": ChatOllama(**model_args),
        "Dumbledore": ChatOllama(**model_args),
        "DREDD": ChatOllama(**model_args),
    }

    graph = initialize_conversation_graph(models)
    config = OrchestratorConfig(
        contract_id=args.contract_id,
        contract_file=args.contract_file,
        retrieval_mode=RetrievalMode(args.retrieval_mode),
        build_index=args.build_index,
        top_k=args.top_k,
        continue_thread=args.continue_thread,
        thread_id=args.thread_id,
        session_logs_dir=Path(args.session_logs_dir),
    )

    run_orchestrator_cli(
        config=config,
        wall_e_model=wall_e_model,
        polaris_model=models["Polaris"],
        conversation_graph=graph,
        driver=driver,
    )