import json
import sqlite3

from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain_core.tools import tool
from langgraph.checkpoint.sqlite import SqliteSaver

from milestone_2.pipeline_runner import NDAPipelineRunner
from milestone_2.retrieval_types import RetrievalMode
from milestone_2.runtime import RuntimeArgs

load_dotenv()

THREAD_ID = "nda-agent-thread"


def make_tools(runtime: RuntimeArgs):

    @tool(description="Run the NDA hypothesis review pipeline using Graph RAG retrieval.")
    def graph_rag() -> str:
        runner = NDAPipelineRunner(RuntimeArgs(
            contract_id=runtime.contract_id,
            build_index=runtime.build_index,
            retrieval_mode=RetrievalMode.GRAPH,
            eval_split=runtime.eval_split,
            retrieval_split=runtime.retrieval_split,
            top_k=runtime.top_k,
            user_prompt=runtime.user_prompt,
        ))
        result = runner.run()
        return json.dumps(result, indent=2) if isinstance(result, dict) else str(result)

    @tool(description="Run the NDA hypothesis review pipeline using Vector RAG retrieval.")
    def vector_rag() -> str:
        runner = NDAPipelineRunner(RuntimeArgs(
            contract_id=runtime.contract_id,
            build_index=runtime.build_index,
            retrieval_mode=RetrievalMode.VECTOR,
            eval_split=runtime.eval_split,
            retrieval_split=runtime.retrieval_split,
            top_k=runtime.top_k,
            user_prompt=runtime.user_prompt,
        ))
        result = runner.run()
        return json.dumps(result, indent=2) if isinstance(result, dict) else str(result)

    return graph_rag, vector_rag


def print_messages(messages: list, label: str = "") -> None:
    if label:
        print(f"\n=== {label} ===")
    for msg in messages:
        if msg.type == "human":
            print(f"\n[USER]: {msg.content}")
            break
    last_tool = next((m for m in reversed(messages) if m.type == "tool"), None)
    if last_tool:
        print(f"\n[TOOL]: {last_tool.content}")
    last_ai = next((m for m in reversed(messages) if m.type == "ai" and m.content), None)
    if last_ai:
        print(f"\n[AI]: {last_ai.content}")


def run_agent(runtime: RuntimeArgs, continue_thread: bool) -> None:
    graph_rag_tool, vector_rag_tool = make_tools(runtime)

    tool_map = {
        RetrievalMode.GRAPH: graph_rag_tool,
        RetrievalMode.VECTOR: vector_rag_tool,
    }
    selected_tool = tool_map[runtime.retrieval_mode]
    user_message = (
        f"Use the {selected_tool.name} tool to perform the NDA hypothesis review "
        f"for contract ID {runtime.contract_id}."
    )

    thread_id = THREAD_ID
    if not continue_thread:
        # Wipe existing checkpoints for this thread so we start fresh
        conn_check = sqlite3.connect("agent_memory.db", check_same_thread=False)
        try:
            conn_check.execute("DELETE FROM checkpoints WHERE thread_id = ?", (thread_id,))
            conn_check.execute("DELETE FROM checkpoint_writes WHERE thread_id = ?", (thread_id,))
            conn_check.commit()
        except Exception:
            pass
        finally:
            conn_check.close()
        print(f"[INFO] Starting new conversation on thread: {thread_id}")
    else:
        print(f"[INFO] Continuing conversation on thread: {thread_id}")
    thread_config = {"configurable": {"thread_id": thread_id}}

    conn = sqlite3.connect("agent_memory.db", check_same_thread=False)
    checkpointer = SqliteSaver(conn)

    agent = create_agent(
        model="ollama:qwen2.5:3b",
        tools=[selected_tool],
        system_prompt=(
            "You are an NDA clause classification assistant. "
            "When given a tool result containing an 'augmented_prompt', you MUST read it carefully and classify every hypothesis listed. "
            "For each clause, output a JSON object with this exact structure:\n"
            '{"nda-XX": {"choice": "<Entailment|Contradiction|Not Mentioned>", "spans": [<list of span indices from the contract that support your decision>]}}\n'
            "Base your decision ONLY on the contract spans provided in the augmented_prompt. "
            "Do not add commentary outside the JSON."
        ),
        checkpointer=checkpointer,
    )

    result = agent.invoke(
        {"messages": [{"role": "user", "content": user_message}]},
        thread_config,
    )

    print_messages(result["messages"], label="Agent Response")


def test_memory(runtime: RuntimeArgs) -> None:
    """Send a recall question on the existing thread to verify persistence."""
    conn = sqlite3.connect("agent_memory.db", check_same_thread=False)
    checkpointer = SqliteSaver(conn)

    agent = create_agent(
        model="ollama:qwen2.5:3b",
        tools=[],
        system_prompt="You are a helpful assistant with access to conversation history.",
        checkpointer=checkpointer,
    )

    question = "What was the first operation you performed in this conversation? Summarise it briefly."
    thread_config = {"configurable": {"thread_id": THREAD_ID}}

    print(f"\n[INFO] Memory test — asking agent to recall on thread: {THREAD_ID}")
    result = agent.invoke(
        {"messages": [{"role": "user", "content": question}]},
        thread_config,
    )
    print_messages(result["messages"], label="Memory Test Response")
