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


def make_tools(runtime: RuntimeArgs, local_history: list):

    @tool(description="Retrieve the full conversation history between the user and the assistant. Call this whenever the user asks about previous messages, earlier responses, what was said before, or anything related to the conversation history.")
    def get_conversation_history() -> str:
        if not local_history:
            return "No conversation history yet."
        return "\n".join(local_history)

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

    return get_conversation_history, graph_rag, vector_rag


def print_messages(messages: list, label: str = "") -> None:
    if label:
        print(f"\n=== {label} ===")
    # Show the last human message (current turn), not the first
    last_human = next((m for m in reversed(messages) if m.type == "human"), None)
    if last_human:
        print(f"\n[USER]: {last_human.content}")
    last_ai = next((m for m in reversed(messages) if m.type == "ai" and m.content), None)
    if last_ai:
        print(f"\n[AI]: {last_ai.content}")


def run_agent(runtime: RuntimeArgs, continue_thread: bool) -> None:
    local_history: list[str] = []

    history_tool, graph_rag_tool, vector_rag_tool = make_tools(runtime, local_history)

    tool_map = {
        RetrievalMode.GRAPH: graph_rag_tool,
        RetrievalMode.VECTOR: vector_rag_tool,
    }
    selected_tool = tool_map[runtime.retrieval_mode]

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
        tools=[history_tool, selected_tool],
        system_prompt=(
            f"You are an NDA clause classification assistant working on contract ID {runtime.contract_id}. "
            f"You have two tools: 'get_conversation_history' and '{selected_tool.name}'. "
            f"Call 'get_conversation_history' whenever the user asks about previous messages, earlier responses, what was said before, or anything about the conversation. "
            f"Call '{selected_tool.name}' ONLY when the user explicitly asks to review, analyze, classify, or run the NDA pipeline. "
            "When you receive a tool result containing an 'augmented_prompt', classify every hypothesis listed "
            "and output a JSON object with this exact structure:\n"
            '{"nda-XX": {"choice": "<Entailment|Contradiction|Not Mentioned>", "spans": [<list of span indices>]}}\n'
            "Base classification ONLY on the contract spans in the augmented_prompt. "
            "For all other questions, answer conversationally."
        ),
        checkpointer=checkpointer,
    )

    print(f"[INFO] Mode: {runtime.retrieval_mode.value} | Contract ID: {runtime.contract_id}")
    print("[INFO] Type your message and press Enter. Type 'quit' to exit.\n")

    if continue_thread:
        prior_state = checkpointer.get(thread_config)
        if prior_state:
            for m in prior_state.get("channel_values", {}).get("messages", []):
                if not hasattr(m, "type"):
                    continue
                if m.type == "human":
                    content = m.content
                    marker = "\n\n[Current message]\n"
                    if marker in content:
                        content = content.split(marker, 1)[1]
                    local_history.append(f"User: {content.strip()}")
                elif m.type == "ai" and m.content:
                    local_history.append(f"Assistant: {m.content.strip()}")

    while True:
        try:
            user_input = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n[INFO] Exiting.")
            break

        if user_input.lower() == "quit":
            print("[INFO] Exiting.")
            break

        if not user_input:
            continue

        result = agent.invoke(
            {"messages": [{"role": "user", "content": user_input}]},
            thread_config,
        )

        local_history.append(f"User: {user_input}")
        last_ai = next((m for m in reversed(result["messages"]) if m.type == "ai" and m.content), None)
        if last_ai:
            local_history.append(f"Assistant: {last_ai.content.strip()}")

        print_messages(result["messages"], label="Agent Response")

