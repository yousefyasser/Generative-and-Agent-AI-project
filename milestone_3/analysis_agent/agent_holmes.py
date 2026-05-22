import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import json

from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain_core.tools import tool


from pipeline_runner import NDAPipelineRunner
from retrieval_types import RetrievalMode
from runtime import RuntimeArgs, build_parser, resolve_runtime_args

load_dotenv()

def make_tools(runtime_args: RuntimeArgs):

    @tool(description="Run the NDA hypothesis review pipeline using Graph RAG retrieval.")
    def graph_rag() -> str:
        runner = NDAPipelineRunner(RuntimeArgs(
            contract_id=runtime_args.contract_id,
            build_index=runtime_args.build_index,
            retrieval_mode=RetrievalMode.GRAPH,
            eval_split=runtime_args.eval_split,
            retrieval_split=runtime_args.retrieval_split,
            top_k=runtime_args.top_k,
            user_prompt=runtime_args.user_prompt,
        ))
        result = runner.run()
        return json.dumps(result, indent=2) if isinstance(result, dict) else str(result)


    @tool(description="Run the NDA hypothesis review pipeline using Vector RAG retrieval.")
    def vector_rag() -> str:
        runner = NDAPipelineRunner(RuntimeArgs(
            contract_id=runtime_args.contract_id,
            build_index=runtime_args.build_index,
            retrieval_mode=RetrievalMode.VECTOR,
            eval_split=runtime_args.eval_split,
            retrieval_split=runtime_args.retrieval_split,
            top_k=runtime_args.top_k,
            user_prompt=runtime_args.user_prompt,
        ))
        result = runner.run()
        return json.dumps(result, indent=2) if isinstance(result, dict) else str(result)

    return graph_rag, vector_rag


def print_messages(messages: list, label: str = "") -> None:
    if label:
        print(f"\n=== {label} ===")
    last_human_idx = None
    for idx in range(len(messages) - 1, -1, -1):
        if getattr(messages[idx], "type", None) == "human":
            last_human_idx = idx
            break

    if last_human_idx is None:
        return

    last_human = messages[last_human_idx]
    print(f"\n[USER]: {last_human.content}")

    for m in messages[last_human_idx + 1:]:
        m_type = getattr(m, "type", None)

        if m_type == "ai":
            tool_calls = getattr(m, "tool_calls", None) or []
            for tc in tool_calls:
                tool_name = tc.get("name", "unknown_tool")
                tool_args = tc.get("args", {})
                print(f"\n[TOOL CALL]: {tool_name}")
                print(f"[TOOL ARGS]: {json.dumps(tool_args, ensure_ascii=False)}")

            if getattr(m, "content", None):
                print(f"\n[AI]: {m.content}")

        elif m_type == "tool":
            tool_name = getattr(m, "name", None) or "tool"
            print(f"\n[TOOL OUTPUT - {tool_name}]:")
            print(str(getattr(m, "content", "")))

class AgentHolmes:
    def __init__(self, runtime_args, selected_tool):
        self.model_name = "ollama:qwen2.5:3b"
        self.tools = [selected_tool]
        self.system_prompt = (
            f"You are an NDA clause classification assistant working on contract ID {runtime_args.contract_id}. "
            f"You have one tool: '{selected_tool.name}'. "
            f"Call '{selected_tool.name}' ONLY when the user explicitly asks to review, analyze, classify, or run the NDA pipeline. "
            "When you receive a tool result containing an 'augmented_prompt', classify every hypothesis listed "
            "and output a JSON object with this exact structure:\n"
            '{"nda-XX": {"choice": "<Entailment|Contradiction|Not Mentioned>", "spans": [<list of span indices>]}}\n'
            "Base classification ONLY on the contract spans in the augmented_prompt. "
            "For all other questions, answer conversationally."
        )
        self.agent = create_agent(
            model=self.model_name,
            tools=self.tools,
            system_prompt=self.system_prompt)
    
    def run_agent(self, user_input: str) -> str:
        result = self.agent.invoke({"messages": [{"role": "user", "content": user_input}]})

        print_messages(result["messages"], label="Agent Response")

        return result
    
# def main():
#     parser = build_parser()
#     raw_args = parser.parse_args()
#     runtime_args = resolve_runtime_args(raw_args)

#     graph_rag_tool, vector_rag_tool = make_tools(runtime_args)
#     tool_map = {
#         RetrievalMode.GRAPH: graph_rag_tool,
#         RetrievalMode.VECTOR: vector_rag_tool,
#     }
#     selected_tool = tool_map[runtime_args.retrieval_mode]

#     agent_holmes = AgentHolmes(runtime_args, selected_tool)

#     print(f"[INFO] Mode: {runtime_args.retrieval_mode.value} | Contract ID: {runtime_args.contract_id}")
#     print("[INFO] Type your message and press Enter. Type 'quit' to exit.\n")



#     print(agent_holmes.run_agent("I want to analyze the NDA contract."))

# if __name__ == "__main__":
#     main()