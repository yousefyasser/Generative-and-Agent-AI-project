import json
from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain_core.tools import tool

from milestone_3.pipeline_runner import NDAPipelineRunner
from milestone_3.retrieval_types import RetrievalMode
from milestone_3.runtime import RuntimeArgs, build_parser, resolve_runtime_args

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
        self.runtime_args = runtime_args
        self.selected_tool = selected_tool

    def run_agent(self, user_input: str) -> dict:
        """Directly invoke the RAG tool — no LLM routing needed.

        By the time WALL-E delegates to Holmes the intent to analyze the
        contract has already been established, so we skip the intermediate
        LLM agent and call the pipeline tool immediately.
        """
        print(f"[Holmes] Running {self.selected_tool.name} for contract {self.runtime_args.contract_id} ...")
        tool_output_raw = self.selected_tool.invoke({})
        try:
            tool_output = json.loads(tool_output_raw) if isinstance(tool_output_raw, str) else tool_output_raw
        except (json.JSONDecodeError, TypeError):
            tool_output = tool_output_raw

        # Build a synthetic messages list so downstream code
        # (_extract_tool_payloads / _latest_ai_content) still works.
        from langchain_core.messages import AIMessage, ToolMessage

        tool_call_id = "holmes_direct_call"
        ai_msg = AIMessage(
            content="",
            tool_calls=[{
                "id": tool_call_id,
                "name": self.selected_tool.name,
                "args": {},
            }],
        )
        tool_msg = ToolMessage(
            content=json.dumps(tool_output) if not isinstance(tool_output, str) else tool_output,
            name=self.selected_tool.name,
            tool_call_id=tool_call_id,
        )
        summary_msg = AIMessage(
            content=f"Contract analysis complete for contract {self.runtime_args.contract_id}.",
        )

        messages = [ai_msg, tool_msg, summary_msg]
        print(f"[Holmes] Pipeline finished.")
        return {"messages": messages}
    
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