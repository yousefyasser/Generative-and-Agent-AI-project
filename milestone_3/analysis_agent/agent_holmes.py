import json
import uuid
from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.tools import tool

from milestone_3.pipeline_runner import NDAPipelineRunner
from milestone_3.retrieval_types import RetrievalMode
from milestone_3.runtime import RuntimeArgs, build_parser, resolve_runtime_args

load_dotenv()

def make_tools(runtime_args: RuntimeArgs, driver=None):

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
        ), driver=driver)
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

class AgentHolmes:
    def __init__(self, runtime_args: RuntimeArgs, selected_tool):
        self.runtime_args = runtime_args
        self.selected_tool = selected_tool
        self.agent = create_agent(
            model="ollama:qwen2.5:3b",
            tools=[self.selected_tool],
            system_prompt=(
                f"You are an NDA clause classification assistant working on contract ID {self.runtime_args.contract_id}. "
                f"You have one tool: '{self.selected_tool.name}'. "
                f"Call '{self.selected_tool.name}' ONLY when the user explicitly asks to review, analyze, classify, or run the NDA pipeline. "
                "When you receive a tool result containing an 'augmented_prompt', classify every hypothesis listed "
                "and output a JSON object with this exact structure:\n"
                '{"nda-XX": {"choice": "<Entailment|Contradiction|Not Mentioned>", "spans": [<list of span indices>]}}\n'
                "Base classification ONLY on the contract spans in the augmented_prompt. "
                "For all other questions, answer conversationally."
            ),
        )

    def run_agent(self, user_input: str) -> dict:
        print(f"[Holmes] Running {self.selected_tool.name} for contract {self.runtime_args.contract_id} ...")

        # Directly invoke the RAG tool so the contract data is always retrieved,
        # bypassing the small model's unreliable tool-calling decision.
        tool_result = self.selected_tool.invoke({})
        tool_call_id = str(uuid.uuid4())

        # Construct messages that mirror a completed tool call so the LLM
        # receives the contract data and generates the analysis response.
        messages = [
            HumanMessage(content=user_input),
            AIMessage(
                content="",
                tool_calls=[{
                    "id": tool_call_id,
                    "name": self.selected_tool.name,
                    "args": {},
                    "type": "tool_call",
                }],
            ),
            ToolMessage(
                content=tool_result,
                tool_call_id=tool_call_id,
                name=self.selected_tool.name,
            ),
        ]

        result = self.agent.invoke({"messages": messages})

        print(f"[Holmes] Pipeline finished.")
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