from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, SystemMessage
from typing import TypedDict
from typing_extensions import Annotated
from langgraph.graph import StateGraph, END
from langgraph.graph.message import add_messages
# from IPython.display import Image, display


POLARIS_SYSTEM_PROMPT = """You are Polaris, a highly competent metaprompter agent.
Your task is to extract the user's underlying purpose and intent from their prompt and provide a clear directive to Dumbledore, the main output agent.
Focus on understanding the user's needs and translating them into actionable instructions for Dumbledore."""

class ConversationState(TypedDict):
    conversation_history: list # Conversation history itself is not managed or maintained here, thus Annotated was not used
    original_user_prompt: str
    evaluator_retry_count: int
    metaprompter_directive: str
    production_evaluation_loop: Annotated[list, add_messages] # Messages produced by Dumbledore that need to be evaluated by DREDD and whole thing is fed back into Dumbledore if not passable
    contract_info: dict # This is the contract information that is fed into Dumbledore as context, this is not managed here, thus Annotated was not used
    exit: bool
    last_produced_output: str

def initialize_conversation_graph(models: dict, evaluator_max_retries: int = 3): # Returns graph that is ready to be called via orchestrator
    # Define Tools
    tools = define_tools()
    # Define Agents
    agents = define_agents(models, evaluator_max_retries=evaluator_max_retries)
    # Bind Tools to Agents
    agents_with_tools = {}
    agents_with_tools["Polaris"] = bind_tools_to_agent(agents["Polaris"], [tool for tool in tools.values() if tool in []])
    agents_with_tools["Dumbledore"] = bind_tools_to_agent(agents["Dumbledore"], [tool for tool in tools.values() if tool in []])
    agents_with_tools["DREDD"] = bind_tools_to_agent(agents["DREDD"], [tool for tool in tools.values() if tool in []])
    # Setup lang-graph or traversal -- Note: History not needed, that is managed by orchestrator

    return define_conversation_flow(agents_with_tools)

def define_tools() -> dict:
    # Define tools for agents to use
    return {}

def define_conversation_flow(agents: dict) -> StateGraph:
    # Define the flow of conversation between agents using a state graph
    graph = StateGraph(ConversationState)
    graph.add_node("Polaris", agents["Polaris"]["agent"].run)
    graph.add_node("Dumbledore", agents["Dumbledore"]["agent"].run)
    graph.add_node("DREDD", agents["DREDD"]["agent"].run)
    graph.set_entry_point("Polaris")
    graph.add_edge("Polaris", "Dumbledore")
    graph.add_edge("Dumbledore", "DREDD")
    graph.add_conditional_edges(
        "DREDD",
        lambda state: END if state["exit"] else "Dumbledore",
    )
    return graph.compile()

def define_agents(models: dict, evaluator_max_retries: int = 3) -> dict:
    # Define agents with their capabilities and roles
    class PolarisAgent:
        """
        Metaprompter agent. Extracts user's purpose and provides Dumbledore with a clear directive.
        """
        def __init__(self, model: ChatOpenAI):
            self.name = "Polaris"
            self.model = model
            self.system_prompt = SystemMessage(content=POLARIS_SYSTEM_PROMPT)
            
        def run(self, conversationState: ConversationState):
            directive = self.model.invoke([
                self.system_prompt,
                HumanMessage(content=conversationState["original_user_prompt"])
            ])
            return {"metaprompter_directive": directive.content}

    class DumbledoreAgent:
        """
        Main output agent. Produces output from Polaris' directive and contract information.
        """
        def __init__(self, model: ChatOpenAI):
            self.name = "Dumbledore"
            self.model = model
            self.contract_context_system = """
                The following is the contract information regarding several legal clauses, extracted by your highly competent colleague agent Holmes.
                You will use this information to produce an output that matches the user's directive, which is provided by your other colleague agent Polaris, who is also highly competent.
            """

        def run(self, conversationState: ConversationState):
            directive = conversationState["metaprompter_directive"]
            contract_info = conversationState["contract_info"]
            if len(conversationState["production_evaluation_loop"]) > 0:
                system_message = SystemMessage(content="Reflect on the previous output and feedback from DREDD, and produce a new output that better matches the directive.\n\n" + self.contract_context_system)
            else:
                system_message = SystemMessage(content=self.contract_context_system)
            response = self.model.invoke([
                *conversationState["production_evaluation_loop"], 
                system_message,
                self.build_contract_context(contract_info), # This is the data from the playbook
                HumanMessage(content=directive)
            ])
            return {
                "production_evaluation_loop": [response],
                "last_produced_output": response.content
            }

        def build_contract_context(self, contract_info):
            return SystemMessage(content=f"Contract Context: {contract_info}")

    class DreddAgent:
        """
        Evaluation agent. Checks if Dumbledore's output matches the user's directive.
        """
        def __init__(self, model: ChatOpenAI, evaluator_max_retries: int):
            self.name = "DREDD"
            self.model = model
            self.evaluator_max_retries = evaluator_max_retries
            self.system_prompt = SystemMessage(content="You are DREDD, an impartial evaluator. Assess if the output from Dumbledore fulfills the user's directive. " \
            "Respond with 'Match' or 'No Match' and a justification if you deem the produced response not a match.")

        def run(self, conversationState: ConversationState):
            evaluation = self.model.invoke([
                self.system_prompt,
                HumanMessage(content=f"User's Directive: {conversationState['metaprompter_directive']}"),
                HumanMessage(content=f"Dumbledore's Output: {conversationState['last_produced_output']}")
            ])
            is_pass = evaluation.content.startswith("Match")
            exit = is_pass or conversationState["evaluator_retry_count"] >= self.evaluator_max_retries
            evaluation_counter = conversationState["evaluator_retry_count"] + 1
            return {
                "production_evaluation_loop": [evaluation],
                "evaluation_result": is_pass,
                "exit": exit,
                "evaluator_retry_count": evaluation_counter
            }

    return {
        "Polaris": PolarisAgent(models["Polaris"]),
        "Dumbledore": DumbledoreAgent(models["Dumbledore"]),
        "DREDD": DreddAgent(models["DREDD"], evaluator_max_retries=evaluator_max_retries),
    }

def bind_tools_to_agent(agent, tools: dict) -> dict:
    # Assign tools to the respective agents based on their roles
    return {"agent": agent, "tools": tools}


def run_polaris(model: ChatOpenAI, user_prompt: str) -> str:
    """Run Polaris as a standalone metaprompter for WALL-E."""
    directive = model.invoke([
        SystemMessage(content=POLARIS_SYSTEM_PROMPT),
        HumanMessage(content=user_prompt),
    ])
    return directive.content


def run_conversation_graph(graph, state: ConversationState) -> ConversationState:
    """Invoke the compiled Polaris -> Dumbledore -> DREDD graph."""
    return graph.invoke(state)

