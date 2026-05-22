from agents import ConversationState, StateGraph, initialize_conversation_graph
from langchain_openai import ChatOpenAI
import os
import dotenv


if __name__ == "__main__":

    # Load environment variables from .env file
    dotenv.load_dotenv()

    # Get OpenRouter API key from environment variable
    api_key = os.environ.get("OPENROUTER_API_KEY")
    if not api_key:
        raise ValueError("Please set the OPENROUTER_API_KEY environment variable in your .env file.")

    # Assign models to agents, these can be the same model or different ones
    free_model = "google/gemma-4-31b-it:free"
    model_args = dict(
        model=free_model,
        openai_api_key=api_key,
        openai_api_base="https://openrouter.ai/api/v1",
        temperature=0
    )
    models = {
        "Polaris": ChatOpenAI(**model_args),
        "Dumbledore": ChatOpenAI(**model_args),
        "DREDD": ChatOpenAI(**model_args),
    }

    # Define the invokable conversation graph, currently has the agents, but none of them have tools, as per the graph submitted in MS2, subject to change
    graph: StateGraph = initialize_conversation_graph(models)

    # conversation state going into the graph, everything is required to be set
    ## Default values of:
    ## - evaluator_retry_count is 0, as no evaluations have been done yet
    ## - metaprompter_directive is empty, as Polaris has not provided any directive yet
    ## - production_evaluation_loop is empty, as no production-evaluation iterations have happened yet
    ## - exit is False, as we have not decided to exit yet
    ## - last_produced_output is internal only, always set to ""

    ## Values provided by orchestrator:
    ## - conversation_history, complete conversation history currently maintained
    ## - original_user_prompt, the original user prompt that caused this agent pipeline to trigger
    ## - contract_info, stored contract info of the currently analyzed contract, which is provided by agent Holmes and stored by orchestrator
    state = {
        "conversation_history": [],
        "original_user_prompt": "Summarize the obligations in this contract.",
        "evaluator_retry_count": 0,
        "metaprompter_directive": "",
        "production_evaluation_loop": [],
        "contract_info": {"section": "Obligations", "text": "The party must deliver goods within 30 days."},
        "exit": False,
        "last_produced_output": ""
    }

    # Run the graph with the initial state
    final_state = graph.invoke(state)
    print("Final conversation state:")
    for k, v in final_state.items():
        print(f"{k}: {v}\n")