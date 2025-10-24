"""LangGraph workflow definition for the Investment Agent."""

from langgraph.graph import StateGraph, END
from .state.agent_state import AgentState, create_initial_state
from .agents.orchestrator import orchestrator_node
from .agents.executor import executor_node, should_continue
from .agents.synthesizer import synthesizer_node


def create_investment_agent_graph() -> StateGraph:
    """Create the LangGraph workflow for the Investment Agent.

    The workflow:
    1. Orchestrator: Creates an execution plan
    2. Executor: Executes tools according to the plan (loops until complete)
    3. Synthesizer: Generates final answer from all results
    4. END: Returns final answer to user

    Returns:
        Compiled StateGraph ready for execution
    """
    # Create the graph
    workflow = StateGraph(AgentState)

    # Add nodes
    workflow.add_node("orchestrator", orchestrator_node)
    workflow.add_node("executor", executor_node)
    workflow.add_node("synthesizer", synthesizer_node)

    # Define edges
    # Start with orchestrator
    workflow.set_entry_point("orchestrator")

    # After orchestrator, go to executor
    workflow.add_edge("orchestrator", "executor")

    # After executor, decide whether to continue executing or synthesize
    workflow.add_conditional_edges(
        "executor",
        should_continue,
        {
            "executor": "executor",  # Loop back to execute next step
            "synthesizer": "synthesizer",  # Move to synthesis
        }
    )

    # After synthesizer, we're done
    workflow.add_edge("synthesizer", END)

    # Compile the graph
    return workflow.compile()


def run_investment_agent(query: str, max_iterations: int = 10) -> dict:
    """Run the investment agent on a query.

    Args:
        query: User's investment research question
        max_iterations: Maximum number of tool executions

    Returns:
        Dictionary containing:
        - final_answer: The synthesized answer
        - messages: Execution trace
        - results: Raw tool results
        - plan: The execution plan used

    Example:
        result = run_investment_agent(
            "What are Tesla's main risk factors according to their latest 10-K?"
        )
        print(result["final_answer"])
    """
    # Create initial state
    initial_state = create_initial_state(query, max_iterations=max_iterations)

    # Create and run graph
    graph = create_investment_agent_graph()
    final_state = graph.invoke(initial_state)

    # Return relevant information
    return {
        "final_answer": final_state.get("final_answer", "No answer generated"),
        "messages": final_state.get("messages", []),
        "results": final_state.get("results", []),
        "plan": final_state.get("plan").to_dict() if final_state.get("plan") else None,
        "error": final_state.get("error"),
    }


async def arun_investment_agent(query: str, max_iterations: int = 10) -> dict:
    """Async version of run_investment_agent.

    Args:
        query: User's investment research question
        max_iterations: Maximum number of tool executions

    Returns:
        Dictionary containing final_answer, messages, results, and plan
    """
    initial_state = create_initial_state(query, max_iterations=max_iterations)
    graph = create_investment_agent_graph()
    final_state = await graph.ainvoke(initial_state)

    return {
        "final_answer": final_state.get("final_answer", "No answer generated"),
        "messages": final_state.get("messages", []),
        "results": final_state.get("results", []),
        "plan": final_state.get("plan").to_dict() if final_state.get("plan") else None,
        "error": final_state.get("error"),
    }
