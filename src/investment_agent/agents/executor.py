"""Executor agent that runs the planned tools."""

from typing import Dict, Callable
from ..state.agent_state import AgentState, TaskStatus
from ..tools import (
    investment_research_qa,
    get_stock_quote_tool,
    get_latest_news,
)


class ExecutorAgent:
    """Executor agent that runs tools according to the plan."""

    def __init__(self):
        """Initialize the executor with available tools."""
        # Map tool names to actual tool functions
        self.tools: Dict[str, Callable] = {
            "investment_research_qa": investment_research_qa,
            "get_stock_quote_tool": get_stock_quote_tool,
            "get_latest_news": get_latest_news,
        }

    def execute_step(self, state: AgentState) -> AgentState:
        """Execute the current step in the plan.

        Args:
            state: Current agent state

        Returns:
            Updated state after executing the step
        """
        plan = state.get("plan")
        if not plan:
            state["error"] = "No plan available for execution"
            state["should_continue"] = False
            return state

        current_step_num = state.get("current_step", 0)

        # Check if we've completed all steps
        if current_step_num >= len(plan.steps):
            state["should_continue"] = False
            return state

        # Get current step
        step = plan.steps[current_step_num]

        # Mark step as in progress
        step.status = TaskStatus.IN_PROGRESS
        state["messages"].append({
            "role": "executor",
            "content": f"Executing step {step.step_number}: {step.description}",
        })

        try:
            # Get the tool
            tool_name = step.tool_name
            if not tool_name:
                raise ValueError(f"No tool specified for step {step.step_number}")

            tool = self.tools.get(tool_name)
            if not tool:
                raise ValueError(f"Tool '{tool_name}' not found")

            # Execute the tool
            tool_args = step.tool_args or {}

            # Tools are wrapped with @tool decorator, so we need to invoke them
            result = tool.invoke(tool_args)

            # Mark step as completed
            step.status = TaskStatus.COMPLETED
            step.result = result

            # Add result to state
            state["results"].append({
                "step_number": step.step_number,
                "tool_name": tool_name,
                "tool_args": tool_args,
                "result": result,
                "status": "success",
            })

            state["messages"].append({
                "role": "executor",
                "content": f"Completed step {step.step_number}",
                "result_preview": result[:200] + "..." if len(result) > 200 else result,
            })

            # Move to next step
            state["current_step"] = current_step_num + 1

        except Exception as e:
            # Mark step as failed
            step.status = TaskStatus.FAILED
            step.error = str(e)

            state["results"].append({
                "step_number": step.step_number,
                "tool_name": step.tool_name,
                "tool_args": step.tool_args,
                "error": str(e),
                "status": "failed",
            })

            state["messages"].append({
                "role": "executor",
                "content": f"Failed step {step.step_number}: {str(e)}",
            })

            # Increment step counter even on failure to avoid infinite loops
            state["current_step"] = current_step_num + 1

        # Increment iteration counter
        state["iteration_count"] = state.get("iteration_count", 0) + 1

        # Check if we should continue
        if state["iteration_count"] >= state.get("max_iterations", 10):
            state["should_continue"] = False
            state["error"] = "Maximum iterations reached"

        return state


def executor_node(state: AgentState) -> AgentState:
    """LangGraph node for tool execution.

    Args:
        state: Current agent state

    Returns:
        Updated state after executing current step
    """
    executor = ExecutorAgent()
    return executor.execute_step(state)


def should_continue(state: AgentState) -> str:
    """Decide whether to continue execution or move to synthesis.

    Args:
        state: Current agent state

    Returns:
        Next node name: "executor", "synthesizer", or "end"
    """
    # Check for errors
    if state.get("error"):
        return "synthesizer"

    # Check iteration limit
    if state.get("iteration_count", 0) >= state.get("max_iterations", 10):
        return "synthesizer"

    # Check if plan is complete
    plan = state.get("plan")
    current_step = state.get("current_step", 0)

    if not plan or current_step >= len(plan.steps):
        return "synthesizer"

    # Check if we should continue
    if not state.get("should_continue", True):
        return "synthesizer"

    # Continue execution
    return "executor"
