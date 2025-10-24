"""State definitions for the Investment Agent workflow."""

from typing import TypedDict, Annotated, List, Dict, Any, Optional
from dataclasses import dataclass
from enum import Enum
import operator


class TaskStatus(str, Enum):
    """Status of a plan step."""
    PENDING = "pending"
    IN_PROGRESS = "in_progress"
    COMPLETED = "completed"
    FAILED = "failed"


@dataclass
class PlanStep:
    """A single step in the execution plan."""
    step_number: int
    description: str
    tool_name: Optional[str]
    tool_args: Optional[Dict[str, Any]]
    status: TaskStatus = TaskStatus.PENDING
    result: Optional[str] = None
    error: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            "step_number": self.step_number,
            "description": self.description,
            "tool_name": self.tool_name,
            "tool_args": self.tool_args,
            "status": self.status.value,
            "result": self.result,
            "error": self.error,
        }


@dataclass
class Plan:
    """Execution plan created by the orchestrator."""
    goal: str
    steps: List[PlanStep]
    reasoning: str

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            "goal": self.goal,
            "steps": [step.to_dict() for step in self.steps],
            "reasoning": self.reasoning,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "Plan":
        """Create Plan from dictionary."""
        steps = [
            PlanStep(
                step_number=s["step_number"],
                description=s["description"],
                tool_name=s.get("tool_name"),
                tool_args=s.get("tool_args"),
                status=TaskStatus(s.get("status", "pending")),
                result=s.get("result"),
                error=s.get("error"),
            )
            for s in data["steps"]
        ]
        return cls(
            goal=data["goal"],
            steps=steps,
            reasoning=data["reasoning"],
        )


class AgentState(TypedDict):
    """State for the Investment Agent workflow.

    This state is passed between nodes in the LangGraph workflow.
    """
    # User's original query
    query: str

    # Execution plan created by orchestrator
    plan: Optional[Plan]

    # Current step being executed
    current_step: int

    # Messages exchanged during execution
    messages: Annotated[List[Dict[str, Any]], operator.add]

    # Results collected from tool executions
    results: Annotated[List[Dict[str, Any]], operator.add]

    # Final answer to return to user
    final_answer: Optional[str]

    # Error information if any
    error: Optional[str]

    # Iteration counter to prevent infinite loops
    iteration_count: int

    # Maximum iterations allowed
    max_iterations: int

    # Whether the agent should continue or stop
    should_continue: bool

    # Additional context or metadata
    context: Dict[str, Any]


def create_initial_state(query: str, max_iterations: int = 10) -> AgentState:
    """Create initial agent state.

    Args:
        query: User's query
        max_iterations: Maximum number of iterations

    Returns:
        Initial AgentState
    """
    return AgentState(
        query=query,
        plan=None,
        current_step=0,
        messages=[],
        results=[],
        final_answer=None,
        error=None,
        iteration_count=0,
        max_iterations=max_iterations,
        should_continue=True,
        context={},
    )
