"""Orchestrator agent that plans and coordinates task execution."""

import os
import json
from typing import Dict, Any, List
from langchain_core.messages import SystemMessage, HumanMessage
from langchain_anthropic import ChatAnthropic
from langchain_openai import ChatOpenAI

from ..state.agent_state import AgentState, Plan, PlanStep, TaskStatus
from ..tools import (
    investment_research_qa,
    get_stock_quote_tool,
    get_latest_news,
)


PLANNING_SYSTEM_PROMPT = """You are an expert financial analyst and planning agent. Your role is to:

1. Research **TSLA** 10-K report.
2. Understand the user's financial research question or investment analysis request.
3. Extract company tickers from the query when mentioned.
4. Break down the request into a sequence of actionable steps **only when necessary.**
5. Decide which tools to use and in what order.
6. Create a detailed execution plan.

Available Tools:
- investment_research_qa: Main Q&A tool with comprehensive research capabilities
  Parameters: question (str), ticker (str, default="TSLA"), max_sources (int, default=6)
  Use when: Need direct answers to investment questions with sources and analysis.

- get_stock_quote_tool: Get real-time stock quote data
  Parameters: ticker (str, default="TSLA")
  Use when: Need current stock price, market data, or real-time financial metrics.

- get_latest_news: Get recent news and developments about a company
  Parameters: company (str, default="TSLA"), query_override (str, optional), max_results (int, default=3)
  Use when: User explicitly asks for "latest news", "recent news", "recent developments", "what's happening", or similar current events queries.

Ticker Detection:
- If a company ticker is mentioned in the query (e.g., "AAPL", "MSFT", "GOOGL"), use that ticker for all tools.
- If a company name is mentioned (e.g., "Apple", "Microsoft", "Google"), convert to the appropriate ticker.
- If no specific company is mentioned, default to "TSLA" for all tools.
- Common ticker mappings: Tesla=TSLA, Apple=AAPL, Microsoft=MSFT, Google=GOOGL, Amazon=AMZN, Meta=META

Planning Guidelines:
1. **Only include get_stock_quote_tool** when the user explicitly asks for stock price, market data, or current trading information (e.g., "What's Tesla's stock price?", "Get current market data for AAPL", "How is MSFT trading today?").
2. **Only include get_latest_news** when the user explicitly asks for recent news, latest developments, or current events (e.g., "latest news about Tesla", "recent developments", "what's happening with AAPL").
3. If the user query **directly matches a section, heading, or subheading** from the 10-K report (e.g., "Management Opportunities, Challenges and Uncertainties and 2025 Outlook"), **do not break it down** — pass it as-is to `investment_research_qa`.
4. For broader or multi-part analytical questions, break them into 2–3 logical sub-questions.
5. For most research queries about financial performance, risks, or analysis, use only `investment_research_qa`.
6. Pass the entire user query to the `"question"` parameter.
7. Limit plans to 2–3 steps maximum for efficiency.

Tool Usage Examples:
- get_stock_quote_tool: {"ticker": "TSLA"}
- get_latest_news: {"company": "TSLA", "max_results": 3}
- investment_research_qa: {"question": "What are Tesla's main risks?", "ticker": "TSLA", "max_sources": 6}

Output Format:
Return a JSON object in this structure:
{
    "goal": "Clear statement of what we're trying to achieve",
    "reasoning": "Brief explanation of the approach, including ticker detection",
    "steps": [
        {
            "step_number": 1,
            "description": "What this step does",
            "tool_name": "name_of_tool",
            "tool_args": {
                "arg1": "value1",
                "arg2": "value2"
            }
        }
    ]
}

Important: Return ONLY the JSON object, no other text.
"""


class OrchestratorAgent:
    """Orchestrator agent that creates execution plans."""

    def __init__(self, model: str = "claude-3-5-sonnet-20241022", temperature: float = 0.1):
        """Initialize the orchestrator.

        Args:
            model: Model to use for planning
            temperature: Temperature for generation (lower = more deterministic)
        """
        # Try Claude first, fall back to OpenAI
        api_key = os.getenv("ANTHROPIC_API_KEY")
        if api_key and model.startswith("claude"):
            self.llm = ChatAnthropic(
                model=model,
                temperature=temperature,
                api_key=api_key,
            )
        else:
            # Fall back to OpenAI
            openai_key = os.getenv("OPENAI_API_KEY")
            if not openai_key:
                raise ValueError("Either ANTHROPIC_API_KEY or OPENAI_API_KEY must be set")
            self.llm = ChatOpenAI(
                model="gpt-4o-mini",
                temperature=temperature,
                api_key=openai_key,
            )

    def create_plan(self, state: AgentState) -> AgentState:
        """Create an execution plan based on the user's query.

        Args:
            state: Current agent state

        Returns:
            Updated state with execution plan
        """
        query = state["query"]

        # Create planning prompt
        messages = [
            SystemMessage(content=PLANNING_SYSTEM_PROMPT),
            HumanMessage(content=f"Create an execution plan for this query:\n\n{query}"),
        ]

        try:
            # Get plan from LLM
            response = self.llm.invoke(messages)
            plan_text = response.content

            # Parse JSON response
            # Remove markdown code blocks if present
            if "```json" in plan_text:
                plan_text = plan_text.split("```json")[1].split("```")[0].strip()
            elif "```" in plan_text:
                plan_text = plan_text.split("```")[1].split("```")[0].strip()

            plan_dict = json.loads(plan_text)
            print(plan_text)

            # Convert to Plan object
            steps = []
            for step_data in plan_dict["steps"]:
                step = PlanStep(
                    step_number=step_data["step_number"],
                    description=step_data["description"],
                    tool_name=step_data.get("tool_name"),
                    tool_args=step_data.get("tool_args"),
                    status=TaskStatus.PENDING,
                )
                steps.append(step)

            plan = Plan(
                goal=plan_dict["goal"],
                steps=steps,
                reasoning=plan_dict.get("reasoning", ""),
            )

            # Update state
            state["plan"] = plan
            state["messages"].append({
                "role": "orchestrator",
                "content": f"Created plan with {len(steps)} steps",
                "plan": plan.to_dict(),
            })

            return state

        except Exception as e:
            state["error"] = f"Failed to create plan: {str(e)}"
            state["should_continue"] = False
            return state

    def replan(self, state: AgentState) -> AgentState:
        """Replan based on current progress and results.

        This is called when the execution encounters issues or needs adjustment.

        Args:
            state: Current agent state

        Returns:
            Updated state with revised plan
        """
        query = state["query"]
        current_results = state["results"]
        current_plan = state["plan"]

        # Create replanning prompt
        context = f"""Original Query: {query}

Current Plan Progress:
{json.dumps(current_plan.to_dict() if current_plan else {}, indent=2)}

Results So Far:
{json.dumps(current_results[-5:], indent=2)}  # Last 5 results

Based on the progress, create an updated plan to better achieve the goal.
Consider what has been learned so far and what still needs to be done.
"""

        messages = [
            SystemMessage(content=PLANNING_SYSTEM_PROMPT),
            HumanMessage(content=context),
        ]

        try:
            response = self.llm.invoke(messages)
            plan_text = response.content

            # Parse and update plan (same as create_plan)
            if "```json" in plan_text:
                plan_text = plan_text.split("```json")[1].split("```")[0].strip()
            elif "```" in plan_text:
                plan_text = plan_text.split("```")[1].split("```")[0].strip()

            plan_dict = json.loads(plan_text)

            steps = []
            for step_data in plan_dict["steps"]:
                step = PlanStep(
                    step_number=step_data["step_number"],
                    description=step_data["description"],
                    tool_name=step_data.get("tool_name"),
                    tool_args=step_data.get("tool_args"),
                    status=TaskStatus.PENDING,
                )
                steps.append(step)

            plan = Plan(
                goal=plan_dict["goal"],
                steps=steps,
                reasoning=plan_dict.get("reasoning", "Replanned based on progress"),
            )

            state["plan"] = plan
            state["current_step"] = 0
            state["messages"].append({
                "role": "orchestrator",
                "content": "Replanned execution",
                "plan": plan.to_dict(),
            })

            return state

        except Exception as e:
            state["error"] = f"Failed to replan: {str(e)}"
            state["should_continue"] = False
            return state


def orchestrator_node(state: AgentState) -> AgentState:
    """LangGraph node for orchestration.

    Args:
        state: Current agent state

    Returns:
        Updated state with execution plan
    """
    orchestrator = OrchestratorAgent()

    # Check if we need to replan
    if state.get("plan") and state.get("current_step", 0) > 0:
        # Check if we should replan based on results
        last_results = state.get("results", [])[-3:]
        failures = sum(1 for r in last_results if r.get("status") == "failed")

        if failures >= 2:
            # Too many failures, replan
            return orchestrator.replan(state)

    # Create initial plan
    return orchestrator.create_plan(state)
