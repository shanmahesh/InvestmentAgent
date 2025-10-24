"""Synthesizer agent that generates final answers from collected results."""

import os
import json
from typing import List, Dict, Any
from langchain_core.messages import SystemMessage, HumanMessage
from langchain_anthropic import ChatAnthropic
from langchain_openai import ChatOpenAI

from ..state.agent_state import AgentState


SYNTHESIS_SYSTEM_PROMPT = """You are an expert financial analyst tasked with synthesizing research results into a clear, actionable answer.

Your role:
1. Review all the information gathered from various tools
2. Identify the key findings relevant to the user's question
3. Synthesize the information into a coherent, well-structured response
4. Provide specific data points, numbers, and references where available
5. Highlight important insights, trends, and implications
6. Be objective and balanced in your analysis
7. If the question is not directly investment related provide the summary of the findings

Response Guidelines:
- Start with a direct answer to the user's question
- Organize information logically with clear sections
- Use bullet points for key findings
- Include specific numbers and dates from the documents
- For stock quote data: Present current market information prominently
- For financial research: Cite which filings or documents information came from
- Highlight any limitations or gaps in the available data
- Keep the response concise but comprehensive
- Use professional, clear language

When synthesizing stock quote data:
- Present current price, change, and volume prominently
- Include market cap and trading range information
- Compare with year highs/lows when relevant
- Note the exchange and any important market context

When synthesizing financial document research:
- Cite specific sections and line items from filings
- Include numerical data with proper context
- Reference time periods and comparisons
- Highlight investment implications

If the tools failed to gather sufficient information:
- Explain what information was sought
- Describe what was found (if anything)
- Suggest what additional information would be needed
- Be honest about limitations
"""


class SynthesizerAgent:
    """Synthesizer agent that creates final answers."""

    def __init__(self, model: str = "claude-3-5-sonnet-20241022", temperature: float = 0.3):
        """Initialize the synthesizer.

        Args:
            model: Model to use for synthesis
            temperature: Temperature for generation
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

    def synthesize(self, state: AgentState) -> AgentState:
        """Generate final answer from collected results.

        Args:
            state: Current agent state

        Returns:
            Updated state with final answer
        """
        query = state["query"]
        results = state.get("results", [])
        plan = state.get("plan")
        error = state.get("error")

        # Build context from results
        context_parts = []

        if plan:
            context_parts.append(f"Original Goal: {plan.goal}\n")
            context_parts.append(f"Approach: {plan.reasoning}\n")

        if error:
            context_parts.append(f"Note: Execution encountered an error: {error}\n")

        context_parts.append("\nInformation Gathered:\n")

        for i, result in enumerate(results, 1):
            if result.get("status") == "success":
                context_parts.append(
                    f"\n--- Step {result['step_number']}: {result['tool_name']} ---\n"
                    f"Arguments: {json.dumps(result.get('tool_args', {}), indent=2)}\n"
                    f"Result:\n{result.get('result', 'No result')}\n"
                )
            else:
                context_parts.append(
                    f"\n--- Step {result['step_number']}: {result['tool_name']} (FAILED) ---\n"
                    f"Error: {result.get('error', 'Unknown error')}\n"
                )

        context = "".join(context_parts)

        # Create synthesis prompt
        messages = [
            SystemMessage(content=SYNTHESIS_SYSTEM_PROMPT),
            HumanMessage(content=f"""User's Question:
{query}

{context}

Based on the information gathered above, provide a comprehensive answer to the user's question.
"""),
        ]

        try:
            # Generate final answer
            response = self.llm.invoke(messages)
            final_answer = response.content

            state["final_answer"] = final_answer
            state["should_continue"] = False

            state["messages"].append({
                "role": "synthesizer",
                "content": "Generated final answer",
            })

            return state

        except Exception as e:
            error_msg = f"Failed to synthesize answer: {str(e)}"
            state["error"] = error_msg

            # Create a basic summary of results as fallback
            fallback_answer = self._create_fallback_answer(query, results, error_msg)
            state["final_answer"] = fallback_answer
            state["should_continue"] = False

            return state

    def _create_fallback_answer(
        self,
        query: str,
        results: List[Dict[str, Any]],
        error: str,
    ) -> str:
        """Create a basic answer when synthesis fails.

        Args:
            query: User's query
            results: Collected results
            error: Error message

        Returns:
            Fallback answer
        """
        answer_parts = [
            f"# Analysis Results\n\n",
            f"**Query:** {query}\n\n",
            f"**Note:** Unable to fully synthesize results due to: {error}\n\n",
            f"## Raw Results\n\n",
        ]

        successful_results = [r for r in results if r.get("status") == "success"]

        if successful_results:
            answer_parts.append(f"Successfully gathered {len(successful_results)} pieces of information:\n\n")
            for i, result in enumerate(successful_results, 1):
                answer_parts.append(
                    f"### {i}. {result['tool_name']}\n"
                    f"{result.get('result', 'No result')[:500]}...\n\n"
                )
        else:
            answer_parts.append("No successful results were gathered.\n")

        return "".join(answer_parts)


def synthesizer_node(state: AgentState) -> AgentState:
    """LangGraph node for synthesis.

    Args:
        state: Current agent state

    Returns:
        Updated state with final answer
    """
    synthesizer = SynthesizerAgent()
    return synthesizer.synthesize(state)
