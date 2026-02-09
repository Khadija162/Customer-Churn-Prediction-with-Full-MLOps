"""Simple AI agent scaffold for customer-support style tasks.

This module provides a minimal, production-friendly agent pattern with:
- Tool registration
- Prompt construction
- Pluggable LLM backend
- Safe fallback behavior

You can adapt it to churn workflows by adding data-access tools.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional


ToolFn = Callable[[str], str]


@dataclass
class AgentTool:
    """Represents a callable tool the agent can use."""

    name: str
    description: str
    fn: ToolFn


@dataclass
class AgentConfig:
    """Configuration options for the AI agent."""

    name: str = "ChurnOpsAgent"
    system_prompt: str = (
        "You are an AI assistant for customer churn analysis and retention operations. "
        "Be concise, accurate, and action-oriented."
    )
    max_history: int = 8


@dataclass
class SimpleAIAgent:
    """A lightweight tool-augmented AI agent.

    This class intentionally keeps orchestration simple so it can be integrated
    into notebooks, APIs, or job runners.
    """

    llm_call: Callable[[str], str]
    config: AgentConfig = field(default_factory=AgentConfig)
    tools: Dict[str, AgentTool] = field(default_factory=dict)
    history: List[str] = field(default_factory=list)

    def register_tool(self, tool: AgentTool) -> None:
        """Register a tool that the agent can call by name."""
        self.tools[tool.name] = tool

    def _build_prompt(self, user_query: str) -> str:
        tool_block = "\n".join(
            f"- {tool.name}: {tool.description}" for tool in self.tools.values()
        )
        recent_history = "\n".join(self.history[-self.config.max_history :])

        return (
            f"System: {self.config.system_prompt}\n\n"
            f"Available tools:\n{tool_block or '- (no tools registered)'}\n\n"
            "If a tool is needed, answer using this exact format on the first line:\n"
            "TOOL:<tool_name>|INPUT:<text>\n"
            "Otherwise provide a direct final answer.\n\n"
            f"Conversation history:\n{recent_history or '(empty)'}\n\n"
            f"User: {user_query}"
        )

    def _maybe_run_tool(self, model_output: str) -> Optional[str]:
        if not model_output.startswith("TOOL:"):
            return None

        try:
            _, raw = model_output.split("TOOL:", maxsplit=1)
            tool_name, tool_input = raw.split("|INPUT:", maxsplit=1)
            tool_name = tool_name.strip()
            tool_input = tool_input.strip()
        except ValueError:
            return "Tool request parsing failed. Please answer directly."

        tool = self.tools.get(tool_name)
        if tool is None:
            return f"Tool '{tool_name}' is not registered."

        return tool.fn(tool_input)

    def ask(self, user_query: str) -> str:
        """Process a user query and return the agent response."""
        prompt = self._build_prompt(user_query)
        model_output = self.llm_call(prompt)

        tool_result = self._maybe_run_tool(model_output)
        if tool_result is not None:
            followup_prompt = (
                f"System: {self.config.system_prompt}\n"
                f"User question: {user_query}\n"
                f"Tool output: {tool_result}\n"
                "Provide the final user-facing answer now."
            )
            final_answer = self.llm_call(followup_prompt)
        else:
            final_answer = model_output

        self.history.append(f"User: {user_query}")
        self.history.append(f"Agent: {final_answer}")
        return final_answer


# ----------------------------- Example usage ----------------------------- #

def _mock_llm(prompt: str) -> str:
    """Example LLM callback for local testing."""
    if "high-risk customer" in prompt.lower():
        return "TOOL:risk_lookup|INPUT:customer_123"
    return "This customer appears stable based on available context."


def _risk_lookup_tool(customer_id: str) -> str:
    fake_scores = {
        "customer_123": "risk_score=0.91, top_driver=recent_support_escalations",
        "customer_456": "risk_score=0.22, top_driver=active_product_usage",
    }
    return fake_scores.get(customer_id, "risk_score=unknown, top_driver=insufficient_data")


if __name__ == "__main__":
    agent = SimpleAIAgent(llm_call=_mock_llm)
    agent.register_tool(
        AgentTool(
            name="risk_lookup",
            description="Fetch churn risk information for a customer ID.",
            fn=_risk_lookup_tool,
        )
    )

    question = "What should we do for high-risk customer customer_123?"
    print(agent.ask(question))
