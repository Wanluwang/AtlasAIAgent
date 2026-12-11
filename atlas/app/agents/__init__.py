
"""
Agent Registry

Central registry for all Atlas agents.
"""

from atlas.app.agents.base import BaseAgent
from atlas.app.agents.browser import BrowserAgent
from atlas.app.agents.coder import CoderAgent
from atlas.app.agents.planner import PlannerAgent
from atlas.app.agents.safety import SafetyAgent
from atlas.app.agents.verifier import VerifierAgent


class AgentRegistry:
    """Register and retrieve agents by role."""

    def __init__(self) -> None:
        self._agents: dict[str, BaseAgent] = {}

    def register(self, agent: BaseAgent) -> None:
        """Register an agent using its name as the role key."""

        role = agent.name.strip().lower()

        if not role:
            raise ValueError("Agent name cannot be empty.")

        if role in self._agents:
            raise ValueError(
                f"Agent '{role}' is already registered."
            )

        self._agents[role] = agent

    def get(self, role: str) -> BaseAgent:
        """Retrieve an agent by role."""

        normalized_role = role.strip().lower()

        if normalized_role not in self._agents:
            available = ", ".join(self._agents.keys()) or "none"

            raise ValueError(
                f"Unknown agent role: '{role}'. "
                f"Available agents: {available}"
            )

        return self._agents[normalized_role]

    def list_agents(self) -> list[str]:
        """Return all registered agent names."""

        return list(self._agents.keys())

    def __contains__(self, role: str) -> bool:
        return role.strip().lower() in self._agents

    def __len__(self) -> int:
        return len(self._agents)


def create_agent_registry() -> AgentRegistry:
    """Create a registry containing all five Atlas agents."""

    registry = AgentRegistry()

    agents = [
        PlannerAgent(),
        BrowserAgent(),
        CoderAgent(),
        VerifierAgent(),
        SafetyAgent(),
    ]

    for agent in agents:
        registry.register(agent)

    return registry


__all__ = [
    "AgentRegistry",
    "create_agent_registry",
    "BaseAgent",
    "PlannerAgent",
    "BrowserAgent",
    "CoderAgent",
    "VerifierAgent",
    "SafetyAgent",
]
