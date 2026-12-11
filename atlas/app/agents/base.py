
"""
Base Agent

Provides a shared interface and prompt context for all agents.
"""

from abc import ABC, abstractmethod
from datetime import date
from typing import Any

from pydantic import BaseModel, Field


class AgentOutput(BaseModel):
    """Standardized output returned by every agent."""

    agent: str
    status: str = "success"
    content: Any = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class BaseAgent(ABC):
    """
    Abstract base class for all Atlas agents.

    Every agent must provide:
    - name
    - role
    - system
    - async run(task, step)
    """

    def __init__(
        self,
        name: str,
        role: str,
        system: str,
    ) -> None:
        if not name.strip():
            raise ValueError("Agent name cannot be empty.")

        if not role.strip():
            raise ValueError("Agent role cannot be empty.")

        if not system.strip():
            raise ValueError("Agent system prompt cannot be empty.")

        self.name = name.strip().lower()
        self.role = role.strip()
        self.system = system.strip()

    def build_context(
        self,
        task: Any,
        step: Any,
    ) -> dict[str, Any]:
        """
        Build shared context for an agent.

        Includes:
        - Current date
        - User goal
        - Current step details
        - Length-bounded working memory
        """

        goal = self._get_value(task, "goal", "")

        step_title = self._get_value(step, "title", "")
        step_detail = self._get_value(step, "detail", "")

        working_memory = self._get_value(
            task,
            "working_memory",
            {},
        )

        memory_text = str(working_memory)

        # Prevent unbounded prompt growth.
        max_memory_chars = 10_000
        if len(memory_text) > max_memory_chars:
            memory_text = (
                memory_text[:max_memory_chars]
                + "\n[Working memory truncated]"
            )

        return {
            "current_date": date.today().isoformat(),
            "goal": str(goal),
            "step_title": str(step_title),
            "step_detail": str(step_detail),
            "working_memory": memory_text,
        }

    @staticmethod
    def _get_value(
        obj: Any,
        key: str,
        default: Any = None,
    ) -> Any:
        """Read a field from either a dictionary or an object."""

        if isinstance(obj, dict):
            return obj.get(key, default)

        return getattr(obj, key, default)

    def build_prompt(
        self,
        task: Any,
        step: Any,
    ) -> str:
        """Build the common user-context section of an agent prompt."""

        context = self.build_context(task, step)

        return f"""
CURRENT DATE:
{context["current_date"]}

USER GOAL:
{context["goal"]}

CURRENT STEP:
{context["step_title"]}

STEP DETAILS:
{context["step_detail"]}

WORKING MEMORY:
{context["working_memory"]}
"""

    @abstractmethod
    async def run(
        self,
        task: Any,
        step: Any,
    ) -> AgentOutput:
        """
        Execute this agent's assigned work.

        Subclasses must implement this method.
        """
        raise NotImplementedError
