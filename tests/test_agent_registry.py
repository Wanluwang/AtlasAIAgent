
import pytest

from atlas.app.agents import (
    AgentRegistry,
    BaseAgent,
    create_agent_registry,
)


def test_registry_contains_five_agents():
    registry = create_agent_registry()

    assert len(registry) == 5

    assert registry.list_agents() == [
        "planner",
        "browser",
        "coder",
        "verifier",
        "safety",
    ]


@pytest.mark.parametrize(
    "role",
    ["planner", "browser", "coder", "verifier", "safety"],
)
def test_registry_retrieves_each_agent(role):
    registry = create_agent_registry()

    agent = registry.get(role)

    assert isinstance(agent, BaseAgent)
    assert agent.name == role


def test_registry_rejects_unknown_role():
    registry = create_agent_registry()

    with pytest.raises(ValueError, match="Unknown agent role"):
        registry.get("database")


def test_registry_rejects_duplicate_agent():
    registry = AgentRegistry()

    agent = registry.get("planner") if False else None

    planner = create_agent_registry().get("planner")
    registry.register(planner)

    with pytest.raises(ValueError, match="already registered"):
        registry.register(planner)


def test_registry_supports_case_insensitive_lookup():
    registry = create_agent_registry()

    assert registry.get("PLANNER").name == "planner"
