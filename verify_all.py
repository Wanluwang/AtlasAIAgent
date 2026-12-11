#!/usr/bin/env python3
"""
AtlasAIAgent - One-command verification.

All persistent test data is written to temporary directories.
No real LLM provider or external API is required.
"""

from __future__ import annotations

import asyncio
import json
import sys
import tempfile
import traceback
from pathlib import Path
from unittest.mock import patch


ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

PASSED = 0
FAILED = 0


def check(name, fn):
    """Run one synchronous check and report its result."""
    global PASSED, FAILED

    try:
        fn()
        PASSED += 1
        print(f"[PASS] {name}")
    except Exception as exc:
        FAILED += 1
        print(f"[FAIL] {name}: {type(exc).__name__}: {exc}")


def check_async(name, fn):
    """Run one asynchronous check."""
    check(name, lambda: asyncio.run(fn()))


# --------------------------------------------------
# 1. Configuration
# --------------------------------------------------

def test_configuration():
    from atlas.app.config import Settings

    with tempfile.TemporaryDirectory(prefix="atlas_verify_") as temp:
        settings = Settings(
            _env_file=None,
            data_dir=Path(temp) / "data",
        )

        assert settings.data_dir.exists()
        assert settings.llm_provider in {
            "auto", "anthropic", "cerebras",
            "gemini", "groq", "ollama",
        }
        assert settings.llm_timeout > 0


# --------------------------------------------------
# 2. Models
# --------------------------------------------------

def test_models():
    from atlas.app.models import (
        Task,
        PlanStep,
        RiskAssessment,
        Event,
    )

    task = Task(goal="Verify Atlas")
    step = PlanStep(
        title="Run checks",
        description="Run verification checks",
        agent="coder",
    )
    risk = RiskAssessment()
    event = Event(
        task_id=task.id,
        type="verification",
        message="Verification started",
    )

    assert task.goal == "Verify Atlas"
    assert step.agent == "coder"
    assert risk.score == 0
    assert event.task_id == task.id


# --------------------------------------------------
# 3. Provider selection
# --------------------------------------------------

def test_provider_selection():
    from atlas.app import llm

    with (
        patch.object(llm, "_check_ollama", return_value=False),
        patch.object(llm, "_is_provider_configured", return_value=False),
        patch.object(llm.settings, "provider_order", "ollama,groq,gemini"),
    ):
        config = llm._detect_provider_uncached()

    assert config.provider == "demo"
    assert config.demo is True


# --------------------------------------------------
# 4. Demo JSON parsing
# --------------------------------------------------

def test_demo_json():
    from atlas.app.llm import _parse_json_object

    result = _parse_json_object(
        '{"summary": "verification", "ok": true}',
        required_keys={"summary", "ok"},
    )

    assert result["summary"] == "verification"
    assert result["ok"] is True

    try:
        _parse_json_object(
            '{"summary": "missing key"}',
            required_keys={"summary", "steps"},
        )
    except Exception:
        return

    raise AssertionError("Missing required JSON keys were accepted.")


# --------------------------------------------------
# 5. Agent registry
# --------------------------------------------------

def test_agent_registry():
    from atlas.app.agents import create_agent_registry

    registry = create_agent_registry()

    expected = {
        "planner",
        "browser",
        "coder",
        "verifier",
        "safety",
    }

    actual = set(registry.list_agents())

    assert expected.issubset(actual), (
        f"Missing agents: {expected - actual}"
    )
    assert len(registry) >= 5


# --------------------------------------------------
# 6. Planning
# --------------------------------------------------

def test_planning():
    from atlas.app.agents.planner import PlannerAgent

    planner = PlannerAgent()

    plan = {
        "summary": "Implement and verify a small feature.",
        "steps": [
            {
                "role": "coder",
                "title": "Implement feature",
                "detail": "Write the implementation.",
            },
            {
                "role": "coder",
                "title": "Run tests",
                "detail": "Execute the relevant tests.",
            },
            {
                "role": "verifier",
                "title": "Verify results",
                "detail": "Check correctness and completeness.",
            },
        ],
    }

    validated = planner._validate_plan(plan)

    assert len(validated["steps"]) == 3
    assert validated["steps"][-1]["role"] == "verifier"

    invalid_plan = {
        "summary": "Invalid plan",
        "steps": [
            {
                "role": "browser",
                "title": "Research",
                "detail": "Research the topic.",
            },
            {
                "role": "coder",
                "title": "Implement",
                "detail": "Implement the feature.",
            },
        ],
    }

    try:
        planner._validate_plan(invalid_plan)
    except ValueError:
        return

    raise AssertionError("Planner accepted a plan without a verifier.")


# --------------------------------------------------
# 7. Risk assessment
# --------------------------------------------------

def test_risk():
    from atlas.app.risk import (
        assess_rule_risk,
        classify_risk,
        requires_approval,
    )

    assessment = assess_rule_risk(
        "Delete production database",
        [],
    )

    assert assessment.score > 0
    assert classify_risk(assessment.score, 60) in {
        "low", "medium", "high",
    }

    high_risk = assess_rule_risk(
        "DROP TABLE users in production",
        [],
    )

    assert high_risk.score >= 60
    assert requires_approval(high_risk.score, 60)


# --------------------------------------------------
# 8. Python tool
# --------------------------------------------------

async def test_python_tool():
    from atlas.app.tools.code_exec import run_python

    result = await run_python(
        "print(1 + 1)",
        timeout=5,
    )

    assert result["ok"] is True
    assert result["stdout"].strip() == "2"

    rejected = await run_python("", timeout=5)
    assert rejected["ok"] is False


# --------------------------------------------------
# 9. Memory
# --------------------------------------------------

async def test_memory():
    from atlas.app.memory import MemoryManager

    with tempfile.TemporaryDirectory(prefix="atlas_memory_") as temp:
        memory = MemoryManager(
            episodic_file=Path(temp) / "episodic_memory.json"
        )

        stored = await memory.episodic_store(
            goal="Verify memory",
            outcome="success",
            summary="Temporary memory test",
        )

        records = await memory.episodic_recall(limit=5)

        assert stored["goal"] == "Verify memory"
        assert len(records) == 1
        assert records[0]["summary"] == "Temporary memory test"

        assert memory.episodic_file.exists()


# --------------------------------------------------
# 10. Audit
# --------------------------------------------------

def test_audit():
    from atlas.app.audit import AuditLog
    from atlas.app.models import Event

    with tempfile.TemporaryDirectory(prefix="atlas_audit_") as temp:
        audit_path = Path(temp) / "audit.jsonl"
        audit = AuditLog(path=audit_path)

        event = Event(
            task_id="verify-task",
            type="verification",
            message="Audit verification event",
        )

        audit.record(event)

        assert audit_path.exists()

        records = audit.tail(limit=10)
        assert len(records) >= 1


# --------------------------------------------------
# 11. Orchestration and event subscription
# --------------------------------------------------

def test_orchestration():
    from atlas.app.models import Task
    from atlas.app.orchestrator import Orchestrator

    with tempfile.TemporaryDirectory(prefix="atlas_orch_") as temp:
        orchestrator = Orchestrator()

        orchestrator.audit.path = Path(temp) / "audit.jsonl"

        task = Task(goal="Test orchestration events")
        orchestrator.tasks[task.id] = task
        orchestrator.events[task.id] = []

        queue = orchestrator.subscribe(task.id)

        orchestrator._emit(
            task.id,
            "verification",
            "Orchestration event test",
        )

        snapshot = orchestrator.get(task.id)
        event = queue.get_nowait()

        assert snapshot["task_id"] == task.id
        assert len(snapshot["events"]) == 1
        assert event.type == "verification"

        orchestrator.unsubscribe(task.id, queue)

        assert task.id not in orchestrator.subscribers

        assert orchestrator.audit.path.exists()


# --------------------------------------------------
# 12. API and SSE
# --------------------------------------------------

def test_api_sse():
    from fastapi.testclient import TestClient

    from atlas.app import main
    from atlas.app.memory import MemoryManager
    from atlas.app.models import Task, TaskStatus
    from atlas.app import memory as memory_module
    from atlas.app.llm import ModelConfig

    with tempfile.TemporaryDirectory(prefix="atlas_api_") as temp:
        temp_path = Path(temp)

        original_memory = memory_module.memory_manager
        original_shutdown = main.orchestrator._shutdown

        memory_module.memory_manager = MemoryManager(
            episodic_file=temp_path / "episodic_memory.json"
        )

        main.orchestrator.audit.path = temp_path / "api_audit.jsonl"
        main.orchestrator._shutdown = False

        try:
            demo_config = ModelConfig(
                provider="demo",
                model="demo",
                demo=True,
            )

            with patch.object(
                main,
                "initialize_llm",
                return_value=demo_config,
            ):
                with TestClient(main.app) as client:
                    root_response = client.get("/")
                    assert root_response.status_code == 200
                    assert "html" in root_response.text.lower()

                    health_response = client.get("/api/health")
                    assert health_response.status_code == 200

                    # Add a terminal task without scheduling a real agent.
                    task = Task(goal="Verify SSE endpoint")
                    task.status = TaskStatus("completed")

                    main.orchestrator.tasks[task.id] = task
                    main.orchestrator.events[task.id] = []

                    sse_response = client.get(
                        f"/api/tasks/{task.id}/events"
                    )

                    assert sse_response.status_code == 200
                    assert "snapshot" in sse_response.text
                    assert "stream.end" in sse_response.text

        finally:
            memory_module.memory_manager = original_memory
            main.orchestrator._shutdown = original_shutdown


# --------------------------------------------------
# Main
# --------------------------------------------------

def main():
    global PASSED, FAILED

    print("=" * 55)
    print("AtlasAIAgent - Verification")
    print("=" * 55)

    checks = [
        ("Configuration", test_configuration),
        ("Models", test_models),
        ("Provider selection", test_provider_selection),
        ("Demo JSON parsing", test_demo_json),
        ("Agent registry", test_agent_registry),
        ("Planning", test_planning),
        ("Risk assessment", test_risk),
        ("Python tool", lambda: asyncio.run(test_python_tool())),
        ("Memory isolation", lambda: asyncio.run(test_memory())),
        ("Audit log", test_audit),
        ("Orchestration and events", test_orchestration),
        ("API and SSE", test_api_sse),
    ]

    for name, fn in checks:
        check(name, fn)

    print("=" * 55)
    print(f"Passed: {PASSED}")
    print(f"Failed: {FAILED}")
    print("=" * 55)

    if FAILED == 0:
        print("ALL CHECKS PASSED")
        return 0

    print("VERIFICATION FAILED")
    return 1


if __name__ == "__main__":
    sys.exit(main())
