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
        traceback.print_exc()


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
# 4. LLM error handling
# --------------------------------------------------

def test_llm_empty_response():
    from atlas.app import llm

    config = llm.ModelConfig(
        provider="ollama",
        model="test-model",
        demo=False,
    )

    async def fake_complete_once(*args, **kwargs):
        return "   "

    async def run_test():
        with (
            patch.object(
                llm,
                "initialize_llm",
                return_value=config,
            ),
            patch.object(
                llm,
                "_complete_once",
                side_effect=fake_complete_once,
            ),
        ):
            try:
                await llm.complete("Test prompt")
            except llm.LLMError as exc:
                assert "empty response" in str(exc).lower()
                return

            raise AssertionError(
                "An empty provider response was accepted."
            )

    asyncio.run(run_test())
    
def test_llm_auth_error_no_retry():
    from atlas.app import llm
    import httpx

    config = llm.ModelConfig(
        provider="ollama",
        model="test-model",
        demo=False,
    )

    calls = 0

    async def fake_complete_once(*args, **kwargs):
        nonlocal calls
        calls += 1

        request = httpx.Request(
            "POST",
            "http://localhost:11434/api/chat",
        )
        response = httpx.Response(
            401,
            request=request,
        )

        raise httpx.HTTPStatusError(
            "Unauthorized",
            request=request,
            response=response,
        )

    async def run_test():
        nonlocal calls

        with (
            patch.object(
                llm,
                "initialize_llm",
                return_value=config,
            ),
            patch.object(
                llm,
                "_complete_once",
                side_effect=fake_complete_once,
            ),
        ):
            try:
                await llm.complete("Test prompt")
            except llm.LLMAuthenticationError as exc:
                assert "Authentication failed" in str(exc)
            else:
                raise AssertionError(
                    "Authentication failure was not raised."
                )

            assert calls == 1, (
                f"Expected one provider call, got {calls}"
            )

    asyncio.run(run_test())
    
def test_llm_rate_limit_retry_success():
    from atlas.app import llm
    import httpx

    config = llm.ModelConfig(
        provider="ollama",
        model="test-model",
        demo=False,
    )

    calls = 0

    async def fake_complete_once(*args, **kwargs):
        nonlocal calls
        calls += 1

        if calls == 1:
            request = httpx.Request(
                "POST",
                "http://localhost:11434/api/chat",
            )
            response = httpx.Response(
                429,
                request=request,
            )
            raise httpx.HTTPStatusError(
                "Rate limited",
                request=request,
                response=response,
            )

        return "Successful response"

    async def run_test():
        with (
            patch.object(
                llm,
                "initialize_llm",
                return_value=config,
            ),
            patch.object(
                llm,
                "_complete_once",
                side_effect=fake_complete_once,
            ),
            patch.object(
                llm.asyncio,
                "sleep",
            ) as mock_sleep,
            patch.object(
                llm.random,
                "uniform",
                return_value=1.0,
            ),
        ):
            result = await llm.complete("Test prompt")

        assert result == "Successful response"
        assert calls == 2, (
            f"Expected two provider calls, got {calls}"
        )
        mock_sleep.assert_awaited_once()

    asyncio.run(run_test())
    
def test_llm_timeout_retry_exhausted():
    from atlas.app import llm

    config = llm.ModelConfig(
        provider="ollama",
        model="test-model",
        demo=False,
    )

    calls = 0

    async def fake_complete_once(*args, **kwargs):
        nonlocal calls
        calls += 1
        raise asyncio.TimeoutError()

    async def run_test():
        with (
            patch.object(
                llm,
                "initialize_llm",
                return_value=config,
            ),
            patch.object(
                llm,
                "_complete_once",
                side_effect=fake_complete_once,
            ),
            patch.object(llm.asyncio, "sleep") as mock_sleep,
            patch.object(llm.random, "uniform", return_value=1.0),
        ):
            try:
                await llm.complete("Test prompt")
            except llm.LLMError as exc:
                message = str(exc)
                assert "ollama" in message
                assert "3 attempts" in message
                assert "TimeoutError" in message
            else:
                raise AssertionError(
                    "Repeated timeouts did not raise LLMError."
                )

        assert calls == 3, f"Expected 3 calls, got {calls}"
        assert mock_sleep.await_count == 2

    asyncio.run(run_test())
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
# 12. Approval timeout lifecycle
# --------------------------------------------------

async def test_approval_timeout():
    from types import SimpleNamespace
    from unittest.mock import AsyncMock

    from atlas.app.orchestrator import Orchestrator
    from atlas.app.models import TaskStatus

    with tempfile.TemporaryDirectory(prefix="atlas_approval_") as temp:
        orchestrator = Orchestrator()
        orchestrator.audit.path = Path(temp) / "audit.jsonl"

        async def fake_call_agent(task_id, agent, step):
            if agent is orchestrator.planner:
                return SimpleNamespace(
                    status="success",
                    content={
                        "summary": "Test approval timeout",
                        "steps": [
                            {
                                "role": "browser",
                                "title": "Simulated research",
                                "detail": "This step must not execute.",
                            },
                            {
                                "role": "verifier",
                                "title": "Verify",
                                "detail": "Verify the workflow.",
                            },
                        ],
                    },
                    metadata={},
                )

            if agent is orchestrator.safety:
                return SimpleNamespace(
                    status="success",
                    content={
                        "score": 100,
                        "risk_level": "high",
                        "requires_approval": True,
                        "assessment_complete": True,
                        "factors": ["Test high-risk task"],
                    },
                    metadata={"model_error": None},
                )

            raise AssertionError(
                f"Unexpected agent call: {type(agent).__name__}"
            )

        with (
            patch.object(
                orchestrator,
                "_call_agent",
                new=fake_call_agent,
            ),
            patch(
                "atlas.app.orchestrator.episodic_store",
                new=AsyncMock(),
            ),
            patch(
                "atlas.app.orchestrator.working_cleanup",
                new=AsyncMock(),
            ),
        ):
            response = orchestrator.create_task(
                goal="Delete stale production records",
                auto_approve=False,
                approval_timeout=0.1,
            )

            task_id = response["task_id"]

            assert task_id in orchestrator.approval_events

            await orchestrator.background_tasks[task_id]

        task = orchestrator.tasks[task_id]

        assert task.status == TaskStatus.DENIED
        assert task.error == "Task approval timed out."

        assert task.steps
        assert all(
            step.status.value == "pending"
            for step in task.steps
        )

        event_types = {
            event.type
            for event in orchestrator.events[task_id]
        }

        assert "approval_timeout" in event_types
        assert "task_terminated" in event_types
        assert "step_attempt_started" not in event_types

        assert task_id not in orchestrator.approval_events


async def test_step_retries():
    from types import SimpleNamespace
    from unittest.mock import AsyncMock, patch

    from atlas.app.orchestrator import Orchestrator
    from atlas.app.models import PlanStep, StepStatus

    async def run_case(succeed_on_attempt):
        with tempfile.TemporaryDirectory(prefix="atlas_retry_") as temp:
            orchestrator = Orchestrator(max_attempts=2)
            orchestrator.audit.path = Path(temp) / "audit.jsonl"

            task = SimpleNamespace(id="retry-test")
            orchestrator.tasks[task.id] = task
            orchestrator.events[task.id] = []

            step = PlanStep(
                agent="browser",
                title="Test retry",
                description="Test retry behavior",
            )

            calls = 0

            async def fake_call_agent(task_id, agent, current_step):
                nonlocal calls
                calls += 1

                if calls < succeed_on_attempt:
                    return SimpleNamespace(
                        status="error",
                        content={"message": "Intentional test failure"},
                        metadata={},
                        model_dump=lambda **kwargs: {
                            "status": "error",
                            "content": {"message": "Intentional test failure"},
                            "metadata": {},
                        },
                    )

                return SimpleNamespace(
                    status="success",
                    content={"result": "success"},
                    metadata={},
                    model_dump=lambda **kwargs: {
                        "status": "success",
                        "content": {"result": "success"},
                        "metadata": {},
                    },
                )

            with (
                patch.object(
                    orchestrator,
                    "_call_agent",
                    new=fake_call_agent,
                ),
                patch(
                    "atlas.app.orchestrator.working_write",
                    new=AsyncMock(),
                ),
                patch(
                    "atlas.app.orchestrator.asyncio.sleep",
                    new=AsyncMock(),
                ),
            ):
                await orchestrator._run_step(task.id, step)

            return orchestrator, step, calls

    # Case A: first attempt fails, second succeeds.
    orchestrator, step, calls = await run_case(2)

    assert calls == 2
    assert step.status == StepStatus.DONE
    assert step.output["attempt_count"] == 2
    assert len(step.output["attempt_history"]) == 2

    event_types = [
        event.type for event in orchestrator.events["retry-test"]
    ]
    assert event_types.count("step_attempt_failed") == 1
    assert event_types.count("step_retry_scheduled") == 1
    assert "step_completed" in event_types

    # Case B: both attempts fail.
    orchestrator, step, calls = await run_case(3)

    assert calls == 2
    assert step.status == StepStatus.FAILED
    assert step.output["attempt_count"] == 2
    assert len(step.output["attempt_history"]) == 2

    event_types = [
        event.type for event in orchestrator.events["retry-test"]
    ]
    assert event_types.count("step_attempt_failed") == 2
    assert event_types.count("step_retry_scheduled") == 1
    assert "step_failed" in event_types
    assert "step_completed" not in event_types

async def test_verification_rework():
    from types import SimpleNamespace
    from unittest.mock import AsyncMock, patch

    from atlas.app.orchestrator import Orchestrator
    from atlas.app.models import PlanStep, StepStatus

    async def run_case(verifier_results):
        with tempfile.TemporaryDirectory(prefix="atlas_rework_") as temp:
            orchestrator = Orchestrator(max_rework_rounds=1)
            orchestrator.audit.path = Path(temp) / "audit.jsonl"

            task = SimpleNamespace(
                id="rework-test",
                goal="Create a test result",
                steps=[
                    PlanStep(
                        agent="browser",
                        title="Generate result",
                        description="Generate a result",
                    )
                ],
                verification={},
                verified=None,
                workflow_check_passed=None,
                result={},
                error=None,
            )

            orchestrator.tasks[task.id] = task
            orchestrator.events[task.id] = []

            verifier_calls = 0
            execution_calls = 0
            received_instructions = []

            async def fake_call_agent(task_id, agent, step):
                nonlocal verifier_calls, execution_calls

                if agent is orchestrator.verifier:
                    result = verifier_results[verifier_calls]
                    verifier_calls += 1

                    return SimpleNamespace(
                        status="success",
                        content=result,
                        metadata={},
                    )

                execution_calls += 1
                received_instructions.append(step.description)

                return SimpleNamespace(
                    status="success",
                    content={"result": f"execution-{execution_calls}"},
                    metadata={},
                    model_dump=lambda **kwargs: {
                        "status": "success",
                        "content": {"result": f"execution-{execution_calls}"},
                        "metadata": {},
                    },
                )

            with (
                patch.object(
                    orchestrator,
                    "_call_agent",
                    new=fake_call_agent,
                ),
                patch(
                    "atlas.app.orchestrator.working_write",
                    new=AsyncMock(),
                ),
            ):
                # Run the actual verification/rework section.
                # This method-level test uses the same bounded loop
                # through a minimal isolated task context.
                verified = False
                verifier_step = PlanStep(
                    agent="verifier",
                    title="Verify task result",
                    description=task.goal,
                )

                # Execute the original plan step before the first verification.
                await orchestrator._run_step(
                    task.id,
                    task.steps[0],
                )

                assert task.steps[0].status == StepStatus.DONE

                verified = False

                for rework_round in range(
                    orchestrator.max_rework_rounds + 1
                ):
                    verifier_output = await orchestrator._call_agent(
                        task.id,
                        orchestrator.verifier,
                        verifier_step,
                    )

                    verification = verifier_output.content or {}
                    task.verification = verification

                    verification_passed = (
                        verifier_output.status == "success"
                        and verification.get("passed") is True
                    )

                    task.verified = verification_passed
                    task.workflow_check_passed = verification_passed

                    if verification_passed:
                        verified = True
                        break

                    if (
                        verifier_output.status != "success"
                        or rework_round >= orchestrator.max_rework_rounds
                    ):
                        break

                    instructions = verification.get(
                        "notes",
                        "Improve the previous output based on verification feedback.",
                    )

                    for step in task.steps:
                        step.status = StepStatus.PENDING
                        step.output = {}
                        step.error = None

                        await orchestrator._run_step(
                            task.id,
                            step,
                            rework_instructions=instructions,
                        )

                        assert step.status == StepStatus.DONE

                return (
                    task,
                    verified,
                    verifier_calls,
                    execution_calls,
                    received_instructions,
                )

    # Case A: first verification fails, second passes.
    task, verified, verifier_calls, execution_calls, instructions = (
        await run_case([
            {
                "passed": False,
                "notes": "Add missing validation.",
            },
            {
                "passed": True,
                "notes": "Revised output passes.",
            },
        ])
    )

    assert verified is True
    assert task.verified is True
    assert verifier_calls == 2
    assert execution_calls == 2
    assert len(instructions) == 2
    assert "Add missing validation." in instructions[1]
    assert task.verification["passed"] is True

    # Case B: both verifications fail.
    task, verified, verifier_calls, execution_calls, instructions = (
        await run_case([
            {
                "passed": False,
                "notes": "First verification failed.",
            },
            {
                "passed": False,
                "notes": "Final verification failed.",
            },
        ])
    )

    assert verified is False
    assert task.verified is False
    assert verifier_calls == 2
    assert execution_calls == 2
    assert task.verification["notes"] == "Final verification failed."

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

async def test_verification_rework_lifecycle():
    from types import SimpleNamespace
    from unittest.mock import AsyncMock, patch

    from atlas.app.models import Task, TaskStatus
    from atlas.app.orchestrator import Orchestrator

    async def run_case(verifier_results):
        with tempfile.TemporaryDirectory(
            prefix="atlas_rework_lifecycle_"
        ) as temp:
            orchestrator = Orchestrator(max_rework_rounds=1)
            orchestrator.audit.path = Path(temp) / "audit.jsonl"

            task = Task(
                id="rework-lifecycle-test",
                goal="Create a test result",
                context={"auto_approve": False},
            )

            orchestrator.tasks[task.id] = task
            orchestrator.events[task.id] = []
            orchestrator.approval_events[task.id] = asyncio.Event()

            verifier_calls = 0
            browser_calls = 0

            def make_output(status, content, metadata=None):
                output = {
                    "status": status,
                    "content": content,
                    "metadata": metadata or {},
                }

                return SimpleNamespace(
                    status=status,
                    content=content,
                    metadata=metadata or {},
                    model_dump=lambda **kwargs: output,
                )

            async def fake_call_agent(task_id, agent, step):
                nonlocal verifier_calls, browser_calls

                if agent is orchestrator.planner:
                    return make_output(
                        "success",
                        {
                            "summary": "Test lifecycle plan",
                            "steps": [
                                {
                                    "role": "browser",
                                    "title": "Generate result",
                                    "detail": "Generate a test result.",
                                }
                            ],
                        },
                    )

                if agent is orchestrator.safety:
                    return make_output(
                        "success",
                        {
                            "score": 10,
                            "risk_level": "low",
                            "requires_approval": False,
                            "assessment_complete": True,
                            "factors": [],
                        },
                    )

                if agent is orchestrator.browser:
                    browser_calls += 1
                    return make_output(
                        "success",
                        {
                            "result": f"execution-{browser_calls}",
                        },
                    )

                if agent is orchestrator.verifier:
                    result = verifier_results[verifier_calls]
                    verifier_calls += 1
                    return make_output("success", result)

                raise AssertionError(
                    f"Unexpected agent: {type(agent).__name__}"
                )

            with (
                patch.object(
                    orchestrator,
                    "_call_agent",
                    new=fake_call_agent,
                ),
                patch(
                    "atlas.app.orchestrator.episodic_store",
                    new=AsyncMock(),
                ),
                patch(
                    "atlas.app.orchestrator.working_write",
                    new=AsyncMock(),
                ),
                patch(
                    "atlas.app.orchestrator.working_cleanup",
                    new=AsyncMock(),
                ),
            ):
                await orchestrator._run(task.id)

            return (
                orchestrator,
                task,
                verifier_calls,
                browser_calls,
            )

    # Case A: first verification fails, rework passes.
    orchestrator, task, verifier_calls, browser_calls = await run_case(
        [
            {
                "passed": False,
                "notes": "Add missing validation.",
            },
            {
                "passed": True,
                "notes": "Revised output passes.",
            },
        ]
    )

    assert task.status == TaskStatus.COMPLETED
    assert task.verified is True
    assert task.result["verified"] is True
    assert task.result["verification"]["passed"] is True

    assert verifier_calls == 2
    assert browser_calls == 2

    event_types = [
        event.type for event in orchestrator.events[task.id]
    ]

    assert event_types.count("verification_completed") == 2
    assert event_types.count("rework_started") == 1
    assert "verification_failed" not in event_types
    assert "task_terminated" in event_types
    assert task.id not in orchestrator.approval_events

    # Case B: both verification attempts fail.
    orchestrator, task, verifier_calls, browser_calls = await run_case(
        [
            {
                "passed": False,
                "notes": "First verification failed.",
            },
            {
                "passed": False,
                "notes": "Final verification failed.",
            },
        ]
    )

    assert task.status == TaskStatus.FAILED
    assert task.verified is False

    assert task.result["verified"] is False
    assert task.result["verification_failed"] is True
    assert task.result["verification"]["passed"] is False
    assert (
        task.result["verification"]["notes"]
        == "Final verification failed."
    )

    assert verifier_calls == 2
    assert browser_calls == 2
    assert "Final verification failed." in task.error

    event_types = [
        event.type for event in orchestrator.events[task.id]
    ]

    assert event_types.count("verification_completed") == 2
    assert event_types.count("rework_started") == 1
    assert "verification_failed" in event_types
    assert "task_terminated" in event_types
    assert task.id not in orchestrator.approval_events


async def test_planner_fallback_metadata():
    from types import SimpleNamespace
    from unittest.mock import AsyncMock, patch

    from atlas.app.models import Task, TaskStatus
    from atlas.app.orchestrator import Orchestrator

    reason = "LLMAuthenticationError: Invalid API key"

    with tempfile.TemporaryDirectory(
        prefix="atlas_planner_fallback_"
    ) as temp:
        orchestrator = Orchestrator()
        orchestrator.audit.path = Path(temp) / "audit.jsonl"

        task = Task(
            id="planner-fallback-test",
            goal="Research a topic",
            context={"auto_approve": False},
        )

        orchestrator.tasks[task.id] = task
        orchestrator.events[task.id] = []
        orchestrator.approval_events[task.id] = asyncio.Event()

        def make_output(status, content, metadata=None):
            output = {
                "status": status,
                "content": content,
                "metadata": metadata or {},
            }

            return SimpleNamespace(
                status=status,
                content=content,
                metadata=metadata or {},
                model_dump=lambda **kwargs: output,
            )

        # Use the real Planner fallback implementation.
        fallback_output = orchestrator.planner._create_fallback_plan(
            reason
        )

        assert fallback_output.status == "success"
        assert fallback_output.metadata["fallback"] is True
        assert fallback_output.metadata["fallback_reason"] == reason

        async def fake_call_agent(task_id, agent, step):
            if agent is orchestrator.planner:
                return fallback_output

            if agent is orchestrator.safety:
                return make_output(
                    "success",
                    {
                        "score": 10,
                        "risk_level": "low",
                        "requires_approval": False,
                        "assessment_complete": True,
                        "factors": [],
                    },
                )

            if agent is orchestrator.browser:
                return make_output(
                    "success",
                    {
                        "report": "Fallback research result.",
                        "simulated": True,
                    },
                )

            if agent is orchestrator.verifier:
                return make_output(
                    "success",
                    {
                        "passed": True,
                        "notes": "Fallback workflow completed.",
                        "simulated": True,
                        "verification_mode": "demo_rule_based",
                    },
                )

            raise AssertionError(
                f"Unexpected agent: {type(agent).__name__}"
            )

        with (
            patch.object(
                orchestrator,
                "_call_agent",
                new=fake_call_agent,
            ),
            patch(
                "atlas.app.orchestrator.episodic_store",
                new=AsyncMock(),
            ),
            patch(
                "atlas.app.orchestrator.working_write",
                new=AsyncMock(),
            ),
            patch(
                "atlas.app.orchestrator.working_cleanup",
                new=AsyncMock(),
            ),
        ):
            await orchestrator._run(task.id)

        # Task lifecycle must complete.
        assert task.status == TaskStatus.COMPLETED

        # Planner fallback metadata must be preserved.
        assert task.planner_metadata["fallback"] is True
        assert task.planner_metadata["fallback_reason"] == reason

        # Public task snapshot must expose the same metadata.
        snapshot = orchestrator.get(task.id)

        assert snapshot["planner_metadata"]["fallback"] is True
        assert (
            snapshot["planner_metadata"]["fallback_reason"]
            == reason
        )

        # The fallback plan must have executed its Browser step.
        assert task.steps
        assert task.steps[0].status.value == "done"

        # Demo verification must remain distinct from factual verification.
        assert task.workflow_check_passed is True
        assert task.verified is False

        assert task.result["simulated"] is True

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
        ("LLM empty response", test_llm_empty_response),
        ("Demo JSON parsing", test_demo_json),
        ("Agent registry", test_agent_registry),
        ("Planning", test_planning),
        ("Risk assessment", test_risk),
        ("Python tool", lambda: asyncio.run(test_python_tool())),
        ("Memory isolation", lambda: asyncio.run(test_memory())),
        ("Audit log", test_audit),
        ("Step retries", lambda: asyncio.run(test_step_retries())),
        ("LLM authentication no retry", test_llm_auth_error_no_retry),
        ("LLM rate limit retry", test_llm_rate_limit_retry_success),
        ("LLM timeout retry exhausted", test_llm_timeout_retry_exhausted),
        ("Verification rework", lambda: asyncio.run(test_verification_rework())),
        ("Verification rework lifecycle", lambda: asyncio.run(test_verification_rework_lifecycle())),
        ("Planner fallback metadata", lambda: asyncio.run(test_planner_fallback_metadata())),
        ("Orchestration and events", test_orchestration),
        ("Approval timeout lifecycle", lambda: asyncio.run(test_approval_timeout())),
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
