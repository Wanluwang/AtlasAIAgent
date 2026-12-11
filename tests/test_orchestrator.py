
import asyncio

import pytest
from atlas.app.audit import AuditLog
from atlas.app.models import Task
from atlas.app.orchestrator import Orchestrator
from atlas.app.models import TaskStatus
from unittest.mock import AsyncMock

from atlas.app import orchestrator as orchestrator_module


def test_create_task_returns_immediately(monkeypatch):
    orchestrator = Orchestrator()

    async def fake_run(task_id):
        await asyncio.sleep(0.01)
        orchestrator.tasks[task_id].status = TaskStatus.COMPLETED

    monkeypatch.setattr(orchestrator, "_run", fake_run)

    async def scenario():
        result = orchestrator.create_task("Test task")

        assert result["task_id"]
        assert result["status"] == "queued"

        await orchestrator.background_tasks[result["task_id"]]

        task = orchestrator.get(result["task_id"])
        assert task["status"] == "completed"

    asyncio.run(scenario())


from atlas.app.agents.base import AgentOutput
from atlas.app.models import PlanStep, StepStatus



from atlas.app.agents.base import AgentOutput
from atlas.app.models import Event, PlanStep, StepStatus, Task


@pytest.mark.asyncio
async def test_run_step_retries_and_succeeds(monkeypatch):
    orchestrator = Orchestrator(max_attempts=2)

    # Create a task directly without starting background execution.
    task = Task(goal="Retry test")
    task_id = task.id

    orchestrator.tasks[task_id] = task
    orchestrator.events[task_id] = []

    step = PlanStep(
        title="Test browser step",
        description="Test retry behavior",
        agent="browser",
    )

    task.steps = [step]

    attempts = 0

    async def fake_run(task, step):
        nonlocal attempts
        attempts += 1

        if attempts == 1:
            return AgentOutput(
                agent="browser",
                status="error",
                content={"error": "Temporary failure"},
            )

        return AgentOutput(
            agent="browser",
            status="success",
            content={"report": "Success"},
        )

    monkeypatch.setattr(
        orchestrator.browser,
        "run",
        fake_run,
    )

    await orchestrator._run_step(task_id, step)

    assert attempts == 2
    assert step.status == StepStatus.DONE
    assert step.output["attempt_count"] == 2
    assert len(step.output["attempt_history"]) == 2
    
@pytest.mark.asyncio
async def test_run_step_fails_after_max_attempts():
    orchestrator = Orchestrator(max_attempts=2)

    task = Task(goal="Retry exhaustion test")
    task_id = task.id
    orchestrator.tasks[task_id] = task
    orchestrator.events[task_id] = []

    step = PlanStep(
        id="step-1",
        title="Browser step",
        description="Test repeated failures",
        agent="browser",
    )

    calls = 0

    async def fake_run(task, step):
        nonlocal calls
        calls += 1
        return AgentOutput(
            agent="browser",
            status="error",
            content={"error": "Simulated failure"},
        )

    orchestrator.browser.run = fake_run

    await orchestrator._run_step(task_id, step)

    assert calls == 2
    assert step.status == StepStatus.FAILED
    assert step.output["attempt_count"] == 2
    assert len(step.output["attempt_history"]) == 2
    
@pytest.mark.asyncio
async def test_concurrent_tasks_are_isolated():
    orchestrator = Orchestrator()

    task1 = Task(goal="Task A")
    task2 = Task(goal="Task B")

    orchestrator.tasks[task1.id] = task1
    orchestrator.tasks[task2.id] = task2

    orchestrator.events[task1.id] = []
    orchestrator.events[task2.id] = []

    orchestrator._emit(task1.id, "test_event", "Event for A")

    assert len(orchestrator.events[task1.id]) == 1
    assert len(orchestrator.events[task2.id]) == 0

    orchestrator._set_status(task1.id, TaskStatus.RUNNING)

    assert orchestrator.tasks[task1.id].status == TaskStatus.RUNNING
    assert orchestrator.tasks[task2.id].status == TaskStatus.QUEUED
    
@pytest.mark.asyncio
async def test_background_task_exception_is_handled():
    orchestrator = Orchestrator()

    task = Task(goal="Background exception test")
    task_id = task.id

    orchestrator.tasks[task_id] = task
    orchestrator.events[task_id] = []

    async def failing_run(task_id):
        raise RuntimeError("Simulated background failure")

    background_task = asyncio.create_task(failing_run(task_id))
    background_task.add_done_callback(orchestrator._on_task_done)

    await asyncio.sleep(0)

    assert background_task.done()
    assert background_task.exception() is not None
    assert "Simulated background failure" in str(
        background_task.exception()
    )
    
@pytest.mark.asyncio
async def test_run_cleans_working_memory_after_failure(monkeypatch):
    orchestrator = Orchestrator()

    task = Task(goal="Cleanup test")
    task_id = task.id

    orchestrator.tasks[task_id] = task
    orchestrator.events[task_id] = []

    cleanup = AsyncMock()

    monkeypatch.setattr(
        orchestrator_module,
        "working_cleanup",
        cleanup,
    )

    async def failing_call_agent(task_id, agent, step):
        raise RuntimeError("Simulated planning failure")

    monkeypatch.setattr(
        orchestrator,
        "_call_agent",
        failing_call_agent,
    )

    await orchestrator._run(task_id)

    cleanup.assert_awaited_once_with(task_id)

    assert task.status == TaskStatus.FAILED

    termination_events = [
        event
        for event in orchestrator.events[task_id]
        if event.event_type == "task_terminated"
    ]

    assert len(termination_events) == 1
    assert termination_events[0].data["status"] == "failed"

@pytest.mark.asyncio
async def test_run_cleans_memory_after_approval_denial(monkeypatch):
    orchestrator = Orchestrator()

    task = Task(
        goal="Approval denial test",
        context={
            "auto_approve": False,
            "approval_timeout": 10,
        },
    )
    task_id = task.id

    orchestrator.tasks[task_id] = task
    orchestrator.events[task_id] = []
    orchestrator.approval_events[task_id] = asyncio.Event()

    cleanup = AsyncMock()

    monkeypatch.setattr(
        orchestrator_module,
        "working_cleanup",
        cleanup,
    )

    async def fake_call_agent(task_id, agent, step):
        if agent.name == "planner":
            return AgentOutput(
                agent="planner",
                status="success",
                content={
                    "summary": "Test plan",
                    "steps": [
                        {
                            "role": "browser",
                            "title": "Research",
                            "detail": "Research the topic",
                        }
                    ],
                },
            )

        return AgentOutput(
            agent="safety",
            status="success",
            content={
                "score": 90,
                "risk_level": "high",
                "factors": ["High risk"],
                "requires_approval": True,
                "assessment_complete": True,
            },
        )

    monkeypatch.setattr(
        orchestrator,
        "_call_agent",
        fake_call_agent,
    )

    async def deny_approval():
        while task.status != TaskStatus.AWAITING_APPROVAL:
            await asyncio.sleep(0)

        orchestrator.approve_task(
            task_id,
            approved=False,
            reason="Test denial",
        )

    denial_task = asyncio.create_task(deny_approval())

    await orchestrator._run(task_id)
    await denial_task

    cleanup.assert_awaited_once_with(task_id)

    assert task.status == TaskStatus.DENIED

    termination_events = [
        event
        for event in orchestrator.events[task_id]
        if event.event_type == "task_terminated"
    ]

    assert len(termination_events) == 1
    assert termination_events[0].data["status"] == "denied"
    
@pytest.mark.asyncio
async def test_run_cleans_memory_after_completion(monkeypatch):
    orchestrator = Orchestrator(max_rework_rounds=0)

    task = Task(goal="Successful cleanup test")
    task_id = task.id

    orchestrator.tasks[task_id] = task
    orchestrator.events[task_id] = []
    orchestrator.approval_events[task_id] = asyncio.Event()

    cleanup = AsyncMock()

    monkeypatch.setattr(
        orchestrator_module,
        "working_cleanup",
        cleanup,
    )

    async def fake_call_agent(task_id, agent, step):
        if agent.name == "planner":
            return AgentOutput(
                agent="planner",
                status="success",
                content={
                    "summary": "Task completed",
                    "steps": [
                        {
                            "role": "browser",
                            "title": "Research",
                            "detail": "Research the topic",
                        }
                    ],
                },
            )

        if agent.name == "safety":
            return AgentOutput(
                agent="safety",
                status="success",
                content={
                    "score": 10,
                    "risk_level": "low",
                    "factors": [],
                    "requires_approval": False,
                    "assessment_complete": True,
                },
            )

        if agent.name == "verifier":
            return AgentOutput(
                agent="verifier",
                status="success",
                content={
                    "passed": True,
                    "confidence": 0.95,
                    "notes": "Output meets the goal.",
                },
            )

        return AgentOutput(
            agent="browser",
            status="success",
            content={"report": "Research completed."},
        )

    monkeypatch.setattr(
        orchestrator,
        "_call_agent",
        fake_call_agent,
    )

    await orchestrator._run(task_id)

    cleanup.assert_awaited_once_with(task_id)

    assert task.status == TaskStatus.COMPLETED
    assert task.verified is True
    assert task.result is not None

    termination_events = [
        event
        for event in orchestrator.events[task_id]
        if event.event_type == "task_terminated"
    ]

    assert len(termination_events) == 1
    assert termination_events[0].data["status"] == "completed"
    
@pytest.mark.asyncio
async def test_run_cleans_memory_after_cancellation(monkeypatch):
    orchestrator = Orchestrator()

    task = Task(goal="Cancellation cleanup test")
    task_id = task.id

    orchestrator.tasks[task_id] = task
    orchestrator.events[task_id] = []

    cleanup = AsyncMock()

    monkeypatch.setattr(
        orchestrator_module,
        "working_cleanup",
        cleanup,
    )

    started = asyncio.Event()

    async def blocking_call_agent(task_id, agent, step):
        started.set()
        await asyncio.Event().wait()

    monkeypatch.setattr(
        orchestrator,
        "_call_agent",
        blocking_call_agent,
    )

    background = asyncio.create_task(orchestrator._run(task_id))

    await started.wait()

    background.cancel()

    with pytest.raises(asyncio.CancelledError):
        await background

    cleanup.assert_awaited_once_with(task_id)

    assert task.status == TaskStatus.FAILED

    termination_events = [
        event
        for event in orchestrator.events[task_id]
        if event.event_type == "task_terminated"
    ]

    assert len(termination_events) == 1
    assert termination_events[0].data["status"] == "failed"
    
@pytest.mark.asyncio
async def test_approval_timeout_enters_denied(monkeypatch):
    orchestrator = Orchestrator()

    task = Task(
        goal="Approval timeout test",
        context={
            "auto_approve": False,
            "approval_timeout": 0.01,
        },
    )
    task_id = task.id

    orchestrator.tasks[task_id] = task
    orchestrator.events[task_id] = []
    orchestrator.approval_events[task_id] = asyncio.Event()

    episodic = AsyncMock()

    monkeypatch.setattr(
        orchestrator_module,
        "episodic_store",
        episodic,
    )

    async def fake_call_agent(task_id, agent, step):
        if agent.name == "planner":
            return AgentOutput(
                agent="planner",
                status="success",
                content={
                    "summary": "Test plan",
                    "steps": [
                        {
                            "role": "browser",
                            "title": "Research",
                            "detail": "Research the topic",
                        }
                    ],
                },
            )

        return AgentOutput(
            agent="safety",
            status="success",
            content={
                "score": 90,
                "risk_level": "high",
                "factors": ["High risk"],
                "requires_approval": True,
                "assessment_complete": True,
            },
        )

    monkeypatch.setattr(
        orchestrator,
        "_call_agent",
        fake_call_agent,
    )

    await orchestrator._run(task_id)

    assert task.status == TaskStatus.DENIED
    assert task.approved is None
    assert "timed out" in task.error.lower()

    episodic.assert_awaited_once()

    call_kwargs = episodic.await_args.kwargs
    assert call_kwargs["outcome"] == "denied"
    assert "timed out" in call_kwargs["summary"].lower()
    
@pytest.mark.asyncio
async def test_approval_denial_stores_reason_in_episodic_memory(
    monkeypatch,
):
    orchestrator = Orchestrator()

    task = Task(
        goal="Approval denial memory test",
        context={
            "auto_approve": False,
            "approval_timeout": 10,
        },
    )
    task_id = task.id

    orchestrator.tasks[task_id] = task
    orchestrator.events[task_id] = []
    orchestrator.approval_events[task_id] = asyncio.Event()

    episodic = AsyncMock()

    monkeypatch.setattr(
        orchestrator_module,
        "episodic_store",
        episodic,
    )

    async def fake_call_agent(task_id, agent, step):
        if agent.name == "planner":
            return AgentOutput(
                agent="planner",
                status="success",
                content={
                    "summary": "Test plan",
                    "steps": [
                        {
                            "role": "browser",
                            "title": "Research",
                            "detail": "Research the topic",
                        }
                    ],
                },
            )

        return AgentOutput(
            agent="safety",
            status="success",
            content={
                "score": 90,
                "risk_level": "high",
                "factors": ["High risk"],
                "requires_approval": True,
                "assessment_complete": True,
            },
        )

    monkeypatch.setattr(
        orchestrator,
        "_call_agent",
        fake_call_agent,
    )

    async def deny():
        while task.status != TaskStatus.AWAITING_APPROVAL:
            await asyncio.sleep(0)

        orchestrator.approve_task(
            task_id,
            approved=False,
            reason="The requested action is too risky.",
        )

    denial_task = asyncio.create_task(deny())

    await orchestrator._run(task_id)
    await denial_task

    assert task.status == TaskStatus.DENIED
    assert task.context["approval_reason"] == (
        "The requested action is too risky."
    )
    assert task.error == "The requested action is too risky."

    episodic.assert_awaited_once()

    call_kwargs = episodic.await_args.kwargs
    assert call_kwargs["outcome"] == "denied"
    assert "too risky" in call_kwargs["summary"]
    
@pytest.mark.asyncio
async def test_immediate_approval_is_not_lost(monkeypatch):
    orchestrator = Orchestrator()

    task = Task(
        goal="Immediate approval test",
        context={
            "auto_approve": False,
            "approval_timeout": 1,
        },
    )
    task_id = task.id

    orchestrator.tasks[task_id] = task
    orchestrator.events[task_id] = []
    orchestrator.approval_events[task_id] = asyncio.Event()

    executed_steps = []

    async def fake_call_agent(task_id, agent, step):
        if agent.name == "planner":
            return AgentOutput(
                agent="planner",
                status="success",
                content={
                    "summary": "Test plan",
                    "steps": [
                        {
                            "role": "browser",
                            "title": "Research",
                            "detail": "Research the topic",
                        }
                    ],
                },
            )

        if agent.name == "safety":
            return AgentOutput(
                agent="safety",
                status="success",
                content={
                    "score": 90,
                    "risk_level": "high",
                    "factors": ["High risk"],
                    "requires_approval": True,
                    "assessment_complete": True,
                },
            )

        if agent.name == "verifier":
            return AgentOutput(
                agent="verifier",
                status="success",
                content={
                    "passed": True,
                    "confidence": 0.95,
                    "notes": "Verified.",
                },
            )

        executed_steps.append(step.title)

        return AgentOutput(
            agent="browser",
            status="success",
            content={"report": "Done"},
        )

    monkeypatch.setattr(
        orchestrator,
        "_call_agent",
        fake_call_agent,
    )

    original_set_status = orchestrator._set_status

    def approve_immediately(task_id, status, message=None):
        original_set_status(task_id, status, message)

        if status == TaskStatus.AWAITING_APPROVAL:
            orchestrator.approve_task(
                task_id,
                approved=True,
                reason="Approved immediately",
            )

    monkeypatch.setattr(
        orchestrator,
        "_set_status",
        approve_immediately,
    )

    await asyncio.wait_for(
        orchestrator._run(task_id),
        timeout=2,
    )

    assert task.approved is True
    assert task.status == TaskStatus.COMPLETED
    assert executed_steps == ["Research"]

@pytest.mark.asyncio
async def test_rework_runs_only_once_and_preserves_failed_verification(
    monkeypatch,
):
    orchestrator = Orchestrator(max_rework_rounds=1)

    task = Task(goal="Test bounded rework")
    task_id = task.id

    orchestrator.tasks[task_id] = task
    orchestrator.events[task_id] = []
    orchestrator.approval_events[task_id] = asyncio.Event()

    agent_calls = 0
    verifier_calls = 0

    async def fake_call_agent(task_id, agent, step):
        nonlocal agent_calls, verifier_calls

        if agent.name == "planner":
            return AgentOutput(
                agent="planner",
                status="success",
                content={
                    "summary": "Test plan",
                    "steps": [
                        {
                            "role": "browser",
                            "title": "Research",
                            "detail": "Research the topic",
                        }
                    ],
                },
            )

        if agent.name == "safety":
            return AgentOutput(
                agent="safety",
                status="success",
                content={
                    "score": 10,
                    "risk_level": "low",
                    "factors": [],
                    "requires_approval": False,
                    "assessment_complete": True,
                },
            )

        if agent.name == "verifier":
            verifier_calls += 1

            return AgentOutput(
                agent="verifier",
                status="success",
                content={
                    "passed": False,
                    "confidence": 0.9,
                    "notes": "Add more technical details.",
                },
            )

        agent_calls += 1

        return AgentOutput(
            agent="browser",
            status="success",
            content={"report": f"Research attempt {agent_calls}"},
        )

    monkeypatch.setattr(
        orchestrator,
        "_call_agent",
        fake_call_agent,
    )

    await orchestrator._run(task_id)

    assert agent_calls == 2
    assert verifier_calls == 2

    assert task.status == TaskStatus.FAILED
    assert task.verified is False

    assert task.result is not None
    assert task.result["verified"] is False
    assert task.result["verification_failed"] is True

    assert "technical details" in task.error
    
@pytest.mark.asyncio
async def test_rework_instructions_are_passed_to_agent():
    orchestrator = Orchestrator()

    task = Task(goal="Test rework instructions")
    task_id = task.id

    orchestrator.tasks[task_id] = task
    orchestrator.events[task_id] = []

    step = PlanStep(
        title="Research",
        description="Research the topic",
        agent="browser",
    )

    received_descriptions = []

    async def fake_run(task, step):
        received_descriptions.append(step.description)

        return AgentOutput(
            agent="browser",
            status="success",
            content={"report": "Revised research"},
        )

    orchestrator.browser.run = fake_run

    await orchestrator._run_step(
        task_id,
        step,
        rework_instructions="Add more technical details.",
    )

    assert len(received_descriptions) == 1
    assert "Add more technical details." in received_descriptions[0]

    # The original description must be restored afterward.
    assert step.description == "Research the topic"
    assert step.status == StepStatus.DONE
    

@pytest.mark.asyncio
async def test_auto_approval_records_event(monkeypatch):
    orchestrator = Orchestrator()

    task = Task(
        goal="Test automatic approval",
        context={
            "auto_approve": True,
            "approval_timeout": 10,
        },
    )

    task_id = task.id
    orchestrator.tasks[task_id] = task
    orchestrator.events[task_id] = []
    orchestrator.approval_events[task_id] = asyncio.Event()

    async def fake_call_agent(task_id, agent, step):
        if agent.name == "planner":
            return AgentOutput(
                agent="planner",
                status="success",
                content={
                    "summary": "Test plan",
                    "steps": [
                        {
                            "title": "Research",
                            "detail": "Research the topic",
                            "role": "browser",
                        }
                    ],
                },
            )

        if agent.name == "safety":
            return AgentOutput(
                agent="safety",
                status="success",
                content={
                    "score": 90,
                    "risk_level": "high",
                    "assessment_complete": True,
                    "requires_approval": True,
                    "factors": ["High risk"],
                },
            )

        if agent.name == "browser":
            return AgentOutput(
                agent="browser",
                status="success",
                content={"report": "Research completed"},
            )

        if agent.name == "verifier":
            return AgentOutput(
                agent="verifier",
                status="success",
                content={
                    "passed": True,
                    "confidence": 0.95,
                    "notes": "The result is satisfactory.",
                },
            )

        raise AssertionError(f"Unexpected agent: {agent.name}")

    monkeypatch.setattr(
        orchestrator,
        "_call_agent",
        fake_call_agent,
    )

    await orchestrator._run(task_id)

    event_types = [
        event.event_type
        for event in orchestrator.events[task_id]
    ]

    assert task.approved is True
    assert "approval_auto_granted" in event_types
    assert TaskStatus.AWAITING_APPROVAL not in [
        event.data.get("status")
        for event in orchestrator.events[task_id]
        if event.event_type == "status_changed"
    ]
    assert task.status == TaskStatus.COMPLETED
    

def test_emit_persists_and_distributes_same_event(
    tmp_path,
):
    orchestrator = Orchestrator()

    task_id = "task-audit-test"

    orchestrator.tasks[task_id] = Task(
        id=task_id,
        goal="Test audit events",
    )
    orchestrator.events[task_id] = []

    orchestrator.audit = AuditLog(
        tmp_path / "audit.jsonl"
    )

    queue = orchestrator.subscribe(task_id)

    orchestrator._emit(
        task_id,
        "step_completed",
        "Step completed.",
        {"step_id": "step-1"},
        agent="coder",
    )

    # In-memory event
    memory_event = orchestrator.events[task_id][0]

    # Subscriber event
    queued_event = queue.get_nowait()

    # Persisted event
    persisted_event = orchestrator.audit.tail(limit=1)[0]

    assert memory_event.id == queued_event.id
    assert memory_event.id == persisted_event["id"]

    assert memory_event.task_id == task_id
    assert memory_event.type == "step_completed"
    assert memory_event.agent == "coder"

    assert persisted_event["message"] == "Step completed."
    assert persisted_event["data"]["step_id"] == "step-1"

    orchestrator.unsubscribe(task_id, queue)

    assert task_id not in orchestrator.subscribers
    

@pytest.mark.asyncio
async def test_run_step_emits_retry_event(monkeypatch):
    orchestrator = Orchestrator(max_attempts=2)

    task_id = "task-retry-audit"

    task = Task(
        id=task_id,
        goal="Test retry event",
    )

    orchestrator.tasks[task_id] = task
    orchestrator.events[task_id] = []

    calls = 0

    async def fake_run(task, step):
        nonlocal calls
        calls += 1

        if calls == 1:
            return AgentOutput(
                agent="coder",
                status="error",
                content={"error": "Temporary failure"},
            )

        return AgentOutput(
            agent="coder",
            status="success",
            content={"result": "success"},
        )

    monkeypatch.setattr(
        orchestrator.coder,
        "run",
        fake_run,
    )

    orchestrator.agents["coder"] = orchestrator.coder

    async def no_sleep(_):
        return None

    monkeypatch.setattr(
        "atlas.app.orchestrator.asyncio.sleep",
        no_sleep,
    )

    step = PlanStep(
        title="Test step",
        description="Test retry",
        agent="coder",
    )

    await orchestrator._run_step(task_id, step)

    event_types = [
        event.type
        for event in orchestrator.events[task_id]
    ]

    assert "step_attempt_failed" in event_types
    assert "step_retry_scheduled" in event_types
    assert "step_completed" in event_types

    retry_event = next(
        event
        for event in orchestrator.events[task_id]
        if event.type == "step_retry_scheduled"
    )

    assert retry_event.data["failed_attempt"] == 1
    assert retry_event.data["next_attempt"] == 2


