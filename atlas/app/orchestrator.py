
import asyncio
import logging
from typing import Any

from atlas.app.agents.base import AgentOutput
from atlas.app.agents.browser import BrowserAgent
from atlas.app.agents.coder import CoderAgent
from atlas.app.agents.planner import PlannerAgent
from atlas.app.agents.safety import SafetyAgent
from atlas.app.agents.verifier import VerifierAgent
from atlas.app.config import settings
from atlas.app.audit import AuditLog
from atlas.app.memory import (
    episodic_store,
    working_cleanup,
    working_write,
)
from atlas.app.models import (
    Event,
    PlanStep,
    RiskAssessment,
    RiskLevel,
    StepStatus,
    Task,
    TaskStatus,
)

logger = logging.getLogger(__name__)


class TaskConflictError(RuntimeError):
    """Raised when a task cannot accept the requested state change."""


class Orchestrator:
    """Coordinates asynchronous multi-agent task execution."""

    def __init__(
        self,
        max_workers: int = 4,
        max_attempts: int = 2,
        max_rework_rounds: int = 1,
    ) -> None:
        if max_workers < 1:
            raise ValueError("max_workers must be at least 1.")

        if max_attempts < 1:
            raise ValueError("max_attempts must be at least 1.")

        if not 0 <= max_rework_rounds <= 1:
            raise ValueError(
                "max_rework_rounds must be between 0 and 1."
            )

        self.max_workers = max_workers
        self.max_attempts = max_attempts
        self.max_rework_rounds = max_rework_rounds

        self.tasks: dict[str, Task] = {}
        self.events: dict[str, list[Event]] = {}
        self.audit = AuditLog()
        self.subscribers: dict[str, set[asyncio.Queue]] = {}
        self.background_tasks: dict[str, asyncio.Task] = {}
        self.approval_events: dict[str, asyncio.Event] = {}

        self.semaphore = asyncio.Semaphore(max_workers)
        self._shutdown = False

        self.planner = PlannerAgent()
        self.safety = SafetyAgent()
        self.browser = BrowserAgent()
        self.coder = CoderAgent()
        self.verifier = VerifierAgent()

        self.agents = {
            "planner": self.planner,
            "browser": self.browser,
            "coder": self.coder,
        }

    # --------------------------------------------------
    # Task Creation and Retrieval
    # --------------------------------------------------

    def create_task(
        self,
        goal: str,
        auto_approve: bool = False,
        approval_timeout: float = 300.0,
    ) -> dict[str, Any]:
        """Create a task and schedule background execution."""

        if self._shutdown:
            raise RuntimeError("Orchestrator is shutting down.")

        if not isinstance(goal, str) or not goal.strip():
            raise ValueError("Task goal cannot be empty.")

        if approval_timeout <= 0:
            raise ValueError("approval_timeout must be positive.")

        task = Task(
            goal=goal.strip(),
            context={
                "auto_approve": auto_approve,
                "approval_timeout": approval_timeout,
            },
        )

        self.tasks[task.id] = task
        self.events[task.id] = []
        self.approval_events[task.id] = asyncio.Event()

        self._emit(
            task.id,
            "task_created",
            "Task submitted successfully.",
        )

        background = asyncio.create_task(
            self._run(task.id)
        )

        self.background_tasks[task.id] = background

        background.add_done_callback(
            lambda completed, task_id=task.id:
                self._on_task_done(task_id, completed)
        )

        return {
            "task_id": task.id,
            "status": task.status.value,
        }

    def get(self, task_id: str) -> dict[str, Any]:
        """Return the current task state and its events."""

        task = self.tasks.get(task_id)

        if task is None:
            raise KeyError(task_id)

        return {
            "task_id": task.id,
            "goal": task.goal,
            "status": task.status.value,
            "planner_metadata": task.planner_metadata,
            "steps": [
                step.model_dump(mode="json")
                for step in task.steps
            ],
            "risk_assessment": (
                task.risk_assessment.model_dump(mode="json")
                if task.risk_assessment
                else None
            ),
            "approved": task.approved,
            "approval_decision": (
                "approved"
                if task.approved is True
                else "denied"
                if task.approved is False
                else None
            ),
            "verified": task.verified,
            "verification": task.verification,
            "result": task.result,
            "error": task.error,
            "created_at": task.created_at.isoformat(),
            "updated_at": task.updated_at.isoformat(),
            "started_at": (
                task.started_at.isoformat()
                if task.started_at
                else None
            ),
            "completed_at": (
                task.completed_at.isoformat()
                if task.completed_at
                else None
            ),
            "events": [
                event.model_dump(mode="json")
                for event in self.events[task_id]
            ],
        }

    # --------------------------------------------------
    # Events and Status
    # --------------------------------------------------

    
    def _emit(
        self,
        task_id: str,
        event_type: str,
        message: str,
        data: dict[str, Any] | None = None,
        agent: str | None = None,
    ) -> None:
        """Persist an event and distribute it to task subscribers."""

        if task_id not in self.events:
            return

        event = Event(
            task_id=task_id,
            type=event_type,
            agent=agent,
            message=message,
            data=data or {},
        )

        # 1. Keep the event in the in-memory task history.
        self.events[task_id].append(event)

        # 2. Persist the same event to the append-only audit log.
        try:
            self.audit.record(event)
        except Exception:
            logger.exception(
                "Failed to persist audit event %s for task %s.",
                event.id,
                task_id,
            )

        # 3. Distribute the same event to all subscribers.
        for queue in tuple(self.subscribers.get(task_id, set())):
            try:
                queue.put_nowait(event)
            except asyncio.QueueFull:
                logger.warning(
                    "Subscriber queue is full for task %s; "
                    "event %s was not delivered.",
                    task_id,
                    event.id,
                )

    def subscribe(
        self,
        task_id: str,
        maxsize: int = 100,
    ) -> asyncio.Queue[Event]:
        """Subscribe to live events for one task."""

        if task_id not in self.tasks:
            raise KeyError(task_id)

        if maxsize < 1:
            raise ValueError("maxsize must be at least 1.")

        queue: asyncio.Queue[Event] = asyncio.Queue(
            maxsize=maxsize
        )

        self.subscribers.setdefault(task_id, set()).add(queue)

        return queue


    def unsubscribe(
        self,
        task_id: str,
        queue: asyncio.Queue[Event],
    ) -> None:
        """Remove a subscriber from one task."""

        task_subscribers = self.subscribers.get(task_id)

        if task_subscribers is None:
            return

        task_subscribers.discard(queue)

        if not task_subscribers:
            self.subscribers.pop(task_id, None)


    def _set_status(
        self,
        task_id: str,
        status: TaskStatus,
        message: str | None = None,
    ) -> None:
        """Update task status and its timestamp."""

        task = self.tasks[task_id]
        task.status = status
        task.updated_at = task.updated_at.__class__.now(
            task.updated_at.tzinfo
        )

        if status == TaskStatus.RUNNING and task.started_at is None:
            task.started_at = task.updated_at

        if status in {
            TaskStatus.COMPLETED,
            TaskStatus.FAILED,
            TaskStatus.DENIED,
        }:
            task.completed_at = task.updated_at

        self._emit(
            task_id,
            "status_changed",
            message or f"Task status changed to {status.value}.",
            {"status": status.value},
        )

    # --------------------------------------------------
    # Human Approval
    # --------------------------------------------------

    def approve_task(
        self,
        task_id: str,
        approved: bool,
        reason: str = "",
    ) -> None:
        """Submit a human approval or denial decision."""

        task = self.tasks.get(task_id)

        if task is None:
            raise KeyError(task_id)

        if task.status != TaskStatus.AWAITING_APPROVAL:
            raise TaskConflictError(
                "Task is not currently waiting for approval."
            )

        if task.approved is not None:
            raise TaskConflictError(
                "An approval decision has already been submitted."
            )

        task.approved = approved
        task.context["approval_reason"] = reason

        self._emit(
            task_id,
            "approval_decision",
            "Task approved." if approved else "Task denied.",
            {
                "approved": approved,
                "reason": reason,
            },
        )

        self.approval_events[task_id].set()

    async def _wait_for_approval(
        self,
        task_id: str,
        timeout: float,
    ) -> bool | None:
        """
        Wait for a human decision.

        True  = approved
        False = denied
        None  = timeout
        """

        event = self.approval_events[task_id]

        try:
            await asyncio.wait_for(
                event.wait(),
                timeout=timeout,
            )
        except asyncio.TimeoutError:
            self._emit(
                task_id,
                "approval_timeout",
                "Approval timed out.",
            )
            return None

        return self.tasks[task_id].approved

    # --------------------------------------------------
    # Background Lifecycle
    # --------------------------------------------------

    async def _run(self, task_id: str) -> None:
        """Execute the complete task lifecycle."""

        task = self.tasks[task_id]

        try:
            async with self.semaphore:
                self._set_status(
                    task_id,
                    TaskStatus.PLANNING,
                    "Planning started.",
                )

                # 1. Planning
                planner_step = PlanStep(
                    title="Create execution plan",
                    description=task.goal,
                    agent="planner",
                )

                planner_output = await self._call_agent(
                    task_id,
                    self.planner,
                    planner_step,
                )

                if planner_output.status != "success":
                    raise RuntimeError(
                        "Planner failed to create an execution plan."
                    )
                task.planner_metadata = planner_output.metadata or {}
                plan_data = planner_output.content or {}
                raw_steps = plan_data.get("steps", [])

                if not isinstance(raw_steps, list) or not raw_steps:
                    raise RuntimeError("Planner returned an empty plan.")

                execution_steps = []

                for item in raw_steps:
                    if not isinstance(item, dict):
                        continue

                    role = item.get("role")
                    if role == "verifier":
                        continue

                    if role not in self.agents:
                        raise RuntimeError(
                            f"Invalid execution role: {role}"
                        )

                    execution_steps.append(
                        PlanStep(
                            title=item["title"],
                            description=item["detail"],
                            agent=role,
                        )
                    )

                if not execution_steps:
                    raise RuntimeError(
                        "Plan contains no executable steps."
                    )

                task.steps = execution_steps

                self._emit(
                    task_id,
                    "plan_created",
                    "Execution plan created.",
                    {
                        "summary": plan_data.get("summary", ""),
                        "step_count": len(execution_steps),
                    },
                )

                # 2. Risk Assessment
                self._emit(
                    task_id,
                    "risk_assessment_started",
                    "Risk assessment started.",
                )

                safety_step = PlanStep(
                    title="Assess task risk",
                    description=task.goal,
                    agent="safety",
                )

                safety_output = await self._call_agent(
                    task_id,
                    self.safety,
                    safety_step,
                )

                if safety_output.status != "success":
                    raise RuntimeError("Safety assessment failed.")

                risk_data = safety_output.content or {}

                score = float(risk_data.get("score", 0))
                score = max(0.0, min(100.0, score))

                risk_level = RiskLevel(
                    risk_data.get(
                        "risk_level",
                        "low" if score < 35 else "medium",
                    )
                )

                assessment_complete = (
                    risk_data.get("assessment_complete") is True
                )

                needs_approval = (
                    risk_data.get("requires_approval") is True
                    or (
                        not assessment_complete
                        and not settings.demo
                    )
                )

                
                task.risk_assessment = RiskAssessment(
                    level=risk_level,
                    score=score / 100.0,
                    reasons=risk_data.get("factors", []),
                    requires_approval=needs_approval,
                    rule_score=risk_data.get("rule_score"),
                    model_score=risk_data.get("model_score"),
                    assessment_complete=assessment_complete,
                    model_error=safety_output.metadata.get("model_error"),
                )


                task.requires_approval = needs_approval

                self._emit(
                    task_id,
                    "risk_assessment_completed",
                    "Risk assessment completed.",
                    {
                        "score": score,
                        "risk_level": risk_level.value,
                        "requires_approval": needs_approval,
                        "assessment_complete": assessment_complete,
                    },
                )

                # 3. Approval
                auto_approve = task.context.get(
                    "auto_approve",
                    False,
                )

                if needs_approval and auto_approve:
                    task.approved = True

                    self._emit(
                        task_id,
                        "approval_auto_granted",
                        "High-risk task automatically approved.",
                    )

                elif needs_approval:
                    self._set_status(
                        task_id,
                        TaskStatus.AWAITING_APPROVAL,
                        "Waiting for human approval.",
                    )

                    decision = await self._wait_for_approval(
                        task_id,
                        float(
                            task.context.get(
                                "approval_timeout",
                                300.0,
                            )
                        ),
                    )

                    if decision is None:
                        task.error = "Task approval timed out."

                        self._set_status(
                            task_id,
                            TaskStatus.DENIED,
                            "Task denied because approval timed out.",
                        )

                        try:
                            await episodic_store(
                                goal=task.goal,
                                outcome="denied",
                                summary=(
                                    "Task denied because human approval timed out. "
                                    "No approval decision was received."
                                ),
                            )
                        except Exception:
                            logger.exception(
                                "Failed to store approval timeout in episodic memory for %s",
                                task_id,
                            )

                        return

                    if decision is False:
                        reason = task.context.get(
                            "approval_reason",
                            "Task was denied by the user.",
                        )

                        task.error = reason or "Task was denied by the user."

                        self._set_status(
                            task_id,
                            TaskStatus.DENIED,
                            "Task was denied.",
                        )

                        try:
                            await episodic_store(
                                goal=task.goal,
                                outcome="denied",
                                summary=f"Task denied by user. Reason: {task.error}",
                            )
                        except Exception:
                            logger.exception(
                                "Failed to store denial in episodic memory for %s",
                                task_id,
                            )

                        return

                # 4. Execute plan
                self._set_status(
                    task_id,
                    TaskStatus.RUNNING,
                    "Task execution started.",
                )

                for step in task.steps:
                    await self._run_step(task_id, step)

                    if step.status != StepStatus.DONE:
                        raise RuntimeError(
                            f"Step failed: {step.title}. {step.error or ''}"
                        )
                
                # 5. Verification and bounded rework
                self._set_status(
                    task_id,
                    TaskStatus.VERIFYING,
                    "Task verification started.",
                )

                verifier_step = PlanStep(
                    title="Verify task result",
                    description=task.goal,
                    agent="verifier",
                )

                verified = False

                for rework_round in range(
                    self.max_rework_rounds + 1
                ):
                    verifier_output = await self._call_agent(
                        task_id,
                        self.verifier,
                        verifier_step,
                    )

                    verification = verifier_output.content or {}

                    task.verification = verification

                    verification_passed = (
                        verifier_output.status == "success"
                        and verification.get("passed") is True
                    )

                    is_demo_verification = (
                        verification.get("verification_mode") == "demo_rule_based"
                    )

                    task.verified = (
                        verification_passed
                        and not is_demo_verification
                    )

                    task.workflow_check_passed = verification_passed

                    self._emit(
                        task_id,
                        "verification_completed",
                        "Verification completed.",
                        {
                            "passed": verification_passed,
                            "verified": task.verified,
                            "workflow_check_passed": task.workflow_check_passed,
                            "verification_mode": verification.get("verification_mode"),
                            "verifier_status": verifier_output.status,
                            "confidence": verification.get("confidence"),
                            "notes": verification.get("notes", ""),
                            "rework_round": rework_round,
                        },
                    )

                    if verification_passed:
                        verified = True
                        break

                    # Do not rework if verification itself failed
                    # or the maximum rework count was reached.
                    if (
                        verifier_output.status != "success"
                        or rework_round >= self.max_rework_rounds
                    ):
                        break

                    # Save actionable feedback from the verifier.
                    rework_instructions = verification.get(
                        "notes",
                        "Improve the previous output based on verification feedback.",
                    )

                    if not isinstance(rework_instructions, str):
                        rework_instructions = str(rework_instructions)

                    self._emit(
                        task_id,
                        "rework_started",
                        "Verifier requested rework.",
                        {
                            "round": rework_round + 1,
                            "instructions": rework_instructions,
                        },
                    )

                    self._set_status(
                        task_id,
                        TaskStatus.RUNNING,
                        "Re-executing steps after verification failure.",
                    )

                    # Reset and execute each relevant step again.
                    for step in task.steps:
                        step.status = StepStatus.PENDING
                        step.output = {}
                        step.error = None
                        step.started_at = None
                        step.completed_at = None

                        await self._run_step(
                            task_id,
                            step,
                            rework_instructions=rework_instructions,
                        )

                        if step.status != StepStatus.DONE:
                            raise RuntimeError(
                                f"Rework failed at step: {step.title}. "
                                f"{step.error or ''}"
                            )

                    self._set_status(
                        task_id,
                        TaskStatus.VERIFYING,
                        "Verifying revised task result.",
                    )

                # Final verification failure must remain explicit.
                if not verified:
                    task.verified = False

                    task.result = {
                        "goal": task.goal,
                        "summary": plan_data.get("summary", ""),
                        "steps": [
                            {
                                "title": step.title,
                                "agent": step.agent,
                                "output": (
                                    step.output.get("content")
                                    if step.output
                                    else None
                                ),
                            }
                            for step in task.steps
                        ],
                        "verification": task.verification,
                        "verified": False,
                        "verification_failed": True,
                    }

                    verification_notes = (
                        task.verification.get("notes")
                        if isinstance(task.verification, dict)
                        else None
                    )

                    task.error = (
                        "Task verification failed: "
                        + str(
                            verification_notes
                            or "No verification details available."
                        )
                    )

                    self._emit(
                        task_id,
                        "verification_failed",
                        "Task did not pass final verification.",
                        {
                            "verified": False,
                            "notes": verification_notes or "",
                            "rework_rounds": min(
                                rework_round,
                                self.max_rework_rounds,
                            ),
                        },
                    )

                    raise RuntimeError(task.error)

                
                # 6. Synthesis

                step_results = [
                    {
                        "title": step.title,
                        "agent": step.agent,
                        "output": step.output.get("content"),
                    }
                    for step in task.steps
                ]

                coder_result = next(
                    (
                        step.output.get("content", {})
                        for step in task.steps
                        if step.agent == "coder" and step.output
                    ),
                    None,
                )

                task.result = {
                    "goal": task.goal,
                    "summary": plan_data.get("summary", ""),
                    "answer": (
                        coder_result.get("message", "")
                        if isinstance(coder_result, dict)
                        else plan_data.get("summary", "")
                    ),
                    "code": (
                        coder_result.get("code")
                        if isinstance(coder_result, dict)
                        else None
                    ),
                    "stdout": (
                        coder_result.get("stdout")
                        if isinstance(coder_result, dict)
                        else None
                    ),
                    "steps": step_results,
                    "verification": task.verification,
                    "verified": task.verified,
                    "workflow_check_passed": task.workflow_check_passed,
                    "simulated": (
                        task.verification.get("verification_mode") == "demo_rule_based"
                    ),
                    "verification_mode": task.verification.get("verification_mode"),
                }


                # 7. Episodic Memory
                try:
                    await episodic_store(
                        goal=task.goal,
                        outcome="completed",
                        summary=str(
                            plan_data.get(
                                "summary",
                                "Task completed successfully.",
                            )
                        ),
                    )
                except Exception:
                    logger.exception(
                        "Failed to store episodic memory for %s",
                        task_id,
                    )

                completion_message = (
                    "Demo workflow completed. Output is simulated "
                    "and has not been factually verified."
                    if task.result.get("simulated")
                    else "Task completed successfully."
                )

                self._set_status(
                    task_id,
                    TaskStatus.COMPLETED,
                    completion_message,
                )

        except asyncio.CancelledError:
            task.error = "Task was cancelled during shutdown."
            self._set_status(
                task_id,
                TaskStatus.FAILED,
                "Task was cancelled.",
            )
            raise

        except TimeoutError as exc:
            task.error = str(exc)
            self._set_status(
                task_id,
                TaskStatus.FAILED,
                "Task failed because approval timed out.",
            )

        except Exception as exc:
            task.error = f"{type(exc).__name__}: {exc}"

            logger.exception(
                "Task %s failed.",
                task_id,
            )

            self._set_status(
                task_id,
                TaskStatus.FAILED,
                "Task execution failed.",
            )

        finally:
            # Every exit path must emit termination and clean memory.
            self._emit(
                task_id,
                "task_terminated",
                "Task execution terminated.",
                {
                    "status": task.status.value,
                    "error": task.error,
                },
            )
            # Release approval event after the task reaches a terminal state.
            self.approval_events.pop(task_id, None)

            try:
                await working_cleanup(task_id)
            except Exception:
                logger.exception(
                    "Working memory cleanup failed for %s",
                    task_id,
                )

    # --------------------------------------------------
    # Agent Execution and Retries
    # --------------------------------------------------

    async def _call_agent(
        self,
        task_id: str,
        agent: Any,
        step: PlanStep,
    ) -> AgentOutput:
        """Call an agent with an execution timeout."""

        task = self.tasks[task_id]

        return await asyncio.wait_for(
            agent.run(task, step),
            timeout=settings.execution_timeout,
        )

    async def _run_step(
        self,
        task_id: str,
        step: PlanStep,
        rework_instructions: str | None = None,
    ) -> None:
        """Execute one plan step with bounded retries."""

        task = self.tasks[task_id]
        agent = self.agents.get(step.agent)

        if agent is None:
            step.status = StepStatus.FAILED
            step.error = f"Unknown agent: {step.agent}"
            return

        step.status = StepStatus.RUNNING
        step.started_at = step.started_at or step.created_at

        history: list[dict[str, Any]] = []

        for attempt in range(1, self.max_attempts + 1):
            self._emit(
                task_id,
                "step_attempt_started",
                f"Starting attempt {attempt} for {step.title}.",
                {
                    "step_id": step.id,
                    "attempt": attempt,
                    "max_attempts": self.max_attempts,
                    "agent": step.agent,
                },
            )

            try:
                original_description = step.description

                if rework_instructions:
                    step.description = (
                        f"{original_description}\n\n"
                        "VERIFICATION REWORK INSTRUCTIONS:\n"
                        f"{rework_instructions}\n\n"
                        "You must address the verification feedback above."
                    )

                try:
                    output = await self._call_agent(
                        task_id,
                        agent,
                        step,
                    )
                finally:
                    step.description = original_description

                output_data = output.model_dump(mode="json")

                if output.status == "success":
                    history.append(
                        {
                            "attempt": attempt,
                            "status": output.status,
                            "output": output_data,
                        }
                    )

                    step.output = {
                        **output_data,
                        "attempt_count": attempt,
                        "attempt_history": history,
                    }

                    step.status = StepStatus.DONE
                    step.error = None
                    step.completed_at = step.created_at.__class__.now(
                        step.created_at.tzinfo
                    )

                    try:
                        await working_write(
                            task_id,
                            step.agent,
                            str(output.content),
                        )
                    except Exception:
                        logger.exception(
                            "Working memory write failed for %s",
                            task_id,
                        )

                    self._emit(
                        task_id,
                        "step_completed",
                        f"Step completed: {step.title}.",
                        {
                            "step_id": step.id,
                            "attempt_count": attempt,
                        },
                    )
                    return

                content = output.content or {}
                metadata = output.metadata or {}

                message = content.get("message", "No error message provided.")
                stderr = content.get("stderr", "")

                error_parts = [
                    f"Agent returned status '{output.status}'.",
                    str(message),
                ]

                if stderr:
                    error_parts.append(f"Details: {stderr}")

                if metadata:
                    error_parts.append(f"Metadata: {metadata}")

                error = " ".join(error_parts)

            except asyncio.TimeoutError:
                error = (
                    f"Agent execution exceeded "
                    f"{settings.execution_timeout} seconds."
                )

            except Exception as exc:
                error = f"{type(exc).__name__}: {exc}"

            history.append(
                {
                    "attempt": attempt,
                    "status": "error",
                    "error": error,
                }
            )

            step.error = error
            step.output = {
                "attempt_count": attempt,
                "attempt_history": history,
            }

            self._emit(
                task_id,
                "step_attempt_failed",
                f"Attempt {attempt} failed for {step.title}.",
                {
                    "step_id": step.id,
                    "attempt": attempt,
                    "error": error,
                },
            )

            if attempt < self.max_attempts:
                backoff = min(
                    settings.llm_retry_backoff * (2 ** (attempt - 1)),
                    settings.llm_retry_max_backoff,
                )

                self._emit(
                    task_id,
                    "step_retry_scheduled",
                    f"Retry scheduled for {step.title}.",
                    {
                        "step_id": step.id,
                        "failed_attempt": attempt,
                        "next_attempt": attempt + 1,
                        "backoff_seconds": backoff,
                        "error": error,
                    },
                    agent=step.agent,
                )

                await asyncio.sleep(backoff)

        step.status = StepStatus.FAILED
        step.completed_at = step.created_at.__class__.now(
            step.created_at.tzinfo
        )

        self._emit(
            task_id,
            "step_failed",
            f"Step exhausted all attempts: {step.title}.",
            {
                "step_id": step.id,
                "attempt_count": self.max_attempts,
                "error": step.error,
            },
        )
    # --------------------------------------------------
    # Background Exception Handling and Shutdown
    # --------------------------------------------------

    def _on_task_done(
        self,
        task_id: str,
        completed: asyncio.Task,
    ) -> None:
        """Retrieve background exceptions."""

        try:
            exception = completed.exception()

            if exception is not None:
                logger.error(
                    "Background task %s raised an exception: %s",
                    task_id,
                    exception,
                    exc_info=(
                        type(exception),
                        exception,
                        exception.__traceback__,
                    ),
                )

        except asyncio.CancelledError:
            logger.warning(
                "Background task %s was cancelled.",
                task_id,
            )

    async def shutdown(self, wait: bool = True) -> None:
        """Wait for or cancel all background tasks."""

        self._shutdown = True

        pending = [
            task
            for task in self.background_tasks.values()
            if not task.done()
        ]

        if not pending:
            return

        if wait:
            await asyncio.gather(
                *pending,
                return_exceptions=True,
            )
        else:
            for task in pending:
                task.cancel()

            await asyncio.gather(
                *pending,
                return_exceptions=True,
            )
