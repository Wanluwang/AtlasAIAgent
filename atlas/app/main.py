
import asyncio
import json
import logging
from contextlib import asynccontextmanager
from fastapi.staticfiles import StaticFiles
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field
from fastapi.responses import StreamingResponse, FileResponse
from atlas.app.config import settings
from atlas.app.llm import initialize_llm
from atlas.app.orchestrator import Orchestrator, TaskConflictError
from fastapi import FastAPI, HTTPException, Request, Query
from pathlib import Path
from atlas.app.memory import episodic_recall
BASE_DIR = Path(__file__).resolve().parents[1]
STATIC_DIR = BASE_DIR / "static"
STATIC_INDEX = STATIC_DIR / "index.html"

logger = logging.getLogger(__name__)


# --------------------------------------------------
# Request Models
# --------------------------------------------------

class CreateTaskRequest(BaseModel):
    goal: str = Field(
        ...,
        min_length=1,
        max_length=2000,
        description="The goal of the task",
    )

    auto_approve: bool = Field(
        default=False,
        description="Automatically approve high-risk tasks",
    )

    approval_timeout: float = Field(
        default=300.0,
        gt=0,
        description="Maximum approval waiting time in seconds",
    )


class ApprovalRequest(BaseModel):
    approved: bool

    reason: str = Field(
        default="",
        max_length=1000,
        description="Reason for approving or denying the task",
    )


# --------------------------------------------------
# Orchestrator
# --------------------------------------------------

orchestrator = Orchestrator(
    max_workers=4,
    max_attempts=3,
    max_rework_rounds=1,
)


# --------------------------------------------------
# Application Lifecycle
# --------------------------------------------------

@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Initialize LLM provider and Orchestrator
    before accepting requests.
    """

    # Initialize and cache the LLM provider.
    config = initialize_llm()

    logger.info("LLM Provider: %s", config.provider)
    logger.info("LLM Model: %s", config.model)
    logger.info("LLM Demo Mode: %s", config.demo)

    logger.info("LLM Timeout: %s seconds", settings.llm_timeout)
    logger.info("LLM Max Retries: %s", settings.llm_max_retries)
    logger.info("LLM Retry Backoff: %s seconds", settings.llm_retry_backoff)

    app.state.llm_config = config
    app.state.orchestrator = orchestrator

    yield

    logger.info("Shutting down Atlas Orchestrator...")
    await orchestrator.shutdown(wait=True)

    logger.info("Atlas application shutting down.")
# --------------------------------------------------
# FastAPI Application
# --------------------------------------------------

app = FastAPI(
    title=settings.app_name,
    description="An LLM-Based Multi-Agent Collaboration Platform",
    version="0.1.0",
    lifespan=lifespan,
)

app.mount(
    "/static",
    StaticFiles(directory=STATIC_DIR),
    name="static",
)

# --------------------------------------------------
# Basic Endpoints
# --------------------------------------------------

@app.get("/")
async def root():
    return FileResponse(STATIC_INDEX)



@app.get("/api/health")
async def health_check(request: Request):
    config = getattr(request.app.state, "llm_config", None)

    if config is None:
        llm_mode = "offline"
        provider = None
        model = None
    elif config.demo:
        llm_mode = "demo"
        provider = config.provider
        model = config.model
    else:
        llm_mode = "live"
        provider = config.provider
        model = config.model

    return {
        "status": "healthy",
        "service": settings.app_name,
        "environment": settings.environment,
        "llm": {
            "mode": llm_mode,
            "provider": provider,
            "model": model,
        },
    }


# --------------------------------------------------
# Task Endpoints
# --------------------------------------------------

@app.post("/api/tasks", status_code=202)
async def create_task(request: CreateTaskRequest):
    """
    Create a task and submit it for background execution.

    Returns immediately without waiting for execution.
    """

    try:
        task = orchestrator.create_task(
            goal=request.goal,
            auto_approve=request.auto_approve,
            approval_timeout=request.approval_timeout,
        )

        return {
            "task_id": task["task_id"],
            "status": task["status"],
            "message": "Task submitted successfully.",
        }

    except ValueError as exc:
        raise HTTPException(
            status_code=400,
            detail=str(exc),
        )

    except RuntimeError as exc:
        raise HTTPException(
            status_code=503,
            detail=str(exc),
        )


@app.get("/api/tasks/{task_id}")
def get_task(task_id: str):
    """
    Retrieve the current state of a task.

    Includes:
    - Task status
    - Execution plan
    - Risk assessment
    - Approval decision
    - Step execution results
    - Verification result
    - Final output
    - Task events
    """

    try:
        return orchestrator.get(task_id)

    except KeyError:
        raise HTTPException(
            status_code=404,
            detail="Task not found.",
        )


@app.post("/api/tasks/{task_id}/approval")
async def approve_task(
    task_id: str,
    request: ApprovalRequest,
):
    """
    Approve or deny a task waiting for human approval.
    """

    try:
        orchestrator.approve_task(
            task_id=task_id,
            approved=request.approved,
            reason=request.reason,
        )

        # Fetch the latest state after submitting the decision.
        task = orchestrator.get(task_id)

        return {
            "task_id": task_id,
            "status": task["status"],
            "approval_decision": task["approval_decision"],
            "message": (
                "Task approval submitted."
                if request.approved
                else "Task denial submitted."
            ),
        }

    except KeyError:
        raise HTTPException(
            status_code=404,
            detail="Task not found.",
        )

    except TaskConflictError as exc:
        raise HTTPException(
            status_code=409,
            detail=str(exc),
        )

TERMINAL_STATUSES = {"completed", "failed", "denied"}

@app.get("/api/memory/episodic")
async def get_episodic_memory(
    limit: int = Query(default=20, ge=1, le=20),
):
    """
    Retrieve recent episodic memory summaries.
    """

    return await episodic_recall(limit=limit)

@app.get("/api/tasks/{task_id}/events")
async def stream_task_events(task_id: str, request: Request):
    # Check task existence before starting the stream.
    try:
        orchestrator.get(task_id)
    except KeyError:
        raise HTTPException(status_code=404, detail="Task not found.")

    async def event_generator():
        queue = None

        try:
            # Subscribe first to avoid losing events between
            # snapshot creation and subscriber registration.
            queue = orchestrator.subscribe(task_id, maxsize=1000)

            snapshot = orchestrator.get(task_id)

            yield (
                "event: snapshot\n"
                f"data: {json.dumps(snapshot, default=str)}\n\n"
            )

            # Finished tasks only need a terminal snapshot.
            if snapshot["status"] in TERMINAL_STATUSES:
                yield (
                    "event: stream.end\n"
                    f'data: {json.dumps({"task_id": task_id, "status": snapshot["status"]})}\n\n'
                )
                return

            while True:
                if await request.is_disconnected():
                    break

                try:
                    event = await asyncio.wait_for(
                        queue.get(),
                        timeout=25,
                    )
                except asyncio.TimeoutError:
                    yield ": heartbeat\n\n"
                    continue

                event_data = event.model_dump(mode="json")

                yield (
                    f"id: {event.id}\n"
                    f"event: {event.type}\n"
                    f"data: {json.dumps(event_data, default=str)}\n\n"
                )

                # Close the stream after task termination.
                if event.type == "task_terminated":
                    latest = orchestrator.get(task_id)

                    yield (
                        "event: stream.end\n"
                        f'data: {json.dumps({"task_id": task_id, "status": latest["status"]})}\n\n'
                    )
                    break

        finally:
            if queue is not None:
                orchestrator.unsubscribe(task_id, queue)

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )
# --------------------------------------------------
# Development Entry Point
# --------------------------------------------------

if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "atlas.app.main:app",
        host=settings.host,
        port=settings.port,
        reload=settings.debug,
    )
