# AtlasAIAgent

AtlasAIAgent is a multi-agent AI orchestration system built with FastAPI.

## Features

- Multi-agent orchestration: Planner, Browser, Coder, Verifier, and Safety.
- LLM provider selection and demo mode.
- Task planning, execution, and verification.
- Risk assessment and approval workflow.
- Python tool execution.
- Working memory and episodic memory.
- Audit logging.
- Server-Sent Events (SSE).
- FastAPI backend and static web dashboard.

## Requirements

- Python 3.11+
- pip
- Docker (optional)

## Quick Start

Start the application:

    chmod +x run.sh
    ./run.sh

Dashboard: http://localhost:8001/

API health: http://localhost:8001/api/health

API documentation: http://localhost:8001/docs

## Verification

Run all verification checks:

    ./run.sh verify

Or, if dependencies are installed:

    python verify_all.py

The verification script covers configuration, models, provider selection, demo JSON, agent registry, planning, risk assessment, Python tool, memory, audit logging, orchestration, and API/SSE.

All test data is written to temporary directories. Existing episodic memory and audit files are not overwritten.

Successful execution prints:

    ALL CHECKS PASSED

A failed check produces a nonzero exit code.

## Docker Deployment

Build the image:

    docker build -t atlas-ai-agent:latest .

Start the container with persistent storage:

    docker run -d \
      --name atlas \
      -p 8001:8001 \
      -v atlas-data:/app/data \
      atlas-ai-agent:latest

Dashboard: http://localhost:8001/

Health API: http://localhost:8001/api/health

View logs:

    docker logs -f atlas

Stop the container:

    docker stop atlas

Remove the container:

    docker rm atlas

The named volume atlas-data persists runtime data across container removal and replacement.

To verify inside a running container:

    docker exec atlas python verify_all.py

## Configuration

Provider credentials can be configured through environment variables or a local .env file.

Do not commit API keys, secrets, or local runtime data to version control.

The application supports demo mode without live LLM credentials.

## Runtime Data

Docker stores runtime data under:

    /app/data

Mount a persistent volume at this location to preserve memory and audit data.

## Project Structure

    AtlasAIAgent/
    ├── atlas/
    │   ├── app/
    │   └── static/
    ├── tests/
    ├── requirements.txt
    ├── requirements-dev.txt
    ├── verify_all.py
    ├── run.sh
    ├── Dockerfile
    ├── .dockerignore
    └── README.md
