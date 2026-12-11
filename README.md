# AtlasAIAgent

**A Multi-Agent AI Orchestration Platform with Human-in-the-Loop Approval, Tool Execution, and Verification**

AtlasAIAgent is a Python-based multi-agent system that turns user requests into structured execution workflows. It coordinates specialized AI agents to plan tasks, perform research, execute Python code, enforce safety policies, and independently verify results.

Built with FastAPI and asynchronous Python, the platform focuses on reliable agent collaboration, controlled execution, failure handling, and transparent task progress.

## Key Features

- **Multi-Agent Orchestration:** Coordinates Planner, Browser, Coder, Safety, and Verifier agents through a centralized orchestrator.
- **Structured Planning:** Converts natural-language requests into validated, executable task plans.
- **Human-in-the-Loop Approval:** Pauses high-risk workflows for explicit approval before protected actions can execute.
- **Web Research:** Searches the web, retrieves pages, tracks sources, and produces cited research results.
- **Python Code Execution:** Executes generated Python code in a subprocess and captures stdout, stderr, exit codes, and timeout status.
- **Independent Verification:** Checks execution results and supports bounded rework when verification fails.
- **Failure Handling:** Handles provider errors, partial tool failures, retries, and approval timeouts explicitly.
- **Real-Time Updates:** Streams task progress and agent events to the frontend using Server-Sent Events (SSE).
- **Auditability and Memory:** Maintains task history, audit records, and episodic summaries.

## Architecture

![alt text](image.png)

### Agent Responsibilities

| Component | Responsibility |
|---|---|
| Planner | Converts user requests into structured execution plans |
| Safety | Evaluates task risk and determines whether approval is required |
| Browser | Performs web searches, retrieves pages, and tracks source references |
| Coder | Generates and executes Python code |
| Verifier | Evaluates execution results and determines whether rework is needed |
| Orchestrator | Manages agent coordination, task state, execution flow, retries, and verification |

## Workflow

A typical task follows this lifecycle:

1. **Request:** The user submits a natural-language task.
2. **Planning:** The Planner generates a structured execution plan.
3. **Safety Assessment:** The Safety agent evaluates the planned actions.
4. **Approval:** If required, execution pauses until the user approves or denies the task.
5. **Execution:** The Orchestrator dispatches each planned step to the appropriate agent.
6. **Verification:** The Verifier evaluates the completed workflow.
7. **Rework:** If verification fails and rework is available, the Orchestrator uses the feedback to retry relevant steps.
8. **Completion:** The task finishes with a completed or failed status, with execution details retained.

## Engineering Highlights

### Centralized Orchestration

A centralized orchestrator manages task lifecycle and agent coordination. This keeps execution state, approval decisions, retries, and verification logic in one place instead of distributing workflow control across individual agents.

### Safe Execution Boundaries

High-risk tasks can require human approval before protected steps begin. Denial and approval timeout paths terminate the workflow without executing those protected steps.

### Bounded Retry and Rework

The system uses bounded retries for recoverable execution failures and bounded verification-driven rework. This prevents uncontrolled retry loops and makes failure behavior easier to inspect.

### Explicit Failure States

Tool and provider failures are represented explicitly. Browser failures can preserve partial research results, while provider configuration and authentication failures are not silently treated as successful demo responses.

### Observable Execution

Task events are streamed to the frontend through SSE. Execution results, verification outcomes, and audit records provide visibility into how a task was processed.

## Technology Stack

- **Language:** Python
- **Backend:** FastAPI, Pydantic, asyncio
- **AI Integration:** LLM provider APIs
- **Agent Architecture:** Planner, Browser, Coder, Safety, Verifier
- **Execution:** Python subprocess
- **Frontend:** HTML, CSS, JavaScript
- **Real-Time Communication:** Server-Sent Events (SSE)
- **Testing:** pytest
- **Deployment:** Docker

## Getting Started

### Prerequisites

- Python 3.11 or later
- Git
- An LLM provider API key for live model execution

### 1. Clone the repository

```bash
git clone https://github.com/YOUR_USERNAME/AtlasAIAgent.git
cd AtlasAIAgent
```

### 2. Create a virtual environment

```bash
python -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure environment variables

Create your local environment file:

```bash
cp .env.example .env
```

Configure the provider credentials and application settings supported by your environment.

Keep API keys in `.env`. Do not commit secrets to version control.

### 5. Start the application

```bash
./run.sh
```

Once the server starts, open:

- Application: http://localhost:8001
- API documentation: http://localhost:8001/docs

## Example Use Cases

### 1. Research Workflow

Submit a research request. The Planner creates a research plan, the Browser gathers information, and the Verifier evaluates the resulting workflow.

### 2. Python Computation

Example request:

```text
Calculate the mean and median of [10, 20, 20, 30, 40, 15, 20] using Python statistics.
```

The system generates Python code, executes it, captures the execution output, and verifies the result.

### 3. Human Approval Workflow

Submit a task that requires approval. The system pauses before executing protected steps and waits for the user's decision.

- Approval allows the workflow to continue.
- Denial terminates the workflow.
- Timeout prevents protected execution from starting.

## Testing

The project has been validated with:

| Check | Result |
|---|---:|
| Project-level verification checks | 21 passed |
| Automated pytest tests | 230 passed |
| Python compilation | Passed |
| JavaScript syntax validation | Passed |

Run the test suite:

```bash
python -m pytest tests -q
```

Run project-level verification:

```bash
python verify_all.py
```

Compile Python source:

```bash
python -m compileall -q atlas
```

Validate frontend JavaScript:

```bash
node --check atlas/static/app.js
```

## Project Structure

```text
AtlasAIAgent/
├── atlas/
│   ├── app/
│   │   ├── agents/
│   │   │   ├── planner.py
│   │   │   ├── browser.py
│   │   │   ├── coder.py
│   │   │   ├── safety.py
│   │   │   └── verifier.py
│   │   ├── orchestrator.py
│   │   ├── models.py
│   │   └── ...
│   └── static/
│       ├── app.js
│       ├── index.html
│       └── styles.css
├── tests/
├── verify_all.py
├── requirements.txt
├── Dockerfile
└── README.md
```

## Future Improvements

- Add more tool integrations and specialized agents.
- Expand sandboxing and resource limits for code execution.
- Improve evaluation datasets and automated agent-quality benchmarks.
- Add richer workflow observability and performance metrics.
- Support additional model providers and configurable routing strategies.

![alt text](image-1.png)
![alt text](image-2.png)