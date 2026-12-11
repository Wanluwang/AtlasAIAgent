
"use strict";

// ==========================================
// DOM Elements
// ==========================================

const elements = {
    connectionStatus: document.getElementById("connection-status"),
    llmMode: document.getElementById("llm-mode"),

    goalInput: document.getElementById("goal-input"),
    autoApprove: document.getElementById("auto-approve"),
    runTaskBtn: document.getElementById("run-task-btn"),
    taskMessage: document.getElementById("task-message"),

    activeGoal: document.getElementById("active-goal"),
    taskId: document.getElementById("task-id"),
    taskStatus: document.getElementById("task-status"),

    stepList: document.getElementById("step-list"),

    
    riskScore: document.getElementById("risk-score"),
    ruleScore: document.getElementById("rule-score"),
    modelScore: document.getElementById("model-score"),
    assessmentStatus: document.getElementById("assessment-status"),
    approvalRequired: document.getElementById("approval-required"),
    modelError: document.getElementById("model-error"),
    riskFactors: document.getElementById("risk-factors"),


    approvalPanel: document.getElementById("approval-panel"),
    approvalMessage: document.getElementById("approval-message"),
    approveBtn: document.getElementById("approve-btn"),
    denyBtn: document.getElementById("deny-btn"),

    answerPanel: document.getElementById("answer-panel"),
    answerContent: document.getElementById("answer-content"),

    activityStream: document.getElementById("activity-stream"),
    finalReport: document.getElementById("final-report"),
    episodicSummaries: document.getElementById("episodic-summaries"),
};

// ==========================================
// Application State
// ==========================================

const state = {
    currentTaskId: null,
    currentTask: null,
    eventSource: null,
    approvalPending: false,
    submittingApproval: false,
};

// ==========================================
// Constants
// ==========================================

const TERMINAL_STATUSES = new Set([
    "completed",
    "failed",
    "denied",
]);

const AGENT_NAMES = [
    "planner",
    "browser",
    "coder",
    "safety",
    "verifier",
];

// ==========================================
// Safe DOM Helpers
// ==========================================

function setText(element, value) {
    element.textContent =
        value === null || value === undefined
            ? ""
            : String(value);
}

function createTextElement(tagName, value, className = "") {
    const element = document.createElement(tagName);

    if (className) {
        element.className = className;
    }

    setText(element, value);

    return element;
}

function clearElement(element) {
    element.replaceChildren();
}


function addActivity(message, eventType = "info") {
    const item = document.createElement("div");
    item.className = `activity-item activity-${eventType}`;

    const timestamp = createTextElement(
        "time",
        new Date().toLocaleTimeString()
    );

    const content = createTextElement("p", message);

    item.appendChild(timestamp);
    item.appendChild(content);

    elements.activityStream.appendChild(item);

    // Keep the activity stream bounded.
    while (elements.activityStream.children.length > 200) {
        elements.activityStream.firstElementChild.remove();
    }

    elements.activityStream.scrollTop =
        elements.activityStream.scrollHeight;
}


// ==========================================
// REST API
// ==========================================

async function apiRequest(url, options = {}) {
    const response = await fetch(url, {
        ...options,
        headers: {
            "Content-Type": "application/json",
            ...options.headers,
        },
    });

    const data = await response.json().catch(() => ({}));

    if (!response.ok) {
        throw new Error(
            data.detail || `Request failed: HTTP ${response.status}`
        );
    }

    return data;
}


// ==========================================
// Create Task
// ==========================================

async function createTask(goal, autoApprove) {
    return await apiRequest("/api/tasks", {
        method: "POST",
        body: JSON.stringify({
            goal: goal,
            auto_approve: autoApprove,
            approval_timeout: 300,
        }),
    });
}


// ==========================================
// Get Task Snapshot
// ==========================================

async function fetchTask(taskId) {
    return await apiRequest(
        `/api/tasks/${encodeURIComponent(taskId)}`
    );
}


// ==========================================
// Load Episodic Memory
// ==========================================

async function loadEpisodicMemory() {
    try {
        const memories = await apiRequest(
            "/api/memory/episodic?limit=20"
        );

        renderEpisodicMemory(memories);

    } catch (error) {
        console.error("Failed to load episodic memory:", error);

        setText(
            elements.episodicSummaries,
            `Unable to load episodic memory: ${error.message}`
        );
    }
}

// ==========================================
// Health Check and LLM Mode
// ==========================================

async function loadHealth() {
    try {
        const health = await apiRequest("/api/health");

        const mode = health.llm?.mode || "offline";
        const provider = health.llm?.provider || "unknown";

        const modeLabels = {
            demo: "Demo",
            live: "Live",
            offline: "Offline",
        };

        setText(
            elements.llmMode,
            `${modeLabels[mode] || "Offline"} (${provider})`
        );

        elements.llmMode.className = `mode-${mode}`;

        if (health.status !== "healthy") {
            setText(elements.connectionStatus, "Degraded");
        }

    } catch (error) {
        console.error("Health check failed:", error);

        setText(elements.llmMode, "Offline");
        elements.llmMode.className = "mode-offline";

        setText(elements.connectionStatus, "Offline");
    }
}


// ==========================================
// Render Episodic Memory
// ==========================================


function renderEpisodicMemory(memories) {
    clearElement(elements.episodicSummaries);

    if (!Array.isArray(memories) || memories.length === 0) {
        elements.episodicSummaries.appendChild(
            createTextElement("p", "No episodic memories yet.")
        );
        return;
    }

    for (const memory of memories) {
        const card = document.createElement("div");
        card.className = "memory-item";

        card.appendChild(
            createTextElement("strong", memory.goal)
        );

        card.appendChild(
            createTextElement("p", `Outcome: ${memory.outcome}`)
        );

        card.appendChild(
            createTextElement("p", memory.summary)
        );

        card.appendChild(
            createTextElement(
                "small",
                memory.timestamp
                    ? new Date(memory.timestamp).toLocaleString()
                    : ""
            )
        );

        elements.episodicSummaries.appendChild(card);
    }
}



function renderSteps(steps) {
    clearElement(elements.stepList);

    if (!Array.isArray(steps) || steps.length === 0) {
        elements.stepList.appendChild(
            createTextElement("p", "No execution plan available yet.")
        );
        return;
    }

    for (const step of steps) {
        const card = document.createElement("div");
        card.className = `step-item step-${step.status || "pending"}`;

        card.appendChild(
            createTextElement("strong", step.title)
        );

        card.appendChild(
            createTextElement("span", `Agent: ${step.agent}`)
        );

        card.appendChild(
            createTextElement("span", `Status: ${step.status}`)
        );

        card.appendChild(
            createTextElement("p", step.description)
        );

        if (step.error) {
            card.appendChild(
                createTextElement("p", `Error: ${step.error}`)
            );
        }

        const output = step.output;
        const isCoder =
            step.agent?.toLowerCase() === "coder";

        const executionOutput =
            output?.content &&
            typeof output.content === "object"
                ? output.content
                : output;
        
        if (isCoder && output && typeof output === "object") {
            // Actual Python process status.
            const executionStatus =
                executionOutput?.timed_out === true
                    ? "Timed Out"
                    : executionOutput?.returncode === 0
                        ? "Succeeded"
                        : executionOutput?.returncode !== null &&
                        executionOutput?.returncode !== undefined
                            ? "Failed"
                            : "Not Available";

            card.appendChild(
                createTextElement(
                    "strong",
                    `Execution Status: ${executionStatus}`
                )
            );

            card.appendChild(
                createTextElement(
                    "span",
                    `Process Exit Code: ${
                        executionOutput?.returncode === null ||
                        executionOutput?.returncode === undefined
                            ? "N/A"
                            : executionOutput.returncode
                    }`
                )
            );

            if (executionOutput?.timed_out === true) {
                card.appendChild(
                    createTextElement(
                        "p",
                        "Execution exceeded its timeout and the process was terminated."
                    )
                );
            }

            // Python execution result.
            if (executionOutput?.stdout) {
                card.appendChild(
                    createTextElement("strong", "Execution Result")
                );

                const stdout = createTextElement(
                    "pre",
                    executionOutput.stdout
                );

                stdout.className = "step-output";
                card.appendChild(stdout);
            }

            // Generated Python code.
            if (executionOutput?.code) {
                card.appendChild(
                    createTextElement("strong", "Generated Python Code")
                );

                const code = createTextElement(
                    "pre",
                    executionOutput.code
                );

                code.className = "step-output";
                card.appendChild(code);
            }

            // Full execution history.
            if (Array.isArray(executionOutput?.execution_records)) {
                const details = document.createElement("details");

                details.appendChild(
                    createTextElement("summary", "Execution Details")
                );

                const records = createTextElement(
                    "pre",
                    JSON.stringify(
                        executionOutput.execution_records,
                        null,
                        2
                    )
                );

                records.className = "step-output";
                details.appendChild(records);
                card.appendChild(details);
            }

        } else if (output && Object.keys(output).length > 0) {
            const content = output.content;

            if (content && typeof content === "object" && content.report) {
                card.appendChild(
                    createTextElement("strong", "Research Report")
                );

                const report = createTextElement(
                    "pre",
                    content.report
                );

                report.className = "step-output";
                card.appendChild(report);

                if (content.simulated === true) {
                    card.appendChild(
                        createTextElement(
                            "strong",
                            "DEMO MODE — SIMULATED OUTPUT"
                        )
                    );
                }
            } else {
                const outputElement = createTextElement(
                    "pre",
                    JSON.stringify(output, null, 2)
                );

                outputElement.className = "step-output";
                card.appendChild(outputElement);
            }
        }

        elements.stepList.appendChild(card);
    }
}


function renderRiskAssessment(assessment) {
    if (!assessment) {
        setText(elements.riskScore, "Not assessed");
        setText(elements.ruleScore, "—");
        setText(elements.modelScore, "—");
        setText(elements.assessmentStatus, "—");
        setText(elements.approvalRequired, "—");
        setText(elements.modelError, "None");
        clearElement(elements.riskFactors);
        return;
    }

    const score = Math.round(assessment.score * 100);
    const level = assessment.level || "unknown";

    setText(
        elements.riskScore,
        `${score}% (${level.toUpperCase()})`
    );

    setText(
        elements.ruleScore,
        assessment.rule_score !== null && assessment.rule_score !== undefined
            ? `${assessment.rule_score}/100`
            : "Unavailable"
    );

    setText(
        elements.modelScore,
        assessment.model_score !== null && assessment.model_score !== undefined
            ? `${assessment.model_score}/100`
            : "Unavailable"
    );

    setText(
        elements.assessmentStatus,
        assessment.assessment_complete
            ? "Complete"
            : "Incomplete"
    );

    setText(
        elements.approvalRequired,
        assessment.requires_approval ? "Yes" : "No"
    );

    setText(
        elements.modelError,
        assessment.model_error || "None"
    );

    clearElement(elements.riskFactors);

    const reasons = assessment.reasons || [];

    if (reasons.length === 0) {
        elements.riskFactors.appendChild(
            createTextElement("p", "No risk factors reported.")
        );
        return;
    }

    for (const reason of reasons) {
        elements.riskFactors.appendChild(
            createTextElement("p", `• ${reason}`)
        );
    }
}


function renderAgents(snapshot) {
    const steps = snapshot.steps || [];
    const taskStatus = snapshot.status;

    const agentStatuses = {
        planner: "Waiting",
        browser: "Waiting",
        coder: "Waiting",
        safety: "Waiting",
        verifier: "Waiting",
    };

    // Planner status.
    if (taskStatus === "planning" && steps.length === 0) {
        agentStatuses.planner = "Running";
    } else if (steps.length > 0) {
        agentStatuses.planner = "Completed";
    }

    // Safety status.
    if (snapshot.risk_assessment) {
        agentStatuses.safety = "Completed";
    } else if (taskStatus === "planning" && steps.length > 0) {
        agentStatuses.safety = "Running";
    }

    // Browser and Coder statuses come from actual plan steps.
    for (const agent of ["browser", "coder"]) {
        const agentSteps = steps.filter(
            (step) => step.agent?.toLowerCase() === agent
        );

        if (agentSteps.some((step) => step.status === "running")) {
            agentStatuses[agent] = "Running";
        } else if (agentSteps.some((step) => step.status === "failed")) {
            agentStatuses[agent] = "Failed";
        } else if (
            agentSteps.length > 0 &&
            agentSteps.every((step) =>
                ["done", "skipped"].includes(step.status)
            )
        ) {
            agentStatuses[agent] = "Completed";
        }
    }

    // Verifier status.
    const verification = snapshot.verification || {};

    if (taskStatus === "verifying") {
        agentStatuses.verifier = "Running";
    } else if (
        verification.verification_mode === "demo_rule_based" &&
        verification.passed === true
    ) {
        agentStatuses.verifier = "Completed (Demo)";
    } else if (snapshot.verified === true) {
        agentStatuses.verifier = "Completed";
    } else if (
        verification.passed === false ||
        (snapshot.verified === false && taskStatus === "failed")
    ) {
        agentStatuses.verifier = "Failed";
    }

    // Update the five Agent cards.
    document.querySelectorAll(".agent-card").forEach((card) => {
        const agent = card.dataset.agent;
        const statusElement = card.querySelector(".agent-status");

        if (!agentStatuses.hasOwnProperty(agent) || !statusElement) {
            return;
        }

        const status = agentStatuses[agent];

        setText(statusElement, status);

        const statusClass = status
            .toLowerCase()
            .replace(/[^a-z0-9-]+/g, "-");

        statusElement.className = `agent-status status-${statusClass}`;
    });
}
// ==========================================
// Render Atlas's Answer
// ==========================================

function renderAnswer(snapshot) {
    clearElement(elements.answerContent);

    if (snapshot.status !== "completed" || !snapshot.result) {
        elements.answerContent.appendChild(
            createTextElement(
                "p",
                "Atlas's answer will appear here after task completion.",
                "empty-state"
            )
        );
        return;
    }

    const result = snapshot.result;
    const verification = snapshot.verification || {};

    const isSimulated =
        result.simulated === true ||
        verification.simulated === true ||
        result.verification_mode === "demo_rule_based" ||
        verification.verification_mode === "demo_rule_based";

    if (isSimulated) {
        elements.answerContent.appendChild(
            createTextElement(
                "p",
                "DEMO MODE — SIMULATED OUTPUT",
                "demo-warning"
            )
        );

        elements.answerContent.appendChild(
            createTextElement(
                "p",
                "This content is simulated. No live sources were retrieved, and the research has not been fact-checked."
            )
        );
    }

    const answer = result.answer || result.summary;

    if (answer) {
        elements.answerContent.appendChild(
            createTextElement("p", answer)
        );
    }

    if (result.code) {
        elements.answerContent.appendChild(
            createTextElement("h3", "Generated Code")
        );

        const code = createTextElement("pre", result.code);
        code.className = "step-output";
        elements.answerContent.appendChild(code);
    }

    if (result.stdout) {
        elements.answerContent.appendChild(
            createTextElement("h3", "Execution Result")
        );

        const output = createTextElement("pre", result.stdout);
        output.className = "step-output";
        elements.answerContent.appendChild(output);
    }

    if (!answer && !result.code && !result.stdout) {
        elements.answerContent.appendChild(
            createTextElement(
                "p",
                "The task completed, but no final answer was produced."
            )
        );
    }
}

function renderSnapshot(snapshot) {
    if (!snapshot) return;

    // Save the latest task snapshot.
    state.currentTask = snapshot;
    state.currentTaskId = snapshot.task_id;

    // Task information.
    setText(elements.activeGoal, snapshot.goal || "No task selected");
    setText(elements.taskId, snapshot.task_id || "—");
    setText(elements.taskStatus, snapshot.status || "Unknown");
    // Atlas's Answer.
    renderAnswer(snapshot);
    // Execution plan.
    renderSteps(snapshot.steps || []);

    // Planner fallback warning.
    const plannerMetadata = snapshot.planner_metadata || {};

    if (plannerMetadata.fallback === true) {
        const warning = createTextElement(
            "p",
            `Planner Fallback: ${plannerMetadata.fallback_reason || "The original plan could not be generated."}`
        );

        warning.className = "error-message";
        elements.finalReport.appendChild(warning);
    }

    // Agent statuses.
    renderAgents(snapshot);


    // Risk assessment.
    renderRiskAssessment(snapshot.risk_assessment);

    // Final report.
    clearElement(elements.finalReport);

    if (snapshot.status === "completed" && snapshot.result) {
        elements.finalReport.appendChild(
            createTextElement("h3", "Task Completed")
        );

        if (snapshot.result.summary) {
            elements.finalReport.appendChild(
                createTextElement("p", snapshot.result.summary)
            );
        }

        const verification = snapshot.verification || {};

        if (
            verification.verification_mode === "demo_rule_based" ||
            snapshot.result.simulated === true ||
            verification.simulated === true
        ) {
            elements.finalReport.appendChild(
                createTextElement(
                    "p",
                    `Demo Workflow Check: ${verification.passed ? "Passed" : "Failed"}`
                )
            );

            elements.finalReport.appendChild(
                createTextElement(
                    "p",
                    "SIMULATED — Research content was not fact-checked."
                )
            );
        } else if (
            verification.verification_mode ===
            "python_execution_rule_based"
        ) {
            elements.finalReport.appendChild(
                createTextElement(
                    "p",
                    `Python Execution Verification: ${
                        verification.passed ? "Passed" : "Failed"
                    }`
                )
            );

            elements.finalReport.appendChild(
                createTextElement(
                    "p",
                    verification.notes ||
                    "Results were checked against independent calculations."
                )
            );
        } else if (
            verification.verification_mode === "demo_rule_based"
        ) {
            elements.finalReport.appendChild(
                createTextElement(
                    "p",
                    `Demo Workflow Check: ${
                        verification.passed ? "Passed" : "Failed"
                    }`
                )
            );

            elements.finalReport.appendChild(
                createTextElement(
                    "p",
                    "SIMULATED — Research content was not fact-checked."
                )
            );
        } else if (snapshot.verified === true) {
            elements.finalReport.appendChild(
                createTextElement(
                    "p",
                    "Fact Verification: Passed"
                )
            );
        } else if (snapshot.verified === false) {
            elements.finalReport.appendChild(
                createTextElement(
                    "p",
                    "Fact Verification: Not passed"
                )
            );
        }
    } else if (snapshot.status === "failed") {
        elements.finalReport.appendChild(
            createTextElement("p", `Task failed: ${snapshot.error || "Unknown error"}`)
        );
    } else if (snapshot.status === "denied") {
        elements.finalReport.appendChild(
            createTextElement("p", "Task was denied or approval timed out.")
        );
    } else {
        elements.finalReport.appendChild(
            createTextElement("p", "Waiting for task completion...")
        );
    }

    // Restore human approval state.
    renderApproval(snapshot);
}

function renderApproval(snapshot) {
    const pending =
        snapshot.status === "awaiting_approval" &&
        snapshot.approved === null;

    state.approvalPending = pending;

    elements.approvalPanel.hidden = !pending;

    elements.approveBtn.disabled =
        !pending || state.submittingApproval;

    elements.denyBtn.disabled =
        !pending || state.submittingApproval;

    if (pending) {
        setText(
            elements.approvalMessage,
            "This task requires your approval before execution."
        );
    } else if (snapshot.approved === true) {
        setText(elements.approvalMessage, "Task approved.");
    } else if (snapshot.approved === false) {
        setText(elements.approvalMessage, "Task denied.");
    } else {
        setText(elements.approvalMessage, "");
    }
}

async function submitApproval(approved) {
    if (!state.currentTaskId || !state.approvalPending) {
        return;
    }

    if (state.submittingApproval) {
        return;
    }

    state.submittingApproval = true;

    elements.approveBtn.disabled = true;
    elements.denyBtn.disabled = true;

    setText(
        elements.approvalMessage,
        "Submitting your decision..."
    );

    try {
        await apiRequest(
            `/api/tasks/${encodeURIComponent(state.currentTaskId)}/approval`,
            {
                method: "POST",
                body: JSON.stringify({
                    approved: approved,
                    reason: approved
                        ? "Approved by human reviewer"
                        : "Denied by human reviewer",
                }),
            }
        );

        addActivity(
            approved
                ? "Human approval granted."
                : "Human approval denied."
        );

        const snapshot = await fetchTask(state.currentTaskId);
        renderSnapshot(snapshot);

    } catch (error) {
        console.error("Approval request failed:", error);

        setText(
            elements.approvalMessage,
            `Approval request failed: ${error.message}`
        );

        // Keep the approval panel available for retry.
        elements.approvalPanel.hidden = false;
        state.approvalPending = true;

    } finally {
        state.submittingApproval = false;

        elements.approveBtn.disabled = !state.approvalPending;
        elements.denyBtn.disabled = !state.approvalPending;
    }
}

async function handleCreateTask() {
    const goal = elements.goalInput.value.trim();

    if (!goal) {
        setText(elements.taskMessage, "Please enter a task goal.");
        return;
    }

    elements.runTaskBtn.disabled = true;
    setText(elements.taskMessage, "Creating task...");

    try {
        // Stop the previous task's event stream.
        if (state.eventSource) {
            state.eventSource.close();
            state.eventSource = null;
        }

        state.currentTaskId = null;
        state.currentTask = null;
        state.approvalPending = false;

        clearElement(elements.activityStream);
        clearElement(elements.finalReport);

        // Reset Atlas's Answer.
        clearElement(elements.answerContent);
        elements.answerContent.appendChild(
            createTextElement(
                "p",
                "Atlas's answer will appear here after task completion.",
                "empty-state"
            )
        );

        const result = await createTask(
            goal,
            elements.autoApprove.checked
        );

        state.currentTaskId = result.task_id;

        setText(
            elements.taskMessage,
            `Task created successfully: ${result.task_id}`
        );

        addActivity("Task submitted successfully.");

        // Load the initial server snapshot.
        const snapshot = await fetchTask(result.task_id);
        renderSnapshot(snapshot);

        connectTaskEvents(result.task_id);

    } catch (error) {
        console.error("Failed to create task:", error);

        setText(
            elements.taskMessage,
            `Failed to create task: ${error.message}`
        );

    } finally {
        elements.runTaskBtn.disabled = false;
    }
}

function handleServerEvent(eventName, event) {
    
    if (eventName === "stream.end") {
        const source = state.eventSource;
        const taskId = state.currentTaskId;

        if (source) {
            source.close();

            if (state.eventSource === source) {
                state.eventSource = null;
            }
        }

        if (taskId) {
            fetchTask(taskId)
                .then((snapshot) => {
                    // Ignore results belonging to an older task.
                    if (state.currentTaskId !== taskId) return;

                    renderSnapshot(snapshot);
                })
                .catch((error) => {
                    console.error("Final snapshot failed:", error);
                })
                .finally(() => {
                    if (state.currentTaskId === taskId) {
                        loadEpisodicMemory();
                        setText(elements.connectionStatus, "Disconnected");
                    }
                });
        }

        return;
    }


    let payload;

    try {
        payload = JSON.parse(event.data);
    } catch (error) {
        console.error(`Invalid SSE event: ${eventName}`, error);
        return;
    }

    if (eventName === "snapshot") {
        renderSnapshot(payload);
        addActivity("Task snapshot received.");
        return;
    }

    if (payload.message) {
        addActivity(payload.message, eventName);
    }

    // Refresh authoritative state after meaningful changes.
    const refreshEvents = new Set([
        "plan_created",
        "risk_assessment_completed",
        "status_changed",
        "step_attempt_started",
        "step_completed",
        "step_attempt_failed",
        "step_retry_scheduled",
        "step_failed",
        "rework_started",
        "verification_completed",
        "verification_failed",
        "approval_decision",
        "task_terminated",
    ]);

    if (refreshEvents.has(eventName) && state.currentTaskId) {
        fetchTask(state.currentTaskId)
            .then(renderSnapshot)
            .catch((error) => {
                console.error("Snapshot refresh failed:", error);
            });
    }
}

function connectTaskEvents(taskId) {
    if (state.eventSource) {
        state.eventSource.close();
    }

    const source = new EventSource(
        `/api/tasks/${encodeURIComponent(taskId)}/events`
    );

    state.eventSource = source;

    setText(elements.connectionStatus, "Connecting...");

    source.onopen = () => {
        setText(elements.connectionStatus, "Connected");
    };

    source.onerror = () => {
        // EventSource automatically attempts to reconnect.
        setText(elements.connectionStatus, "Reconnecting...");
    };

    const eventNames = [
        "snapshot",
        "plan_created",
        "risk_assessment_started",
        "risk_assessment_completed",
        "approval_auto_granted",
        "approval_timeout",
        "status_changed",
        "step_attempt_started",
        "step_completed",
        "step_attempt_failed",
        "step_retry_scheduled",
        "step_failed",
        "verification_completed",
        "rework_started",
        "verification_failed",
        "approval_decision",
        "task_created",
        "task_terminated",
        "stream.end",
    ];

    for (const eventName of eventNames) {
        source.addEventListener(eventName, (event) => {
            // Ignore events from an old task connection.
            if (state.eventSource !== source) return;

            handleServerEvent(eventName, event);
        });
    }
}


// ==========================================
// Initialization
// ==========================================

function initializeDashboard() {
    console.log("Atlas Dashboard initialized.");
    loadHealth();
    loadEpisodicMemory();

    setText(elements.connectionStatus, "Connecting...");
    setText(elements.taskStatus, "Idle");

    elements.runTaskBtn.disabled = false;
    elements.approveBtn.disabled = true;
    elements.denyBtn.disabled = true;
    elements.approveBtn.addEventListener("click", () => {
        submitApproval(true);
    });

    elements.denyBtn.addEventListener("click", () => {
        submitApproval(false);
    });
    elements.runTaskBtn.addEventListener("click", handleCreateTask);
    document.querySelectorAll("[data-goal]").forEach((button) => {
        button.addEventListener("click", () => {
            elements.goalInput.value = button.dataset.goal;
            elements.goalInput.focus();
        });
    });
}

initializeDashboard();
