
import pytest

from atlas.app.agents.coder import CoderAgent


@pytest.fixture
def agent():
    return CoderAgent()


@pytest.fixture
def task():
    return {
        "id": "coder-task-001",
        "goal": "Calculate the mean of a list of numbers",
        "working_memory": {},
    }


@pytest.fixture
def step():
    return {
        "title": "Calculate mean",
        "description": "Use Python to calculate and print the mean.",
    }


def execution_result(
    ok=True,
    stdout="42\n",
    stderr="",
    returncode=0,
    timed_out=False,
):
    return {
        "ok": ok,
        "stdout": stdout,
        "stderr": stderr,
        "returncode": returncode,
        "timed_out": timed_out,
    }


def mock_dependencies(monkeypatch, agent, generate, execute, demo=False):
    monkeypatch.setattr(agent, "_generate_code", generate)
    monkeypatch.setattr(
        "atlas.app.agents.coder.run_python",
        execute,
    )
    monkeypatch.setattr(
        "atlas.app.agents.coder.is_demo",
        lambda: demo,
    )


# ==================================
# 1. Code Formatting
# ==================================

def test_clean_python_code_fence():
    code = """
```python
print(42)
```
"""

    assert CoderAgent._clean_code(code) == "print(42)"


def test_clean_plain_code():
    code = "print(42)"

    assert CoderAgent._clean_code(code) == "print(42)"


def test_validate_empty_code():
    with pytest.raises(ValueError):
        CoderAgent._validate_code("")


def test_validate_non_string_code():
    with pytest.raises(ValueError):
        CoderAgent._validate_code(None)


# ==================================
# 2. Successful Execution
# ==================================

@pytest.mark.asyncio
async def test_coder_successful_execution(
    agent, task, step, monkeypatch
):
    async def generate(context, previous_code=None, previous_error=None):
        return "print(42)"

    async def execute(code):
        assert code == "print(42)"
        return execution_result(stdout="42\n")

    mock_dependencies(
        monkeypatch, agent, generate, execute
    )

    output = await agent.run(task, step)

    assert output.agent == "coder"
    assert output.status == "success"
    assert output.content["ok"] is True
    assert output.content["code"] == "print(42)"
    assert output.content["stdout"] == "42\n"
    assert output.content["stderr"] == ""
    assert output.metadata["execution_attempts"] == 1
    assert output.metadata["correction_count"] == 0
    assert output.content["returncode"] == 0
    assert output.content["timed_out"] is False
    assert output.content["execution_records"][0]["returncode"] == 0


# ==================================
# 3. Demo Mode
# ==================================

@pytest.mark.asyncio
async def test_coder_demo_executes_statistics_script(
    agent, task, step, monkeypatch
):
    executed_code = {}

    async def generate(*args, **kwargs):
        pytest.fail("Demo mode should not call the LLM.")

    async def execute(code):
        executed_code["code"] = code

        return execution_result(
            stdout=(
                "Data source: demo sample\n"
                "Count: 7\n"
                "Mean: 22.14\n"
            )
        )

    mock_dependencies(
        monkeypatch,
        agent,
        generate,
        execute,
        demo=True,
    )

    output = await agent.run(task, step)

    assert output.status == "success"
    assert output.metadata["demo"] is True
    assert output.content["ok"] is True
    assert output.content["simulated"] is False
    assert "statistics" in executed_code["code"]
    assert "demo sample" in executed_code["code"]
    assert "demo sample" in output.content["stdout"]


@pytest.mark.asyncio
async def test_coder_demo_execution_failure(
    agent, task, step, monkeypatch
):
    async def generate(*args, **kwargs):
        pytest.fail("Demo mode should not call the LLM.")

    async def execute(code):
        return execution_result(
            ok=False,
            stderr="RuntimeError: demo failed",
        )

    mock_dependencies(
        monkeypatch,
        agent,
        generate,
        execute,
        demo=True,
    )

    output = await agent.run(task, step)

    assert output.status == "error"
    assert output.content["ok"] is False
    assert output.metadata["demo"] is True
    assert "RuntimeError" in output.content["stderr"]
    assert len(output.content["execution_records"]) == 1


# ==================================
# 4. Bounded Self-Correction
# ==================================

@pytest.mark.asyncio
async def test_coder_corrects_code_after_execution_failure(
    agent, task, step, monkeypatch
):
    generated_codes = []
    executed_codes = []

    async def generate(context, previous_code=None, previous_error=None):
        if previous_code is None:
            code = "print(undefined_variable)"
        else:
            assert previous_code == "print(undefined_variable)"
            assert "NameError" in previous_error
            code = "print(42)"

        generated_codes.append(code)
        return code

    async def execute(code):
        executed_codes.append(code)

        if len(executed_codes) == 1:
            return execution_result(
                ok=False,
                stderr="NameError: undefined_variable",
            )

        return execution_result(stdout="42\n")

    mock_dependencies(
        monkeypatch, agent, generate, execute
    )

    output = await agent.run(task, step)

    assert output.status == "success"
    assert executed_codes == [
        "print(undefined_variable)",
        "print(42)",
    ]
    assert len(generated_codes) == 2
    assert output.metadata["correction_count"] == 1
    assert output.metadata["execution_attempts"] == 2
    assert len(output.content["execution_records"]) == 2


@pytest.mark.asyncio
async def test_coder_does_not_correct_more_than_once(
    agent, task, step, monkeypatch
):
    generated_count = 0
    execution_count = 0

    async def generate(context, previous_code=None, previous_error=None):
        nonlocal generated_count
        generated_count += 1
        return f"raise ValueError('failure {generated_count}')"

    async def execute(code):
        nonlocal execution_count
        execution_count += 1

        return execution_result(
            ok=False,
            stderr="ValueError: execution failed",
        )

    mock_dependencies(
        monkeypatch, agent, generate, execute
    )

    output = await agent.run(task, step)

    assert output.status == "error"
    assert generated_count == 2
    assert execution_count == 2
    assert output.metadata["correction_count"] == 1
    assert output.metadata["execution_attempts"] == 2


# ==================================
# 5. Failure Records and Fallback
# ==================================

@pytest.mark.asyncio
async def test_coder_preserves_final_execution_failure(
    agent, task, step, monkeypatch
):
    async def generate(context, previous_code=None, previous_error=None):
        return "raise ValueError('bad input')"

    async def execute(code):
        return execution_result(
            ok=False,
            stdout="partial output\n",
            stderr="ValueError: bad input",
            returncode=1,
        )

    mock_dependencies(
        monkeypatch, agent, generate, execute
    )

    output = await agent.run(task, step)

    assert output.status == "error"
    assert output.content["ok"] is False
    assert output.content["code"] == "raise ValueError('bad input')"
    assert output.content["stdout"] == "partial output\n"
    assert output.content["stderr"] == "ValueError: bad input"

    assert len(output.content["execution_records"]) == 2
    assert all(
        record["ok"] is False
        for record in output.content["execution_records"]
        if isinstance(record.get("attempt"), int)
    )

    assert (
        "Code execution failed; the following is a written answer"
        in output.content["message"]
    )
    assert output.content["returncode"] == 1
    assert output.content["timed_out"] is False


@pytest.mark.asyncio
async def test_coder_generation_failure_does_not_execute(
    agent, task, step, monkeypatch
):
    async def generate(context, previous_code=None, previous_error=None):
        raise RuntimeError("LLM unavailable")

    async def execute(code):
        pytest.fail("Code should not execute after generation failure.")

    mock_dependencies(
        monkeypatch, agent, generate, execute
    )

    output = await agent.run(task, step)

    assert output.status == "error"
    assert output.content["ok"] is False
    assert output.content["code"] is None
    assert output.content["execution_records"] == []
    assert output.metadata["generation_error"] == "RuntimeError"


@pytest.mark.asyncio
async def test_coder_preserves_failure_when_correction_generation_fails(
    agent, task, step, monkeypatch
):
    async def generate(context, previous_code=None, previous_error=None):
        if previous_code is None:
            return "print(undefined_variable)"

        raise RuntimeError("Correction model unavailable")

    async def execute(code):
        return execution_result(
            ok=False,
            stderr="NameError: undefined_variable",
        )

    mock_dependencies(
        monkeypatch, agent, generate, execute
    )

    output = await agent.run(task, step)

    assert output.status == "error"
    assert output.content["ok"] is False
    assert len(output.content["execution_records"]) == 2

    first_record = output.content["execution_records"][0]
    second_record = output.content["execution_records"][1]

    assert first_record["ok"] is False
    assert second_record["attempt"] == "correction_generation"
    assert second_record["ok"] is False
    assert output.metadata["correction_count"] == 1


# ==================================
# 6. Provider Initialization Failure
# ==================================

@pytest.mark.asyncio
async def test_coder_handles_provider_initialization_failure(
    agent, task, step, monkeypatch
):
    def fail_is_demo():
        raise RuntimeError("Provider initialization failed")

    async def generate(*args, **kwargs):
        pytest.fail("Generation should not be attempted.")

    async def execute(code):
        pytest.fail("Execution should not be attempted.")

    monkeypatch.setattr(
        "atlas.app.agents.coder.is_demo",
        fail_is_demo,
    )
    monkeypatch.setattr(agent, "_generate_code", generate)
    monkeypatch.setattr(
        "atlas.app.agents.coder.run_python",
        execute,
    )

    output = await agent.run(task, step)

    assert output.status == "error"
    assert output.content["ok"] is False
    assert output.content["execution_records"] == []
    assert output.metadata["error"] == "RuntimeError"
