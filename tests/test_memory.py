
import pytest
import asyncio
from atlas.app.memory import MemoryManager


@pytest.fixture
def memory(tmp_path):
    return MemoryManager(
        episodic_file=tmp_path / "episodic_memory.json"
    )


@pytest.mark.asyncio
async def test_working_write_and_read(memory):
    note = await memory.working_write(
        task_id="task-1",
        agent="browser",
        content="Found three useful sources.",
    )

    assert note["agent"] == "browser"
    assert note["content"] == "Found three useful sources."
    assert "timestamp" in note

    notes = await memory.working_read("task-1")

    assert len(notes) == 1
    assert notes[0]["content"] == "Found three useful sources."


@pytest.mark.asyncio
async def test_working_memory_isolated_by_task_id(memory):
    await memory.working_write(
        "task-1", "browser", "Task 1 information"
    )
    await memory.working_write(
        "task-2", "coder", "Task 2 information"
    )

    task1_notes = await memory.working_read("task-1")
    task2_notes = await memory.working_read("task-2")

    assert len(task1_notes) == 1
    assert len(task2_notes) == 1

    assert task1_notes[0]["content"] == "Task 1 information"
    assert task2_notes[0]["content"] == "Task 2 information"


@pytest.mark.asyncio
async def test_working_note_length_is_limited(memory):
    long_content = "A" * 3000

    note = await memory.working_write(
        "task-1",
        "browser",
        long_content,
    )

    assert len(note["content"]) == 2000


@pytest.mark.asyncio
async def test_working_read_limit(memory):
    for index in range(15):
        await memory.working_write(
            "task-1",
            "browser",
            f"Note {index}",
        )

    notes = await memory.working_read(
        "task-1",
        limit=5,
    )

    assert len(notes) == 5
    assert notes[0]["content"] == "Note 10"
    assert notes[-1]["content"] == "Note 14"


@pytest.mark.asyncio
async def test_working_context_limits_notes(memory):
    for index in range(15):
        await memory.working_write(
            "task-1",
            "browser",
            f"Note {index}",
        )

    context = await memory.working_context(
        "task-1",
        max_notes=3,
    )

    assert "Note 12" in context
    assert "Note 13" in context
    assert "Note 14" in context
    assert "Note 11" not in context


@pytest.mark.asyncio
async def test_working_context_limits_characters(memory):
    await memory.working_write(
        "task-1",
        "browser",
        "A" * 1000,
    )

    context = await memory.working_context(
        "task-1",
        max_chars=100,
    )

    assert len(context) <= 100


@pytest.mark.asyncio
async def test_working_cleanup(memory):
    await memory.working_write(
        "task-1",
        "browser",
        "Temporary task information",
    )

    await memory.working_cleanup("task-1")

    notes = await memory.working_read("task-1")

    assert notes == []


@pytest.mark.asyncio
async def test_episodic_store_and_recall(memory):
    record = await memory.episodic_store(
        goal="Compare FastAPI and Flask",
        outcome="completed",
        summary="FastAPI provides native async support.",
    )

    assert record["goal"] == "Compare FastAPI and Flask"
    assert record["outcome"] == "completed"
    assert record["summary"] == "FastAPI provides native async support."
    assert "timestamp" in record

    records = await memory.episodic_recall()

    assert len(records) == 1
    assert records[0]["goal"] == "Compare FastAPI and Flask"


@pytest.mark.asyncio
async def test_episodic_memory_persists_after_restart(memory, tmp_path):
    await memory.episodic_store(
        goal="Task 1",
        outcome="completed",
        summary="Task 1 summary",
    )

    # Simulate a new application process with a new manager.
    restarted_memory = MemoryManager(
        episodic_file=tmp_path / "episodic_memory.json"
    )

    records = await restarted_memory.episodic_recall()

    assert len(records) == 1
    assert records[0]["summary"] == "Task 1 summary"


@pytest.mark.asyncio
async def test_episodic_retains_latest_100(memory):
    for index in range(105):
        await memory.episodic_store(
            goal=f"Task {index}",
            outcome="completed",
            summary=f"Summary {index}",
        )

    records = await memory.episodic_recall(limit=100)

    assert len(records) == 100
    assert records[0]["goal"] == "Task 5"
    assert records[-1]["goal"] == "Task 104"


@pytest.mark.asyncio
async def test_episodic_api_returns_latest_20(memory):
    for index in range(25):
        await memory.episodic_store(
            goal=f"Task {index}",
            outcome="completed",
            summary=f"Summary {index}",
        )

    records = await memory.episodic_for_api()

    assert len(records) == 20
    assert records[0]["goal"] == "Task 5"
    assert records[-1]["goal"] == "Task 24"


@pytest.mark.asyncio
async def test_episodic_planning_returns_latest_3(memory):
    for index in range(5):
        await memory.episodic_store(
            goal=f"Task {index}",
            outcome="completed",
            summary=f"Summary {index}",
        )

    records = await memory.episodic_for_planning()

    assert len(records) == 3
    assert records[0]["goal"] == "Task 2"
    assert records[-1]["goal"] == "Task 4"


@pytest.mark.asyncio
async def test_missing_episodic_file_returns_empty_list(memory):
    records = await memory.episodic_recall()

    assert records == []


@pytest.mark.asyncio
async def test_corrupted_episodic_file_does_not_crash(memory, caplog):
    memory.episodic_file.parent.mkdir(
        parents=True,
        exist_ok=True,
    )
    memory.episodic_file.write_text(
        "{invalid json",
        encoding="utf-8",
    )

    records = await memory.episodic_recall()

    assert records == []
    assert "Unable to read episodic memory" in caplog.text

    # The corrupted file should not be silently overwritten.
    assert memory.episodic_file.read_text(
        encoding="utf-8"
    ) == "{invalid json"


@pytest.mark.asyncio
async def test_episodic_concurrent_writes(memory):
    await asyncio.gather(
        *[
            memory.episodic_store(
                goal=f"Task {index}",
                outcome="completed",
                summary=f"Summary {index}",
            )
            for index in range(20)
        ]
    )

    records = await memory.episodic_recall(limit=100)

    assert len(records) == 20
    assert len({record["goal"] for record in records}) == 20
    
@pytest.mark.asyncio
async def test_episodic_concurrent_writes_across_managers(
    tmp_path,
):
    file_path = tmp_path / "episodic_memory.json"

    manager1 = MemoryManager(episodic_file=file_path)
    manager2 = MemoryManager(episodic_file=file_path)

    await asyncio.gather(
        manager1.episodic_store(
            goal="Task A",
            outcome="completed",
            summary="Summary A",
        ),
        manager2.episodic_store(
            goal="Task B",
            outcome="completed",
            summary="Summary B",
        ),
    )

    records = await manager1.episodic_recall(limit=100)

    assert len(records) == 2
    assert {record["goal"] for record in records} == {
        "Task A",
        "Task B",
    }
