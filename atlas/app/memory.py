
"""
Atlas Memory Module

Provides:
- Working memory isolated by task_id.
- Episodic memory shared across tasks.
- JSON persistence for episodic summaries.
- Atomic file writes and concurrency protection.

Lifecycle:
- Working memory exists only in the current process.
- Working memory is removed when a task completes.
- Episodic memory survives process restarts.
"""

import asyncio
import json
import logging
import os
import tempfile

from datetime import datetime, timezone
from pathlib import Path
from typing import Any


logger = logging.getLogger(__name__)


# ============================================================
# Configuration
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]
MEMORY_DIR = PROJECT_ROOT / "data"
EPISODIC_FILE = MEMORY_DIR / "episodic_memory.json"

MAX_NOTE_LENGTH = 2_000
MAX_WORKING_NOTES = 100
MAX_CONTEXT_NOTES = 10
MAX_CONTEXT_LENGTH = 8_000

MAX_EPISODIC_RECORDS = 100
MAX_API_RECORDS = 20
MAX_PLANNING_RECORDS = 3

MAX_GOAL_LENGTH = 1_000
MAX_OUTCOME_LENGTH = 50
MAX_SUMMARY_LENGTH = 3_000


# ============================================================
# Helpers
# ============================================================

def _timestamp() -> str:
    """Return the current UTC timestamp."""
    return datetime.now(timezone.utc).isoformat()


def _validate_text(
    value: str,
    field_name: str,
    max_length: int,
) -> str:
    """Validate and limit a text field."""
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field_name} must be a non-empty string.")

    return value.strip()[:max_length]


def _validate_task_id(task_id: str) -> str:
    """Validate a task identifier."""
    return _validate_text(task_id, "task_id", 200)

# Locks shared by all MemoryManager instances using the same file.
_EPISODIC_LOCKS: dict[str, asyncio.Lock] = {}


def _get_episodic_lock(file_path: Path) -> asyncio.Lock:
    """Return a shared lock for the same episodic memory file."""
    lock_key = str(file_path.resolve())

    if lock_key not in _EPISODIC_LOCKS:
        _EPISODIC_LOCKS[lock_key] = asyncio.Lock()

    return _EPISODIC_LOCKS[lock_key]
# ============================================================
# Memory Manager
# ============================================================

class MemoryManager:
    """
    Manages working and episodic memory.

    Working memory:
        In-memory notes isolated by task_id.

    Episodic memory:
        Persistent JSON records shared across tasks.
    """

    def __init__(
        self,
        episodic_file: Path | str | None = None,
    ) -> None:
        self.episodic_file = Path(
            episodic_file or EPISODIC_FILE
        )

        # Working memory is intentionally process-local.
        self._working_memory: dict[str, list[dict[str, Any]]] = {}

        # Separate locks protect independent memory operations.
        self._working_lock = asyncio.Lock()
        self._episodic_lock = _get_episodic_lock(
            self.episodic_file
        )

    # ========================================================
    # Working Memory
    # ========================================================

    async def working_write(
        self,
        task_id: str,
        agent: str,
        content: str,
    ) -> dict[str, Any]:
        """
        Add a note to the working memory of one task.
        """
        task_id = _validate_task_id(task_id)
        agent = _validate_text(agent, "agent", 100)
        content = _validate_text(
            content,
            "content",
            MAX_NOTE_LENGTH,
        )

        note = {
            "timestamp": _timestamp(),
            "agent": agent,
            "content": content,
        }

        async with self._working_lock:
            notes = self._working_memory.setdefault(task_id, [])
            notes.append(note)

            # Retain only the latest notes.
            self._working_memory[task_id] = notes[
                -MAX_WORKING_NOTES:
            ]

        return note.copy()

    async def working_read(
        self,
        task_id: str,
        limit: int | None = None,
    ) -> list[dict[str, Any]]:
        """
        Read notes belonging to a specific task.

        Returns the latest notes in chronological order.
        """
        task_id = _validate_task_id(task_id)

        if limit is not None and (
            not isinstance(limit, int)
            or isinstance(limit, bool)
            or limit < 0
        ):
            raise ValueError("limit must be a non-negative integer.")

        async with self._working_lock:
            notes = self._working_memory.get(task_id, [])
            selected = notes if limit is None else notes[-limit:] if limit else []

            return [note.copy() for note in selected]

    async def working_context(
        self,
        task_id: str,
        max_notes: int = MAX_CONTEXT_NOTES,
        max_chars: int = MAX_CONTEXT_LENGTH,
    ) -> str:
        """
        Build a length-bounded context string for an agent prompt.
        """
        task_id = _validate_task_id(task_id)

        if not isinstance(max_notes, int) or isinstance(max_notes, bool) or max_notes < 0:
            raise ValueError("max_notes must be a non-negative integer.")

        if not isinstance(max_chars, int) or isinstance(max_chars, bool) or max_chars < 0:
            raise ValueError("max_chars must be a non-negative integer.")

        notes = await self.working_read(task_id, limit=max_notes)

        if not notes or max_chars == 0:
            return ""

        lines: list[str] = []
        for note in notes:
            line = (
                f"[{note['timestamp']}] "
                f"{note['agent']}: {note['content']}"
            )

            candidate = "\n".join(lines + [line])

            if len(candidate) > max_chars:
                remaining = max_chars - (
                    len("\n".join(lines)) + (1 if lines else 0)
                )

                if remaining > 0:
                    lines.append(line[:remaining])

                break

            lines.append(line)

        return "\n".join(lines)

    async def working_cleanup(self, task_id: str) -> None:
        """
        Remove working memory after a task completes.
        """
        task_id = _validate_task_id(task_id)

        async with self._working_lock:
            self._working_memory.pop(task_id, None)

    # ========================================================
    # Episodic Memory
    # ========================================================

    def _read_episodic_file(self) -> list[dict[str, Any]]:
        """
        Read episodic memory from JSON.

        Missing files return an empty list.
        Corrupted files are preserved and reported.
        """
        if not self.episodic_file.exists():
            return []

        try:
            with self.episodic_file.open(
                "r",
                encoding="utf-8",
            ) as file:
                data = json.load(file)

            if not isinstance(data, list):
                raise ValueError(
                    "Episodic memory JSON root must be a list."
                )

            valid_records = []

            for index, record in enumerate(data):
                if not isinstance(record, dict):
                    logger.warning(
                        "Ignoring invalid episodic record at index %s.",
                        index,
                    )
                    continue

                required = {
                    "timestamp",
                    "goal",
                    "outcome",
                    "summary",
                }

                if not required.issubset(record):
                    logger.warning(
                        "Ignoring incomplete episodic record at index %s.",
                        index,
                    )
                    continue

                if not all(
                    isinstance(record[key], str)
                    and record[key].strip()
                    for key in required
                ):
                    logger.warning(
                        "Ignoring episodic record with invalid fields at index %s.",
                        index,
                    )
                    continue

                valid_records.append(record)

            return valid_records[-MAX_EPISODIC_RECORDS:]

        except (OSError, json.JSONDecodeError, ValueError) as exc:
            logger.error(
                "Unable to read episodic memory file '%s': %s. "
                "The file was not overwritten. Check the file contents "
                "or restore it from a backup.",
                self.episodic_file,
                exc,
            )
            return []

    def _atomic_write(self, records: list[dict[str, Any]]) -> None:
        """
        Write JSON using a temporary file and atomic replacement.
        """
        self.episodic_file.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        temp_path: Path | None = None

        try:
            with tempfile.NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                dir=self.episodic_file.parent,
                prefix=f".{self.episodic_file.name}.",
                suffix=".tmp",
                delete=False,
            ) as temp_file:
                temp_path = Path(temp_file.name)

                json.dump(
                    records,
                    temp_file,
                    ensure_ascii=False,
                    indent=2,
                )

                temp_file.flush()
                os.fsync(temp_file.fileno())

            os.replace(temp_path, self.episodic_file)
            temp_path = None

        finally:
            if temp_path is not None:
                try:
                    temp_path.unlink(missing_ok=True)
                except OSError:
                    logger.warning(
                        "Could not remove temporary memory file: %s",
                        temp_path,
                    )

    async def episodic_store(
        self,
        goal: str,
        outcome: str,
        summary: str,
    ) -> dict[str, Any]:
        """
        Store a completed task summary.

        Only the latest 100 records are retained.
        """
        goal = _validate_text(
            goal,
            "goal",
            MAX_GOAL_LENGTH,
        )
        outcome = _validate_text(
            outcome,
            "outcome",
            MAX_OUTCOME_LENGTH,
        )
        summary = _validate_text(
            summary,
            "summary",
            MAX_SUMMARY_LENGTH,
        )

        record = {
            "timestamp": _timestamp(),
            "goal": goal,
            "outcome": outcome,
            "summary": summary,
        }

        async with self._episodic_lock:
            records = self._read_episodic_file()
            records.append(record)

            records = records[-MAX_EPISODIC_RECORDS:]

            # Run blocking file operations outside the event loop.
            await asyncio.to_thread(
                self._atomic_write,
                records,
            )

        return record.copy()

    async def episodic_recall(
        self,
        limit: int = MAX_API_RECORDS,
    ) -> list[dict[str, Any]]:
        """
        Retrieve the latest episodic summaries.

        Default API retrieval limit: 20.
        Planner can explicitly request limit=3.
        """
        if (
            not isinstance(limit, int)
            or isinstance(limit, bool)
            or limit < 0
        ):
            raise ValueError("limit must be a non-negative integer.")

        async with self._episodic_lock:
            records = await asyncio.to_thread(
                self._read_episodic_file
            )

        if limit == 0:
            return []

        return [
            record.copy()
            for record in records[-min(limit, MAX_EPISODIC_RECORDS):]
        ]

    # ========================================================
    # Convenience Methods
    # ========================================================

    async def episodic_for_api(self) -> list[dict[str, Any]]:
        """Return the latest 20 episodic records for API usage."""
        return await self.episodic_recall(
            limit=MAX_API_RECORDS
        )

    async def episodic_for_planning(self) -> list[dict[str, Any]]:
        """Return the latest 3 episodic records for planning."""
        return await self.episodic_recall(
            limit=MAX_PLANNING_RECORDS
        )


# ============================================================
# Default Application Memory Manager
# ============================================================

memory_manager = MemoryManager()


# ============================================================
# Module-level API
# ============================================================

async def working_write(
    task_id: str,
    agent: str,
    content: str,
) -> dict[str, Any]:
    return await memory_manager.working_write(
        task_id,
        agent,
        content,
    )


async def working_read(
    task_id: str,
    limit: int | None = None,
) -> list[dict[str, Any]]:
    return await memory_manager.working_read(
        task_id,
        limit,
    )


async def working_context(
    task_id: str,
    max_notes: int = MAX_CONTEXT_NOTES,
    max_chars: int = MAX_CONTEXT_LENGTH,
) -> str:
    return await memory_manager.working_context(
        task_id,
        max_notes,
        max_chars,
    )


async def working_cleanup(task_id: str) -> None:
    await memory_manager.working_cleanup(task_id)


async def episodic_store(
    goal: str,
    outcome: str,
    summary: str,
) -> dict[str, Any]:
    return await memory_manager.episodic_store(
        goal,
        outcome,
        summary,
    )


async def episodic_recall(
    limit: int = MAX_API_RECORDS,
) -> list[dict[str, Any]]:
    return await memory_manager.episodic_recall(limit)
