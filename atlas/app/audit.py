
import json
import logging
from collections import deque
from pathlib import Path
from typing import Any
import re

from atlas.app.models import Event

logger = logging.getLogger(__name__)

MAX_TAIL_LIMIT = 1000

SENSITIVE_KEY_PARTS = (
    "api_key",
    "apikey",
    "api-key",
    "authorization",
    "access_token",
    "refresh_token",
    "password",
    "secret",
    "credential",
    "private_key",
    "privatekey",
    "client_secret",
    "bearer",
)

def _redact_string(value: str) -> str:
    """Remove common secret values embedded in strings."""

    patterns = [
        r'(?i)(api[_-]?key\s*[:=]\s*)[^\s,;]+',
        r'(?i)(client[_-]?secret\s*[:=]\s*)[^\s,;]+',
        r'(?i)(access[_-]?token\s*[:=]\s*)[^\s,;]+',
        r'(?i)(refresh[_-]?token\s*[:=]\s*)[^\s,;]+',
        r'(?i)(password\s*[:=]\s*)[^\s,;]+',
        r'(?i)(authorization\s*[:=]\s*)(?:Bearer\s+)?[^\s,;]+',
        r'(?i)\bBearer\s+[A-Za-z0-9._~+/=-]+',
        r'\bsk-[A-Za-z0-9_-]{8,}\b',
    ]

    for pattern in patterns:
        value = re.sub(pattern, r'\1[REDACTED]' if '[:=]' in pattern else '[REDACTED]', value)

    return value

def _redact(value: Any) -> Any:
    """Recursively remove sensitive values before audit persistence."""

    if isinstance(value, dict):
        sanitized = {}

        for key, item in value.items():
            normalized_key = (
                str(key)
                .lower()
                .replace("-", "_")
                .replace(" ", "_")
            )

            if any(
                part in normalized_key
                for part in SENSITIVE_KEY_PARTS
            ):
                sanitized[key] = "[REDACTED]"
            else:
                sanitized[key] = _redact(item)

        return sanitized

    if isinstance(value, list):
        return [_redact(item) for item in value]

    if isinstance(value, tuple):
        return [_redact(item) for item in value]

    if isinstance(value, str):
        return _redact_string(value)

    return value


class AuditLog:
    """Append-only JSONL audit log."""

    def __init__(
        self,
        path: str | Path = "data/audit.jsonl",
    ) -> None:
        self.path = Path(path)

    def record(self, event: Event) -> dict[str, Any]:
        """Append one sanitized event to the JSONL audit file."""

        if not isinstance(event, Event):
            raise TypeError("event must be an Event instance.")

        payload = event.model_dump(mode="json")
        payload = _redact(payload)

        self.path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        with self.path.open("a", encoding="utf-8") as file:
            file.write(
                json.dumps(
                    payload,
                    ensure_ascii=False,
                    default=str,
                )
                + "\n"
            )

        return payload

    def tail(self, limit: int = 100) -> list[dict[str, Any]]:
        """Return the most recent valid events."""

        if not isinstance(limit, int) or isinstance(limit, bool):
            raise TypeError("limit must be an integer.")

        if not 1 <= limit <= MAX_TAIL_LIMIT:
            raise ValueError(
                f"limit must be between 1 and {MAX_TAIL_LIMIT}."
            )

        if not self.path.exists():
            return []

        recent_events: deque[dict[str, Any]] = deque(
            maxlen=limit
        )

        with self.path.open("r", encoding="utf-8") as file:
            for line_number, line in enumerate(file, start=1):
                if not line.strip():
                    continue

                try:
                    event = json.loads(line)

                    if not isinstance(event, dict):
                        raise ValueError(
                            "JSONL entry must be an object."
                        )

                    recent_events.append(event)

                except (json.JSONDecodeError, ValueError) as exc:
                    logger.warning(
                        "Skipping corrupted audit line %s in %s: %s",
                        line_number,
                        self.path,
                        exc,
                    )

        return list(recent_events)
