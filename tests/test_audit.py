
import json
import logging

import pytest

from atlas.app.audit import AuditLog
from atlas.app.models import Event


def make_event(message="Task created", data=None):
    return Event(
        task_id="task-123",
        type="task_created",
        agent=None,
        message=message,
        data=data or {},
    )


def test_record_appends_jsonl(tmp_path):
    audit = AuditLog(tmp_path / "audit.jsonl")

    first = make_event("Task created")
    second = make_event("Task started")

    audit.record(first)
    audit.record(second)

    lines = audit.path.read_text().splitlines()

    assert len(lines) == 2
    assert json.loads(lines[0])["message"] == "Task created"
    assert json.loads(lines[1])["message"] == "Task started"


def test_tail_returns_latest_events(tmp_path):
    audit = AuditLog(tmp_path / "audit.jsonl")

    for index in range(5):
        audit.record(make_event(f"Event {index}"))

    events = audit.tail(limit=2)

    assert len(events) == 2
    assert events[0]["message"] == "Event 3"
    assert events[1]["message"] == "Event 4"


def test_tail_missing_file_returns_empty_list(tmp_path):
    audit = AuditLog(tmp_path / "missing.jsonl")

    assert audit.tail() == []


def test_tail_skips_corrupted_lines(tmp_path, caplog):
    audit = AuditLog(tmp_path / "audit.jsonl")

    audit.record(make_event("Valid event"))

    with audit.path.open("a", encoding="utf-8") as file:
        file.write("{invalid json}\n")

    audit.record(make_event("Another valid event"))

    with caplog.at_level(logging.WARNING):
        events = audit.tail()

    assert len(events) == 2
    assert events[0]["message"] == "Valid event"
    assert events[1]["message"] == "Another valid event"
    assert "Skipping corrupted audit line" in caplog.text


def test_record_redacts_sensitive_fields(tmp_path):
    audit = AuditLog(tmp_path / "audit.jsonl")

    event = make_event(
        data={
            "api_key": "secret-api-key",
            "nested": {
                "password": "secret-password",
                "safe_value": "visible",
            },
            "authorization": "Bearer secret-token",
        }
    )

    recorded = audit.record(event)

    assert recorded["data"]["api_key"] == "[REDACTED]"
    assert recorded["data"]["nested"]["password"] == "[REDACTED]"
    assert recorded["data"]["nested"]["safe_value"] == "visible"
    assert recorded["data"]["authorization"] == "[REDACTED]"

    file_content = audit.path.read_text()

    assert "secret-api-key" not in file_content
    assert "secret-password" not in file_content
    assert "secret-token" not in file_content


def test_tail_rejects_invalid_limits(tmp_path):
    audit = AuditLog(tmp_path / "audit.jsonl")

    with pytest.raises(ValueError):
        audit.tail(limit=0)

    with pytest.raises(ValueError):
        audit.tail(limit=1001)

    with pytest.raises(TypeError):
        audit.tail(limit=1.5)
def test_record_redacts_sensitive_values_in_nested_data(tmp_path):
    audit = AuditLog(tmp_path / "audit.jsonl")

    event = Event(
        task_id="task-secret-test",
        type="test",
        message="Request completed.",
        data={
            "config": {
                "API_KEY": "sk-test-123",
                "Authorization": "Bearer secret-token",
            },
            "result": "success",
        },
    )

    audit.record(event)

    saved = audit.tail(limit=1)[0]

    assert saved["data"]["config"]["API_KEY"] == "[REDACTED]"
    assert saved["data"]["config"]["Authorization"] == "[REDACTED]"
    assert saved["data"]["result"] == "success"
    
def test_record_redacts_secrets_in_message_and_error(tmp_path):
    audit = AuditLog(tmp_path / "audit.jsonl")

    event = Event(
        task_id="task-string-secret",
        type="test",
        message="Request failed: api_key=sk-test-123456789",
        data={
            "error": "Invalid authorization: Bearer secret-token-123",
            "details": {
                "api_key": "sk-nested-secret-123456",
            },
        },
    )

    audit.record(event)

    saved = audit.tail(limit=1)[0]

    assert "sk-test-123456789" not in saved["message"]
    assert "secret-token-123" not in saved["data"]["error"]
    assert saved["data"]["details"]["api_key"] == "[REDACTED]"