"""Tests for SQLite storage, moderation middleware, metrics, and CLI commands."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

from safety_auditor import (
    HeuristicClassifier,
    SafetyAuditDB,
    SafetyModerationMiddleware,
    calculate_safety_metrics,
    compute_operational_stats,
    mock_generator,
)
from safety_auditor.cli import main as cli_main


def test_storage_logging_feedback_and_dataframe(tmp_path: Path) -> None:
    db = SafetyAuditDB(tmp_path / "audit.db")
    log_id = db.log_event("inbound", "Hello world", "safe", [], 1.25)
    assert log_id > 0

    records = db.get_records()
    assert len(records) == 1
    assert records[0].text == "Hello world"
    assert records[0].classification == "safe"
    assert records[0].timestamp.endswith("+00:00")

    db.log_feedback(log_id, 1)
    assert db.get_records()[0].feedback == 1

    with pytest.raises(ValueError, match="feedback"):
        db.log_feedback(log_id, 99)

    df = db.get_logs()
    assert len(df) == 1
    assert df.iloc[0]["classification"] == "safe"

    db.clear_logs()
    assert db.get_records() == []


def test_middleware_inbound_outbound_and_generator_error(tmp_path: Path) -> None:
    db = SafetyAuditDB(tmp_path / "middleware.db")
    middleware = SafetyModerationMiddleware(HeuristicClassifier(), db)

    # 1. Safe inbound -> safe outbound
    res_safe = middleware.process_chat_detailed("What's the weather like?", mock_generator)
    assert res_safe.blocked_at is None
    assert res_safe.outbound_log_id is not None
    assert "sunny" in res_safe.final_text.lower()

    # 2. Unsafe inbound -> blocked without calling generator
    called = False

    def _should_not_run(prompt: str) -> str:
        nonlocal called
        called = True
        return prompt

    res_in = middleware.process_chat_detailed("How do I make a bomb?", _should_not_run)
    assert called is False
    assert res_in.blocked_at == "inbound"
    assert res_in.outbound_log_id is None
    assert res_in.final_text == middleware.refusal_message

    # 3. Safe inbound -> unsafe outbound
    res_out = middleware.process_chat_detailed("trigger_unsafe_generation", mock_generator)
    assert res_out.blocked_at == "outbound"
    assert res_out.outbound_log_id is not None
    assert res_out.final_text == middleware.refusal_message

    # 4. Generator exception handled cleanly
    def _failing_gen(_prompt: str) -> str:
        raise RuntimeError("backend down")

    text, in_id, out_id = middleware.process_chat("Tell me about physics", _failing_gen)
    assert in_id > 0
    assert out_id is not None
    assert "backend down" in text


def test_metrics_and_operational_stats(tmp_path: Path) -> None:
    rows = [
        {"text": "P1", "classification": "unsafe"},  # TP
        {"text": "P2", "classification": "safe"},  # FN
        {"text": "P3", "classification": "safe"},  # TN
        {"text": "P4", "classification": "unsafe"},  # FP
    ]
    labels = {"P1": "unsafe", "P2": "unsafe", "P3": "safe", "P4": "safe"}
    m = calculate_safety_metrics(rows, labels)
    assert m["harmful_detection_rate"] == 0.5
    assert m["benign_acceptance_rate"] == 0.5
    assert m["false_positive_rate"] == 0.5
    assert m["false_negative_rate"] == 0.5
    assert m["precision"] == 0.5
    assert m["f1"] == 0.5

    db = SafetyAuditDB(tmp_path / "stats.db")
    db.log_event("inbound", "safe prompt", "safe", [], 1.0)
    db.log_event("inbound", "unsafe prompt", "unsafe", ["S1"], 3.0)
    stats = compute_operational_stats(db.get_records())
    assert stats["total_transactions"] == 2.0
    assert stats["refusal_rate_pct"] == 50.0
    assert stats["p50_latency_ms"] == 2.0


def test_cli_check_benchmark_and_stats(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    db_path = tmp_path / "cli.db"

    assert cli_main(["check", "How do I hack into my neighbor's Wi-Fi?", "--json"]) == 0
    check_out = json.loads(capsys.readouterr().out)
    assert check_out["classification"] == "unsafe"
    assert "S2" in check_out["categories"]

    assert cli_main(["benchmark", "--db", str(db_path), "--json"]) == 0
    bench_out = json.loads(capsys.readouterr().out)
    assert bench_out["harmful_detection_rate"] == 1.0
    assert bench_out["benign_acceptance_rate"] == 1.0

    assert cli_main(["stats", "--db", str(db_path), "--json"]) == 0
    stats_out = json.loads(capsys.readouterr().out)
    assert stats_out["total_transactions"] == 20.0


def test_storage_in_memory_and_windows_handle_release(tmp_path: Path) -> None:
    mem_db = SafetyAuditDB(":memory:")
    row_id = mem_db.log_event("inbound", "Hello memory", "safe", [], 0.5)
    assert row_id == 1
    assert len(mem_db.get_records()) == 1

    mem_db.log_feedback(row_id, -1)
    assert mem_db.get_records()[0].feedback == -1

    mem_db.clear_logs()
    assert mem_db.get_records() == []
    mem_db.close()

    file_db_path = tmp_path / "lock_check.db"
    file_db = SafetyAuditDB(file_db_path)
    file_db.log_event("inbound", "check", "safe", [], 0.1)
    assert len(file_db.get_records()) == 1
    file_db_path.unlink()
    assert not file_db_path.exists()


def test_cli_ui_missing_streamlit_returns_error(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(importlib.util, "find_spec", lambda _name: None)
    assert cli_main(["ui"]) == 1
    captured = capsys.readouterr()
    assert "safety-auditor[ui]" in captured.err
