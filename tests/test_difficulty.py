"""Tests for harness.difficulty with a mocked provider client (no API calls)."""

import json
import os
import threading

from harness.difficulty import run_difficulty, write_back_metadata
from harness.evaluator import load_task
from harness.models import ModelResponse

from conftest import CORRECT_PY, WRONG_PY, py_block


def make_fake_generate(specs, *, thinking_text=None, record=None):
    """Build a fake ``generate`` that yields one canned response per call.

    ``specs`` items: "correct" | "wrong" | "none" | "max_tokens".
    """
    lock = threading.Lock()
    it = iter(specs)

    def fake(config, system, user, *, on_event=None):
        with lock:
            spec = next(it)
        if record is not None:
            record.append({"system": system, "user": user})
        if thinking_text and on_event is not None:
            on_event("thinking", thinking_text)
            on_event("text", "answer-delta")
        if spec == "correct":
            return ModelResponse(text=py_block(CORRECT_PY), finish_reason="stop", trace_id="tid")
        if spec == "wrong":
            return ModelResponse(text=py_block(WRONG_PY), finish_reason="stop", trace_id="tid")
        if spec == "max_tokens":
            return ModelResponse(
                text="lots of thinking but no code",
                finish_reason="max_tokens",
                completion_tokens=128000,
                trace_id="tid",
            )
        return ModelResponse(text="I cannot solve this.", finish_reason="stop", trace_id="tid")

    return fake


def test_all_correct(monkeypatch, add_one_task):
    monkeypatch.setattr("harness.difficulty.generate", make_fake_generate(["correct"] * 4))
    run = run_difficulty(add_one_task, "opus-4.8", num_attempts=4, max_retries=0)
    assert run.num_attempts == 4
    assert run.num_correct == 4
    assert run.average_at_n == 1.0
    assert not run.meets_difficulty  # 1.0 > 0.5


def test_mixed_average(monkeypatch, add_one_task):
    specs = ["correct", "wrong", "correct", "wrong"]
    monkeypatch.setattr("harness.difficulty.generate", make_fake_generate(specs))
    run = run_difficulty(add_one_task, "opus-4.8", num_attempts=4, max_retries=0)
    assert run.num_correct == 2
    assert run.average_at_n == 0.5
    assert run.meets_difficulty


def test_attempts_are_ordered(monkeypatch, add_one_task):
    monkeypatch.setattr("harness.difficulty.generate", make_fake_generate(["correct"] * 5))
    run = run_difficulty(add_one_task, "opus-4.8", num_attempts=5, max_retries=0)
    assert [a.index for a in run.attempts] == [1, 2, 3, 4, 5]


def test_no_code_response_message(monkeypatch, add_one_task):
    monkeypatch.setattr("harness.difficulty.generate", make_fake_generate(["none"]))
    run = run_difficulty(add_one_task, "opus-4.8", num_attempts=1, max_retries=0)
    rec = run.attempts[0].outcome_record
    assert not rec["is_correct"]
    assert "no Python code block" in rec["error_message"]


def test_max_tokens_truncation_message(monkeypatch, add_one_task):
    monkeypatch.setattr("harness.difficulty.generate", make_fake_generate(["max_tokens"]))
    run = run_difficulty(add_one_task, "opus-4.8", num_attempts=1, max_retries=0)
    rec = run.attempts[0].outcome_record
    assert "truncated at max_tokens" in rec["error_message"]
    assert rec["finish_reason"] == "max_tokens"


def test_generation_error_is_recorded(monkeypatch, add_one_task):
    def boom(config, system, user, *, on_event=None):
        raise RuntimeError("api exploded")

    monkeypatch.setattr("harness.difficulty.generate", boom)
    run = run_difficulty(add_one_task, "opus-4.8", num_attempts=1, max_retries=0)
    rec = run.attempts[0].outcome_record
    assert not rec["is_correct"]
    assert "generation failed" in rec["error_message"]
    assert "api exploded" in rec["error_message"]


def test_callbacks_fire(monkeypatch, add_one_task):
    monkeypatch.setattr("harness.difficulty.generate", make_fake_generate(["correct"] * 3))
    completed = []
    progress = []
    run_difficulty(
        add_one_task, "opus-4.8", num_attempts=3, max_retries=0,
        on_progress=lambda i, n, phase: progress.append((i, phase)),
        on_attempt_complete=lambda a: completed.append(a.index),
    )
    assert sorted(completed) == [1, 2, 3]
    assert progress  # at least some progress events


def test_parallel_preserves_order_and_count(monkeypatch, add_one_task):
    monkeypatch.setattr("harness.difficulty.generate", make_fake_generate(["correct"] * 6))
    run = run_difficulty(add_one_task, "opus-4.8", num_attempts=6, max_retries=0, concurrency=4)
    assert [a.index for a in run.attempts] == [1, 2, 3, 4, 5, 6]
    assert run.num_correct == 6


def test_parallel_mixed_count(monkeypatch, add_one_task):
    specs = ["correct"] * 4 + ["wrong"] * 4
    monkeypatch.setattr("harness.difficulty.generate", make_fake_generate(specs))
    run = run_difficulty(add_one_task, "opus-4.8", num_attempts=8, max_retries=0, concurrency=4)
    # Count is deterministic even if which index got which spec is not.
    assert run.num_correct == 4
    assert run.average_at_n == 0.5
    assert [a.index for a in run.attempts] == list(range(1, 9))


def test_streaming_writes_thinking_logs(monkeypatch, add_one_task, tmp_path):
    fake = make_fake_generate(["correct"] * 3, thinking_text="step-by-step reasoning here")
    monkeypatch.setattr("harness.difficulty.generate", fake)
    stream_dir = tmp_path / "traces"
    run_difficulty(
        add_one_task, "opus-4.8", num_attempts=3, max_retries=0,
        stream_dir=str(stream_dir),
    )
    for i in (1, 2, 3):
        path = stream_dir / f"attempt-{i:02d}.thinking.log"
        assert path.exists()
        content = path.read_text(encoding="utf-8")
        assert "step-by-step reasoning here" in content
        assert f"attempt {i}" in content  # header


def test_parallel_with_streaming(monkeypatch, add_one_task, tmp_path):
    fake = make_fake_generate(["correct"] * 4, thinking_text="thinking blob")
    monkeypatch.setattr("harness.difficulty.generate", fake)
    stream_dir = tmp_path / "traces"
    run_difficulty(
        add_one_task, "opus-4.8", num_attempts=4, max_retries=0,
        concurrency=4, stream_dir=str(stream_dir),
    )
    logs = sorted(os.listdir(stream_dir))
    assert logs == [f"attempt-{i:02d}.thinking.log" for i in (1, 2, 3, 4)]


def test_no_thinking_means_no_log_file(monkeypatch, add_one_task, tmp_path):
    # If the model streams no thinking deltas, no (empty) log file is created.
    monkeypatch.setattr("harness.difficulty.generate", make_fake_generate(["correct"]))
    stream_dir = tmp_path / "traces"
    run_difficulty(
        add_one_task, "opus-4.8", num_attempts=1, max_retries=0,
        stream_dir=str(stream_dir),
    )
    assert os.listdir(stream_dir) == []


def test_write_back_includes_reference_solution(monkeypatch, make_task):
    monkeypatch.setattr("harness.difficulty.generate", make_fake_generate(["correct", "wrong"]))
    task = load_task(make_task(reference=CORRECT_PY))
    run = run_difficulty(task, "opus-4.8", num_attempts=2, max_retries=0)

    write_back_metadata(task, run)

    with open(os.path.join(task.task_dir, "metadata.json"), "r", encoding="utf-8") as fh:
        meta = json.load(fh)

    assert "reference_solution" in meta
    ref = meta["reference_solution"]
    assert ref["language"] == "python"
    assert ref["is_correct"] is True
    assert ref["tests_passed"] == task.num_tests
    # reference_solution must come after model_outcomes in the file order.
    keys = list(meta.keys())
    assert keys.index("reference_solution") > keys.index("model_outcomes")


def test_write_back_reference_solution_missing_file(monkeypatch, add_one_task):
    monkeypatch.setattr("harness.difficulty.generate", make_fake_generate(["correct"]))
    run = run_difficulty(add_one_task, "opus-4.8", num_attempts=1, max_retries=0)

    write_back_metadata(add_one_task, run)

    with open(os.path.join(add_one_task.task_dir, "metadata.json"), "r", encoding="utf-8") as fh:
        meta = json.load(fh)
    assert meta["reference_solution"]["failure_reason"] == "reference solution file not found"
    assert meta["reference_solution"]["is_correct"] is False


def test_reference_solution_never_in_prompt(monkeypatch, add_one_task):
    record = []
    monkeypatch.setattr(
        "harness.difficulty.generate",
        make_fake_generate(["correct"], record=record),
    )
    run_difficulty(add_one_task, "opus-4.8", num_attempts=1, max_retries=0)
    # The model only ever sees the problem statement, never reference code.
    assert "reference" not in record[0]["user"].lower()
    assert "Add One" in record[0]["user"]
