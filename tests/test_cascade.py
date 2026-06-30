"""Tests for harness.cascade with a mocked provider client (no API calls)."""

import os

from harness.cascade import run_cascade

from test_difficulty import make_fake_generate


def test_stops_early_when_weak_model_solves(monkeypatch, add_one_task):
    # Haiku solves everything -> too easy -> stop before Opus.
    monkeypatch.setattr("harness.difficulty.generate", make_fake_generate(["correct"] * 4))
    result = run_cascade(
        add_one_task,
        aliases=["haiku-4.5", "opus-4.8"],
        num_attempts=4,
    )
    assert result.stopped_early
    assert len(result.steps) == 1
    assert result.steps[0].alias == "haiku-4.5"
    assert not result.meets_spec  # too easy => does not meet the difficulty bar


def test_escalates_when_weak_model_struggles(monkeypatch, add_one_task):
    # Haiku fails all 4 (struggles) -> escalate; Opus also fails all 4.
    specs = ["wrong"] * 4 + ["wrong"] * 4
    monkeypatch.setattr("harness.difficulty.generate", make_fake_generate(specs))
    result = run_cascade(
        add_one_task,
        aliases=["haiku-4.5", "opus-4.8"],
        num_attempts=4,
    )
    assert not result.stopped_early
    assert len(result.steps) == 2
    assert result.reached_authoritative
    assert result.final_step.alias == "opus-4.8"
    assert result.final_step.run.average_at_n == 0.0
    assert result.meets_spec  # 0.0 <= 0.5


def test_stream_dir_nests_per_model(monkeypatch, add_one_task, tmp_path):
    specs = ["wrong"] * 4 + ["wrong"] * 4
    monkeypatch.setattr(
        "harness.difficulty.generate",
        make_fake_generate(specs, thinking_text="reasoning"),
    )
    stream_dir = tmp_path / "traces"
    run_cascade(
        add_one_task,
        aliases=["haiku-4.5", "opus-4.8"],
        num_attempts=4,
        concurrency=2,
        stream_dir=str(stream_dir),
    )
    # Each model gets its own subfolder of attempt logs.
    assert sorted(os.listdir(stream_dir)) == ["haiku-4.5", "opus-4.8"]
    assert len(os.listdir(stream_dir / "haiku-4.5")) == 4
    assert len(os.listdir(stream_dir / "opus-4.8")) == 4


def test_threshold_boundary_escalates_at_half(monkeypatch, add_one_task):
    # Exactly 0.5 average -> not "solved too easily" (avg not > threshold) -> escalate.
    specs = ["correct", "wrong", "correct", "wrong"] + ["wrong"] * 4
    monkeypatch.setattr("harness.difficulty.generate", make_fake_generate(specs))
    result = run_cascade(
        add_one_task,
        aliases=["haiku-4.5", "opus-4.8"],
        num_attempts=4,
        escalate_threshold=0.5,
    )
    assert len(result.steps) == 2
    assert not result.stopped_early
