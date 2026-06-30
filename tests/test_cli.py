"""Tests for the harness CLI (offline commands: run, score)."""

import json
import os

from harness.__main__ import build_parser, main

from conftest import CORRECT_PY, WRONG_PY
from test_difficulty import make_fake_generate


def test_parser_has_subcommands():
    parser = build_parser()
    for cmd in ("run", "score", "difficulty", "cascade"):
        ns = parser.parse_args([cmd, "some/task"])
        assert ns.command == cmd


def test_run_correct_solution(make_task, tmp_path, capsys):
    task_dir = make_task()
    sol = tmp_path / "sol.py"
    sol.write_text(CORRECT_PY, encoding="utf-8")
    rc = main(["run", task_dir, "--solution", str(sol)])
    out = capsys.readouterr().out
    assert rc == 0
    assert "CORRECT" in out


def test_run_wrong_solution(make_task, tmp_path, capsys):
    task_dir = make_task()
    sol = tmp_path / "sol.py"
    sol.write_text(WRONG_PY, encoding="utf-8")
    rc = main(["run", task_dir, "--solution", str(sol)])
    assert rc == 1


def test_run_inline_code(make_task):
    task_dir = make_task()
    rc = main(["run", task_dir, "--code", CORRECT_PY])
    assert rc == 0


def test_run_json_report(make_task, tmp_path):
    task_dir = make_task()
    report = tmp_path / "report.json"
    main(["run", task_dir, "--code", CORRECT_PY, "--json", str(report)])
    data = json.loads(report.read_text(encoding="utf-8"))
    assert data["is_correct"] is True
    assert data["tests_passed"] == 3


def test_run_missing_solution_errors(make_task):
    task_dir = make_task()
    rc = main(["run", task_dir])
    assert rc == 2


def test_score_command_meets_bar(make_task, capsys):
    outcomes = [
        {"attempt": 1, "extracted_solution": CORRECT_PY},
        {"attempt": 2, "extracted_solution": WRONG_PY},
    ]
    task_dir = make_task(model_outcomes=outcomes)
    rc = main(["score", task_dir])
    out = capsys.readouterr().out
    assert "average@2 = 0.500" in out
    assert rc == 0  # 0.5 <= 0.5 meets the bar


def test_score_specific_attempt_verbose(make_task, capsys):
    outcomes = [{"attempt": 1, "extracted_solution": WRONG_PY}]
    task_dir = make_task(model_outcomes=outcomes)
    main(["score", task_dir, "--attempt", "1", "--verbose"])
    out = capsys.readouterr().out
    assert "Attempt 1" in out


def test_nonexistent_task_returns_error_code():
    rc = main(["run", "definitely/not/a/real/task", "--code", CORRECT_PY])
    assert rc == 2


def test_difficulty_command_parallel_and_stream(monkeypatch, make_task, tmp_path, capsys):
    fake = make_fake_generate(["wrong"] * 4, thinking_text="cli reasoning")
    monkeypatch.setattr("harness.difficulty.generate", fake)
    task_dir = make_task()
    traces = tmp_path / "traces"
    rc = main([
        "difficulty", task_dir,
        "--model", "opus-4.8",
        "--attempts", "4",
        "--concurrency", "4",
        "--stream", str(traces),
    ])
    out = capsys.readouterr().out
    assert "concurrency: 4" in out
    assert rc == 0  # all wrong => average 0.0 <= 0.5 meets the bar
    assert len(os.listdir(traces)) == 4


def test_difficulty_parser_defaults():
    parser = build_parser()
    ns = parser.parse_args(["difficulty", "some/task"])
    assert ns.concurrency == 1
    assert ns.stream is None
    ns2 = parser.parse_args(["cascade", "some/task"])
    assert ns2.concurrency == 1
