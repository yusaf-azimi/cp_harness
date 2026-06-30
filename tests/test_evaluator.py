"""Tests for harness.evaluator: task loading, evaluation, scoring."""

from harness.evaluator import (
    evaluate_reference_solution,
    evaluate_solution,
    load_task,
    score_model_outcomes,
)
from harness.runner import RunStatus

from conftest import CORRECT_PY, RUNTIME_ERROR_PY, WRONG_PY


def test_load_task_fields(make_task):
    task = load_task(make_task(time_ms=1500, memory_mb=128, comparison="float"))
    assert task.problem_title == "Add One"
    assert task.solution_language == "python"
    assert task.time_limit_ms == 1500
    assert task.memory_limit_mb == 128
    assert task.comparison == "float"
    assert task.num_tests == 3
    assert task.io_mode == "json-stdio"


def test_evaluate_correct_solution(add_one_task):
    result = evaluate_solution(add_one_task, CORRECT_PY)
    assert result.is_correct
    assert result.tests_passed == add_one_task.num_tests
    assert all(o.passed for o in result.outcomes)


def test_evaluate_wrong_solution(add_one_task):
    result = evaluate_solution(add_one_task, WRONG_PY)
    assert not result.is_correct
    assert result.tests_passed == 0
    assert all(o.status is RunStatus.OK and not o.passed for o in result.outcomes)


def test_evaluate_empty_solution(add_one_task):
    result = evaluate_solution(add_one_task, "")
    assert not result.is_correct
    assert result.tests_passed == 0
    assert result.error_message == "empty solution"


def test_evaluate_runtime_error(add_one_task):
    result = evaluate_solution(add_one_task, RUNTIME_ERROR_PY)
    assert not result.is_correct
    assert result.tests_passed == 0
    assert result.outcomes[0].status is RunStatus.RUNTIME_ERROR


def test_stop_on_first_failure(add_one_task):
    result = evaluate_solution(add_one_task, WRONG_PY, stop_on_first_failure=True)
    assert not result.is_correct
    assert len(result.outcomes) == 1


def test_score_model_outcomes_mixed(make_task):
    outcomes = [
        {"attempt": 1, "extracted_solution": CORRECT_PY},
        {"attempt": 2, "extracted_solution": WRONG_PY},
        {"attempt": 3, "extracted_solution": CORRECT_PY},
        {"attempt": 4, "extracted_solution": ""},
    ]
    task = load_task(make_task(model_outcomes=outcomes))
    report = score_model_outcomes(task)
    assert report.num_attempts == 4
    assert report.num_correct == 2
    assert report.average_at_8 == 0.5
    assert report.meets_difficulty  # 0.5 <= 0.5


def test_score_uses_model_response_when_no_extracted(make_task):
    outcomes = [
        {"attempt": 1, "model_response": f"```python\n{CORRECT_PY}```"},
    ]
    task = load_task(make_task(model_outcomes=outcomes))
    report = score_model_outcomes(task)
    assert report.num_correct == 1


def test_score_above_bar_fails_difficulty(make_task):
    outcomes = [{"attempt": i, "extracted_solution": CORRECT_PY} for i in range(3)]
    task = load_task(make_task(model_outcomes=outcomes))
    report = score_model_outcomes(task)
    assert report.average_at_8 == 1.0
    assert not report.meets_difficulty


def test_reference_solution_missing(add_one_task):
    record = evaluate_reference_solution(add_one_task)
    assert record == {
        "language": "python",
        "tests_passed": 0,
        "execution_time_ms": 0.0,
        "execution_memory_mb": 0.0,
        "failure_reason": "reference solution file not found",
        "is_correct": False,
    }


def test_reference_solution_correct(make_task):
    task = load_task(make_task(reference=CORRECT_PY))
    record = evaluate_reference_solution(task)
    assert record["language"] == "python"
    assert record["is_correct"] is True
    assert record["tests_passed"] == task.num_tests
    assert record["failure_reason"] == ""
    assert "execution_memory_mb" in record


def test_reference_solution_wrong(make_task):
    task = load_task(make_task(reference=WRONG_PY))
    record = evaluate_reference_solution(task)
    assert record["is_correct"] is False
    assert record["tests_passed"] == 0
    assert record["failure_reason"]  # non-empty explanation
