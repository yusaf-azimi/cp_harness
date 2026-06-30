"""Load a task and evaluate candidate solutions against it."""

from __future__ import annotations

import json
import os
import sys
from dataclasses import dataclass, field
from typing import Any, List, Optional

from .comparison import outputs_match
from .extractor import extract_solution
from .runner import RunResult, RunStatus, prepare_solution

# The only IO mode this harness implements.
SUPPORTED_IO_MODE = "json-stdio"


@dataclass
class TestCase:
    test_id: str
    name: str
    description: str
    input: Any
    expected_output: Any


@dataclass
class TaskSpec:
    task_dir: str
    problem_id: str
    problem_title: str
    solution_language: str
    time_limit_ms: int
    memory_limit_mb: int
    comparison: str
    float_tolerance: float
    io_mode: str
    tests: List[TestCase]
    metadata: dict

    @property
    def num_tests(self) -> int:
        return len(self.tests)


@dataclass
class TestOutcome:
    test_id: str
    name: str
    passed: bool
    status: RunStatus
    expected: Any = None
    actual: Any = None
    solve_time_ms: float = 0.0
    peak_memory_mb: float = 0.0
    message: str = ""


@dataclass
class AttemptResult:
    num_tests: int
    tests_passed: int
    is_correct: bool
    max_solve_time_ms: float
    total_solve_time_ms: float
    peak_memory_mb: float
    outcomes: List[TestOutcome] = field(default_factory=list)
    error_message: str = ""

    @property
    def pass_fraction(self) -> float:
        return self.tests_passed / self.num_tests if self.num_tests else 0.0


def load_task(task_dir: str) -> TaskSpec:
    """Read ``metadata.json`` and ``tests.json`` from ``task_dir``."""
    task_dir = os.path.abspath(task_dir)
    with open(os.path.join(task_dir, "metadata.json"), "r", encoding="utf-8") as fh:
        meta = json.load(fh)
    with open(os.path.join(task_dir, "tests.json"), "r", encoding="utf-8") as fh:
        tests_doc = json.load(fh)

    io_mode = tests_doc.get("io_mode", SUPPORTED_IO_MODE)
    if io_mode != SUPPORTED_IO_MODE:
        sys.stderr.write(
            f"warning: tests.json io_mode={io_mode!r} but this harness only "
            f"implements {SUPPORTED_IO_MODE!r}; proceeding as {SUPPORTED_IO_MODE!r}.\n"
        )

    limits = meta.get("resource_limits", {})
    tests = [
        TestCase(
            test_id=t.get("test_id", f"test_{i}"),
            name=t.get("name", f"test_{i}"),
            description=t.get("description", ""),
            input=t.get("input"),
            expected_output=t.get("expected_output"),
        )
        for i, t in enumerate(tests_doc.get("tests", []))
    ]

    return TaskSpec(
        task_dir=task_dir,
        problem_id=meta.get("problem_id", os.path.basename(task_dir)),
        problem_title=meta.get("problem_title", ""),
        solution_language=meta.get("solution_language", "python"),
        time_limit_ms=int(limits.get("time_ms", 2000)),
        memory_limit_mb=int(limits.get("memory_mb", 256)),
        comparison=tests_doc.get("comparison", "exact"),
        float_tolerance=float(tests_doc.get("float_tolerance", 1e-9)),
        io_mode=io_mode,
        tests=tests,
        metadata=meta,
    )


def evaluate_solution(
    task: TaskSpec,
    solution_code: str,
    *,
    stop_on_first_failure: bool = False,
) -> AttemptResult:
    """Run ``solution_code`` against every test in ``task``.

    A solution ``is_correct`` only if it passes **all** tests, matching the
    convention used for the ``average@8`` difficulty metric.
    """
    if not solution_code or not solution_code.strip():
        return AttemptResult(
            num_tests=task.num_tests,
            tests_passed=0,
            is_correct=False,
            max_solve_time_ms=0.0,
            total_solve_time_ms=0.0,
            peak_memory_mb=0.0,
            error_message="empty solution",
        )

    outcomes: List[TestOutcome] = []
    passed = 0
    max_solve = 0.0
    total_solve = 0.0
    peak_mem = 0.0

    # Prepare once (C++ compiles a single time), then run every test against it.
    prepared = prepare_solution(solution_code, language=task.solution_language)
    try:
        for test in task.tests:
            run = prepared.run(test.input, task.time_limit_ms, task.memory_limit_mb)
            outcome = _judge(task, test, run)
            outcomes.append(outcome)

            max_solve = max(max_solve, run.solve_time_ms)
            total_solve += run.solve_time_ms
            peak_mem = max(peak_mem, run.peak_memory_mb)
            if outcome.passed:
                passed += 1
            elif stop_on_first_failure:
                break
    finally:
        prepared.close()

    return AttemptResult(
        num_tests=task.num_tests,
        tests_passed=passed,
        is_correct=(passed == task.num_tests and task.num_tests > 0),
        max_solve_time_ms=max_solve,
        total_solve_time_ms=total_solve,
        peak_memory_mb=peak_mem,
        outcomes=outcomes,
    )


def _judge(task: TaskSpec, test: TestCase, run: RunResult) -> TestOutcome:
    if run.status is not RunStatus.OK:
        return TestOutcome(
            test_id=test.test_id,
            name=test.name,
            passed=False,
            status=run.status,
            expected=test.expected_output,
            actual=None,
            solve_time_ms=run.solve_time_ms,
            peak_memory_mb=run.peak_memory_mb,
            message=run.error_message,
        )

    matched = outputs_match(
        test.expected_output,
        run.output,
        comparison=task.comparison,
        float_tolerance=task.float_tolerance,
    )
    return TestOutcome(
        test_id=test.test_id,
        name=test.name,
        passed=matched,
        status=run.status,
        expected=test.expected_output,
        actual=run.output,
        solve_time_ms=run.solve_time_ms,
        peak_memory_mb=run.peak_memory_mb,
        message="" if matched else "wrong answer",
    )


# Conventional reference-solution filenames per language.
_REFERENCE_FILENAMES = {
    "python": ["reference.py"],
    "py": ["reference.py"],
    "python3": ["reference.py"],
    "cpp": ["reference.cpp", "reference.cc", "reference.cxx"],
    "c++": ["reference.cpp", "reference.cc", "reference.cxx"],
}


def _find_reference_file(task: TaskSpec) -> Optional[str]:
    """Locate the task's reference solution file, if present."""
    names = _REFERENCE_FILENAMES.get(task.solution_language.lower())
    if not names:
        # Unknown language: try every convention we know about.
        names = ["reference.py", "reference.cpp", "reference.cc", "reference.cxx"]
    for name in names:
        path = os.path.join(task.task_dir, name)
        if os.path.exists(path):
            return path
    return None


def _first_failure_message(result: AttemptResult) -> str:
    for o in result.outcomes:
        if not o.passed:
            return f"{o.name}: {o.message or o.status.value}"
    return ""


def evaluate_reference_solution(task: TaskSpec) -> dict:
    """Run the task's reference solution and return a ``metadata.json`` record.

    A known-good reference should pass every test; the record captures that
    along with timing and peak memory so the task author can sanity-check the
    reference against the configured limits. If no reference file exists the
    record reports the failure without raising.
    """
    language = task.solution_language
    path = _find_reference_file(task)
    if path is None:
        return {
            "language": language,
            "tests_passed": 0,
            "execution_time_ms": 0.0,
            "execution_memory_mb": 0.0,
            "failure_reason": "reference solution file not found",
            "is_correct": False,
        }

    try:
        with open(path, "r", encoding="utf-8") as fh:
            code = fh.read()
    except OSError as exc:
        return {
            "language": language,
            "tests_passed": 0,
            "execution_time_ms": 0.0,
            "execution_memory_mb": 0.0,
            "failure_reason": f"could not read reference solution: {exc}",
            "is_correct": False,
        }

    result = evaluate_solution(task, code)
    failure_reason = "" if result.is_correct else (result.error_message or _first_failure_message(result))
    return {
        "language": language,
        "tests_passed": result.tests_passed,
        "execution_time_ms": round(result.max_solve_time_ms, 3),
        "execution_memory_mb": round(result.peak_memory_mb, 3),
        "failure_reason": failure_reason,
        "is_correct": result.is_correct,
    }


@dataclass
class DifficultyReport:
    num_attempts: int
    num_correct: int
    average_at_8: float
    meets_difficulty: bool          # average@8 <= 0.5
    attempts: List[AttemptResult] = field(default_factory=list)


def score_model_outcomes(
    task: TaskSpec,
    *,
    stop_on_first_failure: bool = False,
) -> DifficultyReport:
    """Evaluate the answering attempts embedded in ``metadata.json``.

    For each entry in ``model_outcomes`` it uses ``extracted_solution`` when
    present, otherwise extracts code from ``model_response``. Computes
    ``average@8`` (mean over attempts of all-tests-passed) and checks the
    requirement that it be ``<= 0.5``.
    """
    attempts: List[AttemptResult] = []
    for entry in task.metadata.get("model_outcomes", []):
        code = entry.get("extracted_solution") or ""
        if not code.strip():
            code = extract_solution(entry.get("model_response", ""), task.solution_language) or ""
        attempts.append(
            evaluate_solution(task, code, stop_on_first_failure=stop_on_first_failure)
        )

    num = len(attempts)
    correct = sum(1 for a in attempts if a.is_correct)
    avg = correct / num if num else 0.0
    return DifficultyReport(
        num_attempts=num,
        num_correct=correct,
        average_at_8=avg,
        meets_difficulty=(avg <= 0.5),
        attempts=attempts,
    )
