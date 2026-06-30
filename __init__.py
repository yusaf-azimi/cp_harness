"""Evaluation harness for competitive-coding tasks.

A task is a directory laid out as::

    <problem_id>/
        problem.md
        reference.py | reference.cpp
        metadata.json
        tutorial.md
        tests.json

This package loads such a task, runs a candidate ``solve`` solution (Python or
C++17, selected by ``solution_language``) against every test in ``tests.json``
under the declared resource limits, compares the produced output against
``expected_output`` and reports per-test and aggregate results (including the
``average@8`` difficulty metric).
"""

from .extractor import extract_solution
from .comparison import outputs_match
from .runner import (
    RunResult,
    RunStatus,
    PreparedSolution,
    prepare_solution,
    run_solution,
    find_cxx,
)
from .evaluator import (
    TaskSpec,
    TestCase,
    TestOutcome,
    AttemptResult,
    DifficultyReport,
    evaluate_solution,
    evaluate_reference_solution,
    score_model_outcomes,
    load_task,
)
from .difficulty import DifficultyRun, GeneratedAttempt, run_difficulty, write_back_metadata
from .prompts import (
    MODEL_CONFIGS,
    PYTHON_SYSTEM_PROMPT,
    CPP_SYSTEM_PROMPT,
    system_prompt_for,
    build_messages,
)

__all__ = [
    "extract_solution",
    "outputs_match",
    "RunResult",
    "RunStatus",
    "PreparedSolution",
    "prepare_solution",
    "run_solution",
    "find_cxx",
    "TaskSpec",
    "TestCase",
    "TestOutcome",
    "AttemptResult",
    "DifficultyReport",
    "evaluate_solution",
    "evaluate_reference_solution",
    "score_model_outcomes",
    "load_task",
    "DifficultyRun",
    "GeneratedAttempt",
    "run_difficulty",
    "write_back_metadata",
    "MODEL_CONFIGS",
    "PYTHON_SYSTEM_PROMPT",
    "CPP_SYSTEM_PROMPT",
    "system_prompt_for",
    "build_messages",
]
