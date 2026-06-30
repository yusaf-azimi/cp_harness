"""Shared pytest fixtures and solution snippets for the harness test suite.

The tests run against real subprocesses for the Python/C++ runner paths (no
network), and mock the provider client (:func:`harness.models.generate`) for the
``difficulty``/``cascade`` tests so they never make paid API calls.
"""

from __future__ import annotations

import json
import os
import sys

import pytest

# Make ``import harness`` work when pytest is invoked from anywhere.
_TESTS_DIR = os.path.dirname(os.path.abspath(__file__))
_HARNESS_DIR = os.path.dirname(_TESTS_DIR)
_REPO_ROOT = os.path.dirname(_HARNESS_DIR)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from harness.evaluator import load_task  # noqa: E402  (after sys.path setup)
from harness.runner import find_cxx  # noqa: E402


# --- Candidate solution snippets ----------------------------------------------
# All solve a trivial "add one" task: input {"n": int} -> {"result": n + 1}.

CORRECT_PY = """\
def solve(input_data):
    return {"result": input_data["n"] + 1}
"""

WRONG_PY = """\
def solve(input_data):
    return {"result": input_data["n"] + 2}
"""

RUNTIME_ERROR_PY = """\
def solve(input_data):
    raise ValueError("boom")
"""

TIMEOUT_PY = """\
import time
def solve(input_data):
    time.sleep(1.0)
    return {"result": input_data["n"] + 1}
"""

MEMORY_HOG_PY = """\
import time
def solve(input_data):
    # Allocate ~400 MB and hold it so the memory monitor can observe and kill.
    blob = bytearray(400 * 1024 * 1024)
    time.sleep(2.0)
    return {"result": len(blob)}
"""

NO_SOLVE_PY = """\
def not_solve(input_data):
    return {"result": 0}
"""

STRAY_PRINT_PY = """\
def solve(input_data):
    print("this stray stdout must not corrupt the judged output")
    print({"result": "garbage"})
    return {"result": input_data["n"] + 1}
"""

CORRECT_CPP = """\
nlohmann::json solve(const nlohmann::json& input_data) {
    nlohmann::json result;
    result["result"] = input_data["n"].get<long long>() + 1;
    return result;
}
"""

COMPILE_ERROR_CPP = """\
nlohmann::json solve(const nlohmann::json& input_data) {
    this is not valid c++ ;;;
}
"""


# --- Task builders ------------------------------------------------------------

DEFAULT_TESTS = [
    {"test_id": "t1", "name": "one", "description": "", "input": {"n": 1}, "expected_output": {"result": 2}},
    {"test_id": "t2", "name": "five", "description": "", "input": {"n": 5}, "expected_output": {"result": 6}},
    {"test_id": "t3", "name": "zero", "description": "", "input": {"n": 0}, "expected_output": {"result": 1}},
]


def write_task(
    task_dir,
    *,
    language="python",
    tests=None,
    comparison="exact",
    float_tolerance=1e-9,
    time_ms=2000,
    memory_mb=256,
    model_outcomes=None,
    problem="# Add One\n\nReturn {\"result\": n + 1}.\n",
    reference=None,
):
    """Create a minimal but well-formed task directory and return its path."""
    task_dir = str(task_dir)
    os.makedirs(task_dir, exist_ok=True)
    tests = DEFAULT_TESTS if tests is None else tests

    meta = {
        "problem_id": "test-task",
        "problem_title": "Add One",
        "solution_language": language,
        "resource_limits": {"time_ms": time_ms, "memory_mb": memory_mb},
    }
    if model_outcomes is not None:
        meta["model_outcomes"] = model_outcomes
    with open(os.path.join(task_dir, "metadata.json"), "w", encoding="utf-8") as fh:
        json.dump(meta, fh, indent=2)

    tests_doc = {
        "io_mode": "json-stdio",
        "comparison": comparison,
        "float_tolerance": float_tolerance,
        "tests": tests,
    }
    with open(os.path.join(task_dir, "tests.json"), "w", encoding="utf-8") as fh:
        json.dump(tests_doc, fh, indent=2)

    with open(os.path.join(task_dir, "problem.md"), "w", encoding="utf-8") as fh:
        fh.write(problem)

    if reference is not None:
        ref_name = "reference.cpp" if language.lower() in ("cpp", "c++") else "reference.py"
        with open(os.path.join(task_dir, ref_name), "w", encoding="utf-8") as fh:
            fh.write(reference)
    return task_dir


@pytest.fixture
def make_task(tmp_path):
    """Factory fixture: build a task dir under tmp_path and return the path."""
    counter = {"i": 0}

    def _factory(**kwargs):
        counter["i"] += 1
        task_dir = tmp_path / f"task_{counter['i']}"
        return write_task(task_dir, **kwargs)

    return _factory


@pytest.fixture
def add_one_task(make_task):
    """A loaded TaskSpec for the trivial add-one Python task."""
    return load_task(make_task())


@pytest.fixture(scope="session")
def has_cxx():
    return find_cxx() is not None


requires_cxx = pytest.mark.skipif(find_cxx() is None, reason="no C++ compiler found")


def py_block(code: str) -> str:
    """Wrap Python solution code in a fenced block as a model would return it."""
    return f"Here is my solution:\n\n```python\n{code}\n```\n"


def cpp_block(code: str) -> str:
    return f"Solution:\n\n```cpp\n#include <nlohmann/json.hpp>\n{code}\n```\n"
