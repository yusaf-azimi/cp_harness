"""Tests for harness.runner: sandboxed execution and resource limits.

These run real subprocesses (Python always; C++ only when a compiler exists).
"""

import pytest

from harness.runner import (
    PreparedSolution,
    RunStatus,
    prepare_solution,
    run_solution,
)

from conftest import (
    CORRECT_CPP,
    CORRECT_PY,
    COMPILE_ERROR_CPP,
    MEMORY_HOG_PY,
    NO_SOLVE_PY,
    RUNTIME_ERROR_PY,
    STRAY_PRINT_PY,
    TIMEOUT_PY,
    WRONG_PY,
    requires_cxx,
)


def _run(code, inp, *, time_ms=2000, mem_mb=256, language="python"):
    return run_solution(code, inp, time_ms, mem_mb, language=language)


def test_correct_python_runs():
    res = _run(CORRECT_PY, {"n": 1})
    assert res.status is RunStatus.OK
    assert res.output == {"result": 2}
    assert res.solve_time_ms >= 0.0


def test_runner_does_not_judge_correctness():
    # The runner reports OK even for a wrong value; judging is the evaluator's job.
    res = _run(WRONG_PY, {"n": 1})
    assert res.status is RunStatus.OK
    assert res.output == {"result": 3}


def test_runtime_error_maps_to_RTE():
    res = _run(RUNTIME_ERROR_PY, {"n": 1})
    assert res.status is RunStatus.RUNTIME_ERROR
    assert "boom" in res.error_message


def test_missing_solve_is_harness_error():
    res = _run(NO_SOLVE_PY, {"n": 1})
    assert res.status is RunStatus.HARNESS_ERROR


def test_stray_prints_do_not_corrupt_output():
    res = _run(STRAY_PRINT_PY, {"n": 4})
    assert res.status is RunStatus.OK
    assert res.output == {"result": 5}


def test_time_limit_exceeded():
    res = _run(TIMEOUT_PY, {"n": 1}, time_ms=50)
    assert res.status is RunStatus.TIME_LIMIT_EXCEEDED


@pytest.mark.slow
def test_memory_limit_exceeded():
    res = _run(MEMORY_HOG_PY, {"n": 1}, time_ms=5000, mem_mb=64)
    assert res.status is RunStatus.MEMORY_LIMIT_EXCEEDED


def test_prepare_once_run_many():
    prepared = prepare_solution(CORRECT_PY, language="python")
    try:
        assert prepared.ok
        for n in (1, 2, 10, 100):
            res = prepared.run({"n": n}, 2000, 256)
            assert res.status is RunStatus.OK
            assert res.output == {"result": n + 1}
    finally:
        prepared.close()


def test_prepared_solution_context_manager():
    with prepare_solution(CORRECT_PY) as prepared:
        assert isinstance(prepared, PreparedSolution)
        res = prepared.run({"n": 7}, 2000, 256)
        assert res.output == {"result": 8}


def test_registry_empty_after_normal_run():
    from harness import runner

    run_solution(CORRECT_PY, {"n": 1}, 2000, 256)
    assert not runner._LIVE_PROCS
    assert not runner._LIVE_TMPDIRS


def test_cleanup_all_kills_live_child():
    import threading
    import time as _time

    from harness import runner

    long_sleeper = "import time\ndef solve(i):\n    time.sleep(30)\n    return i\n"
    prepared = prepare_solution(long_sleeper)
    done = threading.Event()

    def _run():
        # Generous limit so it does not self-timeout before we interrupt it.
        prepared.run({"n": 1}, 60000, 256)
        done.set()

    threading.Thread(target=_run, daemon=True).start()

    deadline = _time.time() + 5
    while not runner._LIVE_PROCS and _time.time() < deadline:
        _time.sleep(0.02)
    assert runner._LIVE_PROCS, "child process did not register"

    runner.cleanup_all()  # simulate the Ctrl+C cleanup path

    assert done.wait(timeout=5), "killing the child did not unblock the run"
    assert not runner._LIVE_PROCS  # registry drained, no orphan left tracked
    prepared.close()


def test_cleanup_all_safe_when_empty():
    from harness import runner

    runner.cleanup_all()  # must not raise even with nothing registered


@requires_cxx
def test_correct_cpp_runs():
    res = _run(CORRECT_CPP, {"n": 41}, language="cpp")
    assert res.status is RunStatus.OK
    assert res.output == {"result": 42}


@requires_cxx
def test_cpp_compile_error():
    prepared = prepare_solution(COMPILE_ERROR_CPP, language="cpp")
    try:
        assert not prepared.ok
        assert prepared.compile_error
        res = prepared.run({"n": 1}, 2000, 256)
        assert res.status is RunStatus.COMPILE_ERROR
    finally:
        prepared.close()
