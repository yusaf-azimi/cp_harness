"""Execute a candidate solution (Python or C++) against a single input.

A solution is first *prepared* (Python: written to a temp file; C++: compiled
once with a generated ``main`` shim), then run once per test in a fresh
subprocess so each test is isolated. The task's resource limits are enforced:

* **Time**: judged on the pure ``solve()`` wall time reported by the child, and
  also hard-killed if the whole process exceeds a generous wall budget.
* **Memory**: a background thread polls the child's RSS via ``psutil`` and kills
  it if it exceeds ``memory_mb``.

Both language backends speak the same ``json-stdio`` protocol: the test input
is fed as JSON on stdin, ``solve`` is invoked, and its JSON return value is
written to a private result file (``HARNESS_RESULT_PATH``) so stray prints can
never corrupt the judged output. The child also emits ``__SOLVE_MS__=<float>``
to stderr.

Cross-platform: relies on ``psutil`` for memory monitoring, so it works on
Windows (where the POSIX ``resource`` module is unavailable) as well as Linux
and macOS. C++ tasks additionally require a C++17 compiler (``g++`` by default;
override with the ``HARNESS_CXX`` environment variable).
"""

from __future__ import annotations

import enum
import glob
import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from dataclasses import dataclass
from typing import Any, List, Optional

try:
    import psutil
except ImportError:  # pragma: no cover - psutil is expected to be installed
    psutil = None


# --- Live-resource registry ---------------------------------------------------
# Track spawned child processes and temp dirs so an interrupt (Ctrl+C) can tear
# them down instead of leaving orphan processes or junk temp folders behind.
# This matters most for parallel runs, where the CLI force-exits and the
# per-thread ``finally`` blocks may never get a chance to run.
_LIVE_LOCK = threading.Lock()
_LIVE_PROCS = set()       # child PIDs currently running
_LIVE_TMPDIRS = set()     # temp dirs currently in use


def _register_proc(pid: int) -> None:
    with _LIVE_LOCK:
        _LIVE_PROCS.add(pid)


def _unregister_proc(pid: int) -> None:
    with _LIVE_LOCK:
        _LIVE_PROCS.discard(pid)


def _register_tmpdir(path: str) -> None:
    with _LIVE_LOCK:
        _LIVE_TMPDIRS.add(path)


def _unregister_tmpdir(path: str) -> None:
    with _LIVE_LOCK:
        _LIVE_TMPDIRS.discard(path)


def cleanup_all() -> None:
    """Kill any live child processes and remove any temp dirs still in use.

    Idempotent and safe to call from an interrupt handler right before exit, so
    a Ctrl+C never strands a running solution subprocess or a ``harness_*`` temp
    directory.
    """
    with _LIVE_LOCK:
        pids = list(_LIVE_PROCS)
        dirs = list(_LIVE_TMPDIRS)
    for pid in pids:
        _kill_tree(pid)
    for path in dirs:
        shutil.rmtree(path, ignore_errors=True)


class RunStatus(str, enum.Enum):
    OK = "ok"
    TIME_LIMIT_EXCEEDED = "time_limit_exceeded"
    MEMORY_LIMIT_EXCEEDED = "memory_limit_exceeded"
    RUNTIME_ERROR = "runtime_error"
    BAD_OUTPUT = "bad_output"
    COMPILE_ERROR = "compile_error"
    HARNESS_ERROR = "harness_error"


@dataclass
class RunResult:
    status: RunStatus
    output: Any = None              # parsed JSON output (when status == OK)
    solve_time_ms: float = 0.0      # pure solve() time reported by the child
    wall_time_ms: float = 0.0       # total subprocess wall time
    peak_memory_mb: float = 0.0     # observed peak RSS
    error_message: str = ""

    @property
    def ok(self) -> bool:
        return self.status is RunStatus.OK


# Extra wall-clock head-room beyond the solve time limit, to absorb interpreter
# startup, module import and result serialisation.
_STARTUP_GRACE_S = 5.0
# How often the memory monitor samples RSS.
_MEM_POLL_S = 0.01
# How long the C++ compile step may take before it is abandoned.
_COMPILE_TIMEOUT_S = 120.0

_CPP_LANGS = {"cpp", "c++", "cxx", "cpp17", "c++17"}
_PY_LANGS = {"python", "py", "python3"}


def _harness_include_dir() -> str:
    """Directory added to the C++ include path (ships ``nlohmann/json.hpp``)."""
    return os.path.join(os.path.dirname(os.path.abspath(__file__)), "include")


def find_cxx() -> Optional[str]:
    """Locate a C++ compiler. Honours ``HARNESS_CXX``; falls back to a search."""
    explicit = os.environ.get("HARNESS_CXX")
    if explicit:
        return explicit
    for name in ("g++", "clang++", "c++"):
        found = shutil.which(name)
        if found:
            return found
    # WinLibs / other MinGW installed via winget land under WinGet\Packages.
    local = os.environ.get("LOCALAPPDATA", "")
    patterns = []
    if local:
        patterns.append(os.path.join(local, "Microsoft", "WinGet", "Packages", "**", "g++.exe"))
    patterns += [
        r"C:\msys64\ucrt64\bin\g++.exe",
        r"C:\msys64\mingw64\bin\g++.exe",
        r"C:\mingw64\bin\g++.exe",
        r"C:\w64devkit\bin\g++.exe",
    ]
    for pat in patterns:
        matches = glob.glob(pat, recursive=True) if "*" in pat else ([pat] if os.path.exists(pat) else [])
        if matches:
            return matches[0]
    return None


class PreparedSolution:
    """A solution made ready to run; call :meth:`run` once per test input."""

    def __init__(
        self,
        language: str,
        tmpdir: "tempfile.TemporaryDirectory",
        run_cmd: List[str],
        result_path: str,
        env: dict,
        *,
        compile_error: str = "",
    ) -> None:
        self.language = language
        self._tmp = tmpdir
        self.run_cmd = run_cmd
        self.result_path = result_path
        self.env = env
        self.compile_error = compile_error

    @property
    def ok(self) -> bool:
        return not self.compile_error

    def run(self, test_input: Any, time_limit_ms: int, memory_limit_mb: int) -> RunResult:
        if self.compile_error:
            return RunResult(RunStatus.COMPILE_ERROR, error_message=self.compile_error)
        stdin_bytes = json.dumps(test_input).encode("utf-8")
        return _execute(
            self.run_cmd,
            self.env,
            self.result_path,
            stdin_bytes,
            time_limit_ms,
            memory_limit_mb,
            cwd=self._tmp.name,
        )

    def close(self) -> None:
        try:
            self._tmp.cleanup()
        except OSError:
            pass
        _unregister_tmpdir(self._tmp.name)

    def __enter__(self) -> "PreparedSolution":
        return self

    def __exit__(self, *exc) -> None:
        self.close()


def prepare_solution(
    solution_code: str,
    language: str = "python",
    *,
    python_executable: Optional[str] = None,
) -> PreparedSolution:
    """Prepare ``solution_code`` for repeated execution.

    Python solutions are written to a temp file; C++ solutions are compiled once
    (a non-empty ``compile_error`` on the returned object signals failure).
    """
    lang = language.lower()
    tmp = tempfile.TemporaryDirectory(prefix="harness_")
    _register_tmpdir(tmp.name)
    result_path = os.path.join(tmp.name, "result.json")
    env = dict(os.environ)
    env["HARNESS_RESULT_PATH"] = result_path

    if lang in _CPP_LANGS:
        return _prepare_cpp(solution_code, tmp, result_path, env)
    # Default: Python.
    python_executable = python_executable or sys.executable
    solution_path = os.path.join(tmp.name, "solution.py")
    with open(solution_path, "w", encoding="utf-8") as fh:
        fh.write(solution_code)
    package_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    env["PYTHONPATH"] = package_root + os.pathsep + env.get("PYTHONPATH", "")
    run_cmd = [python_executable, "-m", "harness._child", solution_path]
    return PreparedSolution("python", tmp, run_cmd, result_path, env)


# Generated shim compiled together with the candidate's solution.cpp. It speaks
# the same json-stdio protocol as harness/_child.py.
_CPP_MAIN = r"""#include <nlohmann/json.hpp>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <fstream>
#include <iostream>
#include <iterator>
#include <string>

#include "solution.cpp"

int main() {
    std::ios::sync_with_stdio(false);
    std::string raw((std::istreambuf_iterator<char>(std::cin)),
                    std::istreambuf_iterator<char>());
    nlohmann::json input;
    try {
        input = raw.empty() ? nlohmann::json(nullptr) : nlohmann::json::parse(raw);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "child: could not parse stdin as JSON: %s\n", e.what());
        return 4;
    }

    nlohmann::json result;
    auto t0 = std::chrono::steady_clock::now();
    try {
        result = solve(input);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "Exception during solve(): %s\n", e.what());
        return 3;
    } catch (...) {
        std::fprintf(stderr, "Unknown exception during solve()\n");
        return 3;
    }
    auto t1 = std::chrono::steady_clock::now();
    double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

    const char* path = std::getenv("HARNESS_RESULT_PATH");
    if (!path) {
        std::fprintf(stderr, "child: HARNESS_RESULT_PATH not set\n");
        return 4;
    }
    std::ofstream out(path, std::ios::binary);
    out << result.dump();
    out.close();

    std::fprintf(stderr, "__SOLVE_MS__=%.6f\n", ms);
    return 0;
}
"""


def _prepare_cpp(
    solution_code: str,
    tmp: "tempfile.TemporaryDirectory",
    result_path: str,
    env: dict,
) -> PreparedSolution:
    cxx = find_cxx()
    if cxx is None:
        return PreparedSolution(
            "cpp", tmp, [], result_path, env,
            compile_error=(
                "no C++ compiler found. Install g++ (C++17) or set HARNESS_CXX "
                "to its path."
            ),
        )

    # Make the compiler's own runtime DLLs resolvable when the exe is run later
    # (belt-and-suspenders alongside static linking below).
    cxx_dir = os.path.dirname(os.path.abspath(cxx))
    if cxx_dir:
        env["PATH"] = cxx_dir + os.pathsep + env.get("PATH", "")

    solution_path = os.path.join(tmp.name, "solution.cpp")
    main_path = os.path.join(tmp.name, "harness_main.cpp")
    exe_path = os.path.join(tmp.name, "solution.exe" if os.name == "nt" else "solution_bin")
    with open(solution_path, "w", encoding="utf-8") as fh:
        fh.write(solution_code)
    with open(main_path, "w", encoding="utf-8") as fh:
        fh.write(_CPP_MAIN)

    compile_cmd = [cxx, "-std=c++17", "-O2", "-pipe"]
    # Static linking is only needed on Windows, where a MinGW-built exe would
    # otherwise depend on libstdc++/libgcc DLLs that may not be on PATH. On Linux
    # the C++ runtime is in standard library paths (and a static libstdc++.a may
    # not be installed), and macOS/Apple clang does not support -static at all,
    # so we link dynamically there.
    if os.name == "nt":
        compile_cmd += ["-static", "-static-libgcc", "-static-libstdc++"]
    compile_cmd += [
        "-I", _harness_include_dir(),
        main_path, "-o", exe_path,
    ]
    try:
        proc = subprocess.run(
            compile_cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            cwd=tmp.name,
            timeout=_COMPILE_TIMEOUT_S,
        )
    except subprocess.TimeoutExpired:
        return PreparedSolution(
            "cpp", tmp, [], result_path, env,
            compile_error=f"compilation timed out after {_COMPILE_TIMEOUT_S:.0f}s",
        )
    except OSError as exc:
        return PreparedSolution(
            "cpp", tmp, [], result_path, env,
            compile_error=f"failed to invoke compiler {cxx!r}: {exc}",
        )

    if proc.returncode != 0:
        msg = proc.stderr.decode("utf-8", errors="replace").strip()
        if len(msg) > 4000:
            msg = msg[:4000] + f"\n... (compiler output truncated, {len(msg)} chars)"
        return PreparedSolution(
            "cpp", tmp, [], result_path, env,
            compile_error=msg or "compilation failed",
        )

    return PreparedSolution("cpp", tmp, [exe_path], result_path, env)


def run_solution(
    solution_code: str,
    test_input: Any,
    time_limit_ms: int,
    memory_limit_mb: int,
    *,
    language: str = "python",
    python_executable: Optional[str] = None,
) -> RunResult:
    """Prepare and run ``solution_code`` against a single ``test_input``.

    Convenience wrapper for one-shot use; for many tests prefer
    :func:`prepare_solution` + :meth:`PreparedSolution.run` to compile once.
    """
    prepared = prepare_solution(
        solution_code, language=language, python_executable=python_executable
    )
    try:
        return prepared.run(test_input, time_limit_ms, memory_limit_mb)
    finally:
        prepared.close()


def _execute(
    run_cmd: List[str],
    env: dict,
    result_path: str,
    stdin_bytes: bytes,
    time_limit_ms: int,
    memory_limit_mb: int,
    *,
    cwd: str,
) -> RunResult:
    """Spawn ``run_cmd``, enforce limits, and read back the JSON result file."""
    # A fresh result file per run avoids reading a stale previous output.
    try:
        if os.path.exists(result_path):
            os.remove(result_path)
    except OSError:
        pass

    hard_timeout_s = time_limit_ms / 1000.0 + _STARTUP_GRACE_S
    try:
        proc = subprocess.Popen(
            run_cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            env=env,
            cwd=cwd,
        )
    except OSError as exc:
        return RunResult(RunStatus.HARNESS_ERROR, error_message=f"failed to spawn child: {exc}")

    _register_proc(proc.pid)
    monitor = _MemoryMonitor(proc.pid, memory_limit_mb)
    monitor.start()
    try:
        start = time.perf_counter()
        timed_out = False
        try:
            _, stderr = proc.communicate(input=stdin_bytes, timeout=hard_timeout_s)
        except subprocess.TimeoutExpired:
            timed_out = True
            _kill_tree(proc.pid)
            try:
                _, stderr = proc.communicate(timeout=5)
            except subprocess.TimeoutExpired:
                stderr = b""
        wall_ms = (time.perf_counter() - start) * 1000.0

        monitor.stop()
        peak_mb = monitor.peak_mb
        stderr_text = stderr.decode("utf-8", errors="replace") if stderr else ""
        solve_ms = _parse_solve_ms(stderr_text)

        # Memory limit takes precedence: the monitor proactively kills.
        if monitor.killed:
            return RunResult(
                RunStatus.MEMORY_LIMIT_EXCEEDED,
                solve_time_ms=solve_ms,
                wall_time_ms=wall_ms,
                peak_memory_mb=peak_mb,
                error_message=f"exceeded memory limit of {memory_limit_mb} MB (peak ~{peak_mb:.1f} MB)",
            )

        if timed_out:
            return RunResult(
                RunStatus.TIME_LIMIT_EXCEEDED,
                solve_time_ms=solve_ms,
                wall_time_ms=wall_ms,
                peak_memory_mb=peak_mb,
                error_message=f"wall time exceeded {hard_timeout_s * 1000:.0f} ms",
            )

        returncode = proc.returncode
        if returncode != 0:
            status = RunStatus.RUNTIME_ERROR if returncode == 3 else RunStatus.HARNESS_ERROR
            return RunResult(
                status,
                solve_time_ms=solve_ms,
                wall_time_ms=wall_ms,
                peak_memory_mb=peak_mb,
                error_message=_clean_stderr(stderr_text) or f"child exited with code {returncode}",
            )

        # Success exit: judge the solve-time limit on the measured pure time.
        if solve_ms > time_limit_ms:
            return RunResult(
                RunStatus.TIME_LIMIT_EXCEEDED,
                solve_time_ms=solve_ms,
                wall_time_ms=wall_ms,
                peak_memory_mb=peak_mb,
                error_message=f"solve() took {solve_ms:.1f} ms > limit {time_limit_ms} ms",
            )

        try:
            with open(result_path, "r", encoding="utf-8") as fh:
                output = json.loads(fh.read())
        except (OSError, json.JSONDecodeError) as exc:
            return RunResult(
                RunStatus.BAD_OUTPUT,
                solve_time_ms=solve_ms,
                wall_time_ms=wall_ms,
                peak_memory_mb=peak_mb,
                error_message=f"could not read solution output: {exc}",
            )

        return RunResult(
            RunStatus.OK,
            output=output,
            solve_time_ms=solve_ms,
            wall_time_ms=wall_ms,
            peak_memory_mb=peak_mb,
        )
    finally:
        # Guarantee the child is reaped and deregistered even on KeyboardInterrupt
        # (sequential runs) so no orphan subprocess is left behind.
        monitor.stop()
        if proc.poll() is None:
            _kill_tree(proc.pid)
        _unregister_proc(proc.pid)


def _parse_solve_ms(stderr_text: str) -> float:
    for line in stderr_text.splitlines():
        if line.startswith("__SOLVE_MS__="):
            try:
                return float(line.split("=", 1)[1])
            except ValueError:
                return 0.0
    return 0.0


def _clean_stderr(stderr_text: str) -> str:
    lines = [ln for ln in stderr_text.splitlines() if not ln.startswith("__SOLVE_MS__=")]
    return "\n".join(lines).strip()


def _kill_tree(pid: int) -> None:
    if psutil is not None:
        try:
            parent = psutil.Process(pid)
            for child in parent.children(recursive=True):
                _safe_kill(child)
            _safe_kill(parent)
            return
        except psutil.Error:
            pass
    try:
        os.kill(pid, 9)
    except OSError:
        pass


def _safe_kill(proc: "psutil.Process") -> None:
    try:
        proc.kill()
    except psutil.Error:
        pass


class _MemoryMonitor(threading.Thread):
    """Polls a process's RSS and kills it if it exceeds the limit."""

    def __init__(self, pid: int, limit_mb: int) -> None:
        super().__init__(daemon=True)
        self.pid = pid
        self.limit_bytes = limit_mb * 1024 * 1024
        self.peak_bytes = 0
        self.killed = False
        self._stop_event = threading.Event()

    @property
    def peak_mb(self) -> float:
        return self.peak_bytes / (1024 * 1024)

    def run(self) -> None:
        if psutil is None:
            return
        try:
            proc = psutil.Process(self.pid)
        except psutil.Error:
            return
        while not self._stop_event.is_set():
            try:
                rss = proc.memory_info().rss
                for child in proc.children(recursive=True):
                    try:
                        rss += child.memory_info().rss
                    except psutil.Error:
                        pass
            except psutil.Error:
                return
            if rss > self.peak_bytes:
                self.peak_bytes = rss
            if self.limit_bytes and rss > self.limit_bytes:
                self.killed = True
                _kill_tree(self.pid)
                return
            self._stop_event.wait(_MEM_POLL_S)

    def stop(self) -> None:
        self._stop_event.set()
        self.join(timeout=1.0)
