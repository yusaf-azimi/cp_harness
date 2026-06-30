"""Child process wrapper implementing the ``json-stdio`` IO mode.

Invoked as::

    python -m harness._child <solution_path>

Protocol:

* Reads the test ``input`` object as JSON from **stdin**.
* Loads the candidate solution module from ``<solution_path>`` and calls
  ``solve(input_data)``.
* Writes ``json.dumps(result)`` of the return value to a dedicated result file
  (path passed via the ``HARNESS_RESULT_PATH`` env var) so that any stray
  ``print`` statements in the candidate code cannot corrupt the real output.
* Emits the pure ``solve()`` wall time to stderr as ``__SOLVE_MS__=<float>``.

Exit codes:
* ``0``  -> success (result file written).
* ``3``  -> the solution raised during import or execution (traceback on stderr).
* ``4``  -> protocol error (bad stdin JSON, missing ``solve``, etc.).
"""

from __future__ import annotations

import importlib.util
import io
import json
import os
import sys
import time
import traceback


def _fail(code: int, message: str) -> None:
    sys.stderr.write(message)
    sys.stderr.flush()
    os._exit(code)


def main() -> None:
    if len(sys.argv) < 2:
        _fail(4, "child: missing solution path argument\n")

    solution_path = sys.argv[1]
    result_path = os.environ.get("HARNESS_RESULT_PATH")
    if not result_path:
        _fail(4, "child: HARNESS_RESULT_PATH not set\n")

    raw = sys.stdin.read()
    try:
        input_data = json.loads(raw) if raw.strip() else None
    except json.JSONDecodeError as exc:
        _fail(4, f"child: could not parse stdin as JSON: {exc}\n")

    # Redirect stdout during import + solve so the candidate's stray prints do
    # not interfere; keep the real stdout fd untouched for diagnostics only.
    captured = io.StringIO()
    real_stdout = sys.stdout
    sys.stdout = captured

    try:
        spec = importlib.util.spec_from_file_location("candidate_solution", solution_path)
        if spec is None or spec.loader is None:
            sys.stdout = real_stdout
            _fail(4, f"child: cannot load solution from {solution_path}\n")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    except Exception:
        sys.stdout = real_stdout
        _fail(3, "Exception while importing solution:\n" + traceback.format_exc())

    solve = getattr(module, "solve", None)
    if not callable(solve):
        sys.stdout = real_stdout
        _fail(4, "child: solution does not define a callable solve(input_data)\n")

    try:
        start = time.perf_counter()
        result = solve(input_data)
        elapsed_ms = (time.perf_counter() - start) * 1000.0
    except Exception:
        sys.stdout = real_stdout
        _fail(3, "Exception during solve():\n" + traceback.format_exc())
    finally:
        sys.stdout = real_stdout

    try:
        encoded = json.dumps(result)
    except (TypeError, ValueError) as exc:
        _fail(3, f"child: solve() returned non-JSON-serialisable value: {exc}\n")

    with open(result_path, "w", encoding="utf-8") as fh:
        fh.write(encoded)

    sys.stderr.write(f"__SOLVE_MS__={elapsed_ms:.6f}\n")
    sys.stderr.flush()
    os._exit(0)


if __name__ == "__main__":
    main()
