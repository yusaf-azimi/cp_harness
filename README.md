# Evaluation Harness

A self-contained harness that evaluates a **Python** `solve(input_data: dict)`
or **C++** `nlohmann::json solve(const nlohmann::json&)` solution against a
competitive-coding task and reports per-test and aggregate results,
including the `average@8` difficulty metric.

It covers the full pipeline: the `json-stdio` IO mode, `time_ms`/`memory_mb`
resource limits, `exact`/`float` comparison, regex code extraction, the Python
**and** C++17 system prompts, and the difficulty models (**Opus 4.8** and
**GPT-5.4**, the two authoritative models) with their settings.

The solution language is taken from each task's `metadata.json`
(`solution_language: "python"` or `"cpp"`), so the same commands work for both.

## Common commands

```bash
# 1. Check a reference/candidate solution passes all tests
python -m harness run tasks/<id> --solution reference.py --verbose

# 2. Score the answering attempts already stored in metadata.json (no API calls)
python -m harness score tasks/<id>
python -m harness score tasks/<id> --attempt 1 --verbose   # one attempt, which tests failed

# 3. Measure difficulty: 8 attempts with an authoritative model, write results back
python -m harness difficulty tasks/<id> --model opus-4.8 --attempts 8 --write-metadata
python -m harness difficulty tasks/<id> --model gpt-5.4  --attempts 8 --json diff.json
python -m harness difficulty tasks/<id> --model opus-4.8 --attempts 8 --concurrency 4   # run attempts in parallel
python -m harness difficulty tasks/<id> --model opus-4.8 --attempts 8 --stream traces/  # save thinking traces

# 4. Cheap pre-filter cascade (haiku -> sonnet -> opus), stop early if too easy
python -m harness cascade tasks/<id> --attempts 8 --concurrency 4 --json cascade.json

# 5. Quick smoke test (1 cheap attempt)
python -m harness difficulty tasks/<id> --model haiku-4.5 --attempts 1

# 6. Run the unit tests (no API calls)
cd harness && pytest -m "not slow"
```

## Installation

The harness is a Python package run as `python -m harness` from the directory
that contains the `harness/` folder. Requires Python 3.9+.

```bash
pip install -r harness/requirements.txt
```

`psutil` is required for the sandboxed runner. `anthropic` / `openai` are only
needed for the model-driven `difficulty` and `cascade` commands; `run` and
`score` work without them. For those commands, set `ANTHROPIC_API_KEY` and/or
`OPENAI_API_KEY` in your environment.

For **C++ tasks** (`solution_language: "cpp"`) you also need a C++17 compiler.
The harness auto-detects `g++`/`clang++` on `PATH` (and common MinGW install
locations); override with `HARNESS_CXX=/path/to/g++`. The `nlohmann/json.hpp`
header is bundled under `harness/include/`, so candidate solutions can
`#include <nlohmann/json.hpp>` without any extra setup. On Windows the binary is
linked statically so no MinGW runtime DLLs are needed; on Linux/macOS it links
dynamically against the system C++ runtime (Apple clang does not support
`-static`). Works the same on Windows, Linux and macOS.

## Task format

A task is a directory laid out as:

```
<problem_id>/
    problem.md
    reference.py | reference.cpp   # solution_language decides which
    metadata.json     # resource_limits.time_ms / memory_mb, solution_language, model_outcomes, ...
    tutorial.md
    tests.json        # io_mode, comparison, float_tolerance, tests[]
```

The harness reads `metadata.json` (for the time/memory limits and the embedded
answering attempts) and `tests.json` (for the `comparison`/`float_tolerance`
settings and the list of `{input, expected_output}` tests).

## IO mode: `json-stdio`

Each test is run in a fresh subprocess. The test `input` (a JSON object) is fed
on stdin and passed to `solve` as `input_data`, and the JSON-encoded return
value is compared against `expected_output`. The return value is captured via a
private result file, so stray `print`/`std::cout` output in the solution cannot
corrupt the judged output.

* **Python**: `solve(input_data: dict)` is imported and called in-process.
* **C++**: the candidate (which defines `nlohmann::json solve(const
  nlohmann::json&)`) is compiled **once** with a generated `main` shim, then the
  resulting binary is run per test. Compilation failures surface as a `CE`
  (compile error) verdict on every test.

## Resource limits

* **Time** — judged on the pure `solve()` wall time measured inside the child
  (so interpreter startup and import are excluded). The whole subprocess is also
  hard-killed if it overruns a generous wall budget (`time_ms` + 5 s).
* **Memory** — a background thread polls the child's RSS via `psutil` and kills
  it if it exceeds `memory_mb`. Works on Windows, Linux and macOS.

Requires `psutil`.

## Comparison

* `exact` — structural, recursive equality. Integers compared exactly; any
  floating-point values compared within `float_tolerance` to absorb
  representation noise.
* `float` — same, with `float_tolerance` as the contract for all numbers.

## Usage

Run a single solution file against a task:

```bash
python -m harness run tasks/<problem_id> --solution path/to/solution.py --verbose
```

Extract and run the solution from a saved raw model response:

```bash
python -m harness run tasks/<problem_id> --response model_reply.txt
```

Inline code:

```bash
python -m harness run tasks/<problem_id> --code "def solve(input_data): return 0"
```

Score the answering attempts stored in `metadata.json` and report `average@8`:

```bash
python -m harness score tasks/<problem_id>
```

Generate attempts with a frontier model (Opus 4.8 / GPT-5.x) using the
configured system prompt and settings, then evaluate them and report
`average@8`:

```bash
python -m harness difficulty tasks/<problem_id> --model opus-4.8 --attempts 8
```

Useful flags: `--verbose` (show expected/actual on failure), `--quiet` (verdict
only), `--stop-on-first-failure`, and `--json <path>` (machine-readable report).

Exit codes: `0` = correct / meets difficulty, `1` = incorrect / fails
difficulty, `2` = usage error.

## Per-test verdicts

| Label | Meaning |
|-------|---------|
| `PASS` | output matched `expected_output` |
| `FAIL` (wrong answer) | ran fine but output mismatched |
| `TLE`  | exceeded the time limit |
| `MLE`  | exceeded the memory limit |
| `RTE`  | solution raised an exception / crashed |
| `BAD`  | output was not valid JSON |
| `CE`   | C++ solution failed to compile |
| `ERR`  | harness-level failure |

A solution is `CORRECT` only if it passes **all** tests, matching the
convention used for `average@8` (which must be `<= 0.5`).

## Measuring difficulty with a frontier model

The `difficulty` command runs the difficulty methodology end to end: it sends
the Python system prompt plus `problem.md` to the model, `N` times (default 8),
with the configured settings, then extracts and evaluates each response and
reports `average@N` (must be `<= 0.5`).

Settings (from `harness/prompts.py`, applied in `harness/models.py`):

| Model | Provider | Max tokens | Reasoning / thinking | Authoritative? |
|-------|----------|-----------|----------------------|----------------|
| Opus 4.8 (`opus-4.8`) | Anthropic | 128,000 | extended thinking enabled (Adaptive / Max) | yes |
| GPT-5.4 (`gpt-5.4`) | OpenAI | 128,000 | reasoning enabled, effort `xhigh` | yes |
| GPT-5.5 (`gpt-5.5`) | OpenAI | 128,000 | reasoning enabled, effort `xhigh` | no (extra) |
| Sonnet 4.6 (`sonnet-4.6`) | Anthropic | 32,000 | none | no (pre-filter) |
| Haiku 4.5 (`haiku-4.5`) | Anthropic | 16,000 | none | no (pre-filter) |

The **final** difficulty assessment should use Opus 4.8 or GPT-5.4. The other
aliases are only for the cheaper pre-filter cascade.

Setup:

```bash
# Anthropic (Opus)
$env:ANTHROPIC_API_KEY = "sk-ant-..."     # PowerShell
# OpenAI (GPT)
$env:OPENAI_API_KEY = "sk-..."
```

Run 8 attempts and write `model_outcomes` + `pass_rate` back into the task's
`metadata.json`:

```bash
python -m harness difficulty tasks/<id> --model opus-4.8 --attempts 8 --write-metadata
python -m harness difficulty tasks/<id> --model gpt-5.5  --attempts 8 --json diff.json
```

When `--write-metadata` is used, the harness also evaluates the task's own
`reference.py`/`reference.cpp` and appends a `reference_solution` record (after
`model_outcomes`) capturing its `tests_passed`, `execution_time_ms`,
`execution_memory_mb`, `failure_reason`, and `is_correct`. This is a built-in
sanity check that the reference still passes all tests within the configured
limits:

```jsonc
"reference_solution": {
  "language": "cpp",
  "tests_passed": 51,
  "execution_time_ms": 32.144,
  "execution_memory_mb": 2.008,
  "failure_reason": "",
  "is_correct": true
}
```

### Running attempts in parallel (`--concurrency`)

Attempts are independent, I/O-bound model calls, so they can run concurrently.
Add `--concurrency N` to `difficulty` (or `cascade`) to run up to `N` attempts
at once through a thread pool. The default is `1` (sequential).

```bash
# 8 attempts, 4 in flight at a time (~halves wall-clock time)
python -m harness difficulty tasks/<id> --model opus-4.8 --attempts 8 --concurrency 4 --write-metadata
```

Notes:
* Only **attempts** are parallelized. The tests *within* an attempt always run
  sequentially so the measured `solve()` time and peak memory stay accurate (CPU
  contention from parallel tests would inflate them and cause flaky TLE/MLE).
* Results are always returned ordered by attempt index regardless of which
  attempt finishes first; per-attempt stats print as each one completes.
* Mind provider **rate limits** — pick `N` to match your account's quota.
* **Ctrl+C** stops promptly and cleanly: queued attempts are cancelled, any
  in-flight solution subprocesses are killed, temporary working directories are
  removed, and the CLI then exits without waiting for in-flight model calls to
  return. No orphan processes or `harness_*` temp folders are left behind.

### Saving the model's thinking (`--stream DIR`)

Generation is the slow part. Pass `--stream DIR` to capture each attempt's
**thinking trace** to a file you can tail live during long runs:

```bash
python -m harness difficulty tasks/<id> --model opus-4.8 --attempts 8 --concurrency 4 --stream traces/
# -> traces/attempt-01.thinking.log, traces/attempt-02.thinking.log, ...
```

For `cascade`, traces are nested per model: `traces/<model>/attempt-NN.thinking.log`.

Notes:
* Only the **thinking trace** is written to these logs; the full response and the
  extracted solution are saved in `metadata.json` (with `--write-metadata`) or
  the `--json` report.
* A log file is created lazily on the first thinking delta, so an attempt that
  streams no thinking produces no file.
* Anthropic (Opus 4.8) defaults `thinking.display` to `"omitted"` (no thinking
  text is sent); the harness sets `display: "summarized"` automatically whenever
  a stream sink is active so the trace is non-empty. OpenAI streams a reasoning
  **summary** (the raw chain-of-thought is not exposed by the API).
* `--stream` works with `--concurrency`: each attempt writes its own file, so
  there is no interleaving. It is for visibility and does not speed up generation
  (evaluation still begins only after a response fully arrives).
* `reasoning_tokens`: OpenAI reports these separately. Anthropic bundles thinking
  into `completion_tokens` and currently returns `output_tokens_details = null`
  (no separate breakdown), so Opus shows `reasoning_tokens: 0` — an API
  limitation, not a harness bug. The harness reads `usage.output_tokens_details.thinking_tokens`
  and will surface it automatically once the API populates it.
* At `effort: max` Opus may exhaust the 128k `max_tokens` budget while thinking
  on hard problems, returning `finish_reason: max_tokens` with no code. This is
  documented Anthropic behavior for max effort (not a bug); the attempt is scored
  as incorrect with a "response truncated at max_tokens" message.

> The model aliases use forward-looking ids (`claude-opus-4-8`, `gpt-5.5`). If
> your account exposes a different concrete id, override it without touching code
> via `--api-model <id>` (e.g. `--model opus-4.8 --api-model claude-opus-4-8-20XXXXXX`).

The command exits `0` when `average@N <= 0.5` (meets the difficulty bar) and `1`
otherwise. Each generated attempt becomes a `model_outcomes` record matching the
`metadata.json` schema (`trace_id`, token counts, `model_response`,
`extracted_solution`, `tests_passed`, `is_correct`, ...).

Already have saved responses (no API call needed)? Drop them into
`metadata.json`'s `model_outcomes` (as `model_response` or `extracted_solution`)
and run `python -m harness score tasks/<id>`.

## Cost-saving cascade

Pre-filtering with cheaper models before spending on the authoritative ones
saves cost. The `cascade` command runs models weakest-to-strongest and **stops
early** as soon as a model solves the task too easily (the sample is then too
easy to meet the difficulty bar):

```bash
python -m harness cascade tasks/<id> --models haiku-4.5,sonnet-4.6,opus-4.8 --attempts 8
```

* If a weak model's `average@N` is **above** `--escalate-threshold` (default
  `0.5`), the task is judged too easy and the cascade stops — no money spent on
  the stronger models.
* Only if every weaker model struggles do we reach the authoritative model
  (e.g. Opus 4.8), whose `average@N` is the difficulty measurement.

Per-alias overrides (repeatable): `--api-model opus-4.8=claude-opus-4-8`,
`--effort opus-4.8=high`. `--write-metadata` only writes when the cascade
actually reached the authoritative model (never on an early stop).

## Seeing which tests failed

* **A previously-run attempt** stored in `metadata.json` — re-run just that one
  and see exactly which tests fail (with `expected`/`actual`):

```bash
python -m harness score tasks/<id> --attempt 1 --verbose
```

  This recovers the attempt's `extracted_solution` (or extracts it from
  `model_response`) and evaluates it against every test. List failing tests
  across *all* stored attempts with `python -m harness score tasks/<id> --verbose`.

* **Live (model runs)**: each attempt prints a `failed :` line listing every
  failing test and its category, e.g.
  `failed : line_five [wrong-answer], wide_mixed_n20 [MLE]`.
* **Full report**: pass `--json <path>` to `run`, `score`, `difficulty`, or
  `cascade`. Each attempt's `tests`/`outcomes` array carries every test's result,
  with truncated `expected`/`actual` for failures.
* `metadata.json` keeps only `tests_passed` and the first `error_message` per
  attempt (matching the metadata schema); use the options above for the full picture.

## Programmatic API

```python
from harness import load_task, evaluate_solution, score_model_outcomes

task = load_task("tasks/<problem_id>")
result = evaluate_solution(task, open("solution.py").read())
print(result.is_correct, result.tests_passed, result.num_tests)

report = score_model_outcomes(task)
print(report.average_at_8, report.meets_difficulty)
```

## Module layout

| Module | Responsibility |
|--------|----------------|
| `extractor.py` | pull the last Python/C++ code block out of a model response |
| `comparison.py` | structural output comparison (exact / float tolerance) |
| `_child.py` | the Python `json-stdio` subprocess wrapper that runs `solve` |
| `runner.py` | prepare (Python file / C++ compile) + run + enforce limits |
| `include/nlohmann/json.hpp` | bundled JSON header for C++ solutions |
| `evaluator.py` | load a task, run all tests, compute `average@8` |
| `prompts.py` | system prompt + per-model difficulty settings |
| `models.py` | Anthropic / OpenAI clients (one attempt per call) |
| `difficulty.py` | generate N attempts (optionally in parallel), evaluate, build `model_outcomes` |
| `cascade.py` | run models weakest->strongest with early stopping |
| `__main__.py` | command-line interface |
| `tests/` | pytest unit-test suite (run `pytest` from the `harness/` dir) |

## Running the tests

```bash
pip install -r harness/requirements.txt      # includes pytest
cd harness && pytest                          # full suite
cd harness && pytest -m "not slow"            # skip the slower memory-limit test
```

The suite mocks the provider client, so it makes **no API calls**. C++ runner
tests are skipped automatically when no C++17 compiler is available.
