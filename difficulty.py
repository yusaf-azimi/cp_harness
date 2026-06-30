"""Generate answering attempts with a frontier model and measure difficulty.

This ties the model clients (:mod:`harness.models`) to the evaluator
(:mod:`harness.evaluator`): it asks the configured model to solve a task ``N``
times using the configured system prompt and settings, runs every attempt
against the unit tests, and reports ``average@N`` (the proportion of attempts
that pass *all* tests). This must be ``<= 0.5`` to meet the difficulty bar.

It also builds ``model_outcomes`` records matching the ``metadata.json`` schema,
which can optionally be written back into the task's ``metadata.json``.
"""

from __future__ import annotations

import json
import os
import threading
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from dataclasses import dataclass, field
from typing import List, Optional

from .evaluator import AttemptResult, TaskSpec, evaluate_reference_solution, evaluate_solution
from .extractor import extract_solution
from .models import ModelResponse, generate
from .prompts import MODEL_CONFIGS, build_messages


@dataclass
class GeneratedAttempt:
    index: int
    response: ModelResponse
    extracted_solution: Optional[str]
    result: AttemptResult
    outcome_record: dict


@dataclass
class DifficultyRun:
    task: TaskSpec
    model_label: str
    attempts: List[GeneratedAttempt] = field(default_factory=list)

    @property
    def num_attempts(self) -> int:
        return len(self.attempts)

    @property
    def num_correct(self) -> int:
        return sum(1 for a in self.attempts if a.result.is_correct)

    @property
    def average_at_n(self) -> float:
        return self.num_correct / self.num_attempts if self.num_attempts else 0.0

    @property
    def meets_difficulty(self) -> bool:
        return self.average_at_n <= 0.5


def read_problem_statement(task: TaskSpec) -> str:
    with open(os.path.join(task.task_dir, "problem.md"), "r", encoding="utf-8") as fh:
        return fh.read()


class _ThinkingLog:
    """Per-attempt sink that streams a model's ``thinking`` deltas to a file.

    The file is created lazily on the first thinking delta and flushed after
    each write so it can be tailed live during long runs. Only the thinking
    trace is written; the full response/answer is persisted via metadata.json.
    """

    def __init__(self, path: str, header: str = "") -> None:
        self._path = path
        self._header = header
        self._fh = None
        self._lock = threading.Lock()

    def on_event(self, kind: str, text: str) -> None:
        if kind != "thinking" or not text:
            return
        with self._lock:
            if self._fh is None:
                self._fh = open(self._path, "w", encoding="utf-8")
                if self._header:
                    self._fh.write(self._header)
            self._fh.write(text)
            self._fh.flush()

    def close(self) -> None:
        with self._lock:
            if self._fh is not None:
                self._fh.close()
                self._fh = None


def _run_one_attempt(index, config, messages, language, task, max_retries, model_label, stream_dir):
    """Generate + evaluate a single attempt. Returns (GeneratedAttempt, error)."""
    log = None
    on_event = None
    if stream_dir:
        os.makedirs(stream_dir, exist_ok=True)
        path = os.path.join(stream_dir, f"attempt-{index:02d}.thinking.log")
        log = _ThinkingLog(path, f"# thinking trace - attempt {index} ({model_label})\n\n")
        on_event = log.on_event

    try:
        response, gen_error = _generate_with_retry(
            config, messages["system"], messages["user"], max_retries, on_event
        )
    finally:
        if log is not None:
            log.close()

    if gen_error is not None:
        attempt = _make_attempt(
            index, task, response, None,
            model_label=model_label,
            error_prefix=f"generation failed: {gen_error}",
        )
        return attempt, gen_error

    solution = extract_solution(response.text, language)
    attempt = _make_attempt(index, task, response, solution, model_label=model_label)
    return attempt, None


def run_difficulty(
    task: TaskSpec,
    model_alias: str,
    *,
    num_attempts: int = 8,
    api_model: Optional[str] = None,
    effort: Optional[str] = None,
    max_retries: int = 2,
    concurrency: int = 1,
    stream_dir: Optional[str] = None,
    on_progress=None,
    on_attempt_complete=None,
) -> DifficultyRun:
    """Generate ``num_attempts`` solutions and evaluate each against the tests.

    ``concurrency`` > 1 runs that many *attempts* in parallel via a thread pool
    (each attempt is an independent, I/O-bound model call). The tests within an
    attempt always run sequentially so time/memory measurements stay accurate.
    The returned attempts are always ordered by index regardless of completion
    order.

    ``stream_dir``: if set, each attempt's streamed thinking trace is written to
    ``<stream_dir>/attempt-NN.thinking.log``.
    """
    if model_alias not in MODEL_CONFIGS:
        raise ValueError(
            f"unknown model alias {model_alias!r}; choices: {sorted(MODEL_CONFIGS)}"
        )
    config = dict(MODEL_CONFIGS[model_alias])
    if api_model:
        config["api_model"] = api_model
    if effort:
        # Override reasoning effort for whichever provider this model uses.
        config["effort"] = effort
        config["reasoning_effort"] = effort

    language = task.solution_language
    messages = build_messages(read_problem_statement(task), language)
    model_label = config["label"]
    run = DifficultyRun(task=task, model_label=model_label)
    if stream_dir:
        os.makedirs(stream_dir, exist_ok=True)

    def _one(index):
        return _run_one_attempt(
            index, config, messages, language, task, max_retries, model_label, stream_dir
        )

    indices = list(range(1, num_attempts + 1))
    workers = max(1, int(concurrency or 1))

    if workers == 1:
        for i in indices:
            if on_progress:
                on_progress(i, num_attempts, "generating")
            attempt, gen_error = _one(i)
            if gen_error is not None and on_progress:
                # A real API/infra error (not a model mistake): surface it loudly.
                on_progress(i, num_attempts, f"GENERATION ERROR: {gen_error}")
            run.attempts.append(attempt)
            if on_attempt_complete:
                on_attempt_complete(attempt)
        return run

    # Parallel: run attempts concurrently, report as each finishes, but keep the
    # final list ordered by attempt index.
    results = {}
    if on_progress:
        on_progress(0, num_attempts, f"running {num_attempts} attempts (concurrency {workers})")
    pool = ThreadPoolExecutor(max_workers=workers)
    try:
        futures = {pool.submit(_one, i): i for i in indices}
        # Poll with a short timeout instead of blocking indefinitely: on Windows
        # a bare blocking wait (e.g. as_completed) is not interruptible, so Ctrl+C
        # would not be delivered until a worker finished. Returning to Python every
        # ~0.2s lets a pending KeyboardInterrupt surface promptly.
        pending = set(futures)
        while pending:
            done, pending = wait(pending, timeout=0.2, return_when=FIRST_COMPLETED)
            for fut in done:
                i = futures[fut]
                attempt, gen_error = fut.result()
                results[i] = attempt
                if gen_error is not None and on_progress:
                    on_progress(i, num_attempts, f"GENERATION ERROR: {gen_error}")
                if on_attempt_complete:
                    on_attempt_complete(attempt)
    finally:
        # On Ctrl+C do NOT block waiting for in-flight model calls to finish;
        # cancel any not-yet-started attempts and return so the interrupt can
        # propagate (the CLI then force-exits).
        pool.shutdown(wait=False, cancel_futures=True)
    run.attempts = [results[i] for i in indices]
    return run


def _generate_with_retry(config, system, user, max_retries, on_event=None):
    """Return (ModelResponse, error_str_or_None) with simple backoff retries."""
    import time

    last_exc = None
    for attempt in range(max_retries + 1):
        try:
            return generate(config, system, user, on_event=on_event), None
        except Exception as exc:  # noqa: BLE001 - report any provider error
            last_exc = exc
            if attempt < max_retries:
                time.sleep(2.0 * (attempt + 1))
    return ModelResponse(text="", finish_reason="error"), str(last_exc)


def _make_attempt(
    index: int,
    task: TaskSpec,
    response: ModelResponse,
    solution: Optional[str],
    *,
    model_label: str = "",
    error_prefix: str = "",
) -> GeneratedAttempt:
    if solution and solution.strip():
        result = evaluate_solution(task, solution)
        error_message = error_prefix
        if not result.is_correct and not error_message:
            error_message = _summarise_failure(result)
    else:
        result = AttemptResult(
            num_tests=task.num_tests,
            tests_passed=0,
            is_correct=False,
            max_solve_time_ms=0.0,
            total_solve_time_ms=0.0,
            peak_memory_mb=0.0,
            error_message="no solution extracted",
        )
        lang_label = "C++" if getattr(task, "solution_language", "python") == "cpp" else "Python"
        if error_prefix:
            error_message = error_prefix
        elif response.finish_reason == "max_tokens":
            error_message = (
                f"response truncated at max_tokens "
                f"({response.completion_tokens} output tokens incl. reasoning) - "
                f"model exhausted its budget before emitting a {lang_label} code block"
            )
        else:
            error_message = f"no {lang_label} code block found in response"

    record = {
        "attempt": index,
        "model_tested": model_label,
        "trace_id": response.trace_id,
        "finish_reason": response.finish_reason,
        "prompt_tokens": response.prompt_tokens,
        "reasoning_tokens": response.reasoning_tokens,
        "completion_tokens": response.completion_tokens,
        "model_response": response.text,
        "extracted_solution": solution or "",
        "tests_passed": result.tests_passed,
        "execution_time_ms": round(result.max_solve_time_ms, 3),
        "error_message": error_message,
        "is_correct": result.is_correct,
    }
    return GeneratedAttempt(
        index=index,
        response=response,
        extracted_solution=solution,
        result=result,
        outcome_record=record,
    )


def _summarise_failure(result: AttemptResult) -> str:
    for o in result.outcomes:
        if not o.passed:
            base = o.message or o.status.value
            return f"{o.name}: {base}"
    return ""


def write_back_metadata(task: TaskSpec, run: DifficultyRun) -> None:
    """Update the task's ``metadata.json`` with outcomes and ``pass_rate``."""
    path = os.path.join(task.task_dir, "metadata.json")
    with open(path, "r", encoding="utf-8") as fh:
        meta = json.load(fh)

    meta["model_outcomes"] = [a.outcome_record for a in run.attempts]
    meta.setdefault("metadata", {})
    meta["metadata"]["pass_rate"] = round(run.average_at_n, 4)

    # Record the reference solution's own stats (placed after model_outcomes).
    meta.pop("reference_solution", None)
    meta["reference_solution"] = evaluate_reference_solution(task)

    with open(path, "w", encoding="utf-8") as fh:
        json.dump(meta, fh, indent=2)
        fh.write("\n")
