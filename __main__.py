"""Command-line interface for the evaluation harness.

Examples
--------
Evaluate a solution file against a task::

    python -m harness run tasks/<id> --solution solution.py

Evaluate a solution extracted from a saved model response::

    python -m harness run tasks/<id> --response model_reply.txt

Score the answering attempts stored in a task's ``metadata.json`` and report
``average@8``::

    python -m harness score tasks/<id>
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Optional

from .evaluator import (
    AttemptResult,
    TaskSpec,
    evaluate_solution,
    load_task,
    score_model_outcomes,
)
from .extractor import extract_solution
from .runner import RunStatus

_STATUS_LABEL = {
    RunStatus.OK: "PASS",
    RunStatus.TIME_LIMIT_EXCEEDED: "TLE",
    RunStatus.MEMORY_LIMIT_EXCEEDED: "MLE",
    RunStatus.RUNTIME_ERROR: "RTE",
    RunStatus.BAD_OUTPUT: "BAD",
    RunStatus.COMPILE_ERROR: "CE",
    RunStatus.HARNESS_ERROR: "ERR",
}


def _read_solution(args, language: str = "python") -> Optional[str]:
    if args.solution:
        with open(args.solution, "r", encoding="utf-8") as fh:
            return fh.read()
    if args.response:
        with open(args.response, "r", encoding="utf-8") as fh:
            return extract_solution(fh.read(), language)
    if args.code:
        return args.code
    return None


def _print_attempt(task: TaskSpec, result: AttemptResult, *, verbose: bool, quiet: bool) -> None:
    if not quiet:
        for o in result.outcomes:
            if o.passed:
                label = "PASS"
            elif o.status is RunStatus.OK:
                label = "WA"   # ran fine but wrong answer
            else:
                label = _STATUS_LABEL.get(o.status, "FAIL")
            mark = "+" if o.passed else "-"
            line = f"  [{mark}] {label:4s} {o.name:32s} {o.solve_time_ms:8.1f} ms  {o.peak_memory_mb:6.1f} MB"
            print(line)
            if not o.passed and verbose:
                if o.message:
                    print(f"        reason : {o.message}")
                if o.status is RunStatus.OK or o.message == "wrong answer":
                    print(f"        expected: {_trunc(o.expected)}")
                    print(f"        actual  : {_trunc(o.actual)}")

    verdict = "CORRECT" if result.is_correct else "INCORRECT"
    print(
        f"  => {verdict}  {result.tests_passed}/{result.num_tests} passed  "
        f"(max solve {result.max_solve_time_ms:.1f} ms, peak {result.peak_memory_mb:.1f} MB)"
    )


def _trunc(value, limit: int = 200) -> str:
    text = json.dumps(value)
    return text if len(text) <= limit else text[:limit] + f"... ({len(text)} chars)"


def _attempt_outcomes_list(attempt) -> list:
    """Full per-test breakdown for an attempt (used in --json reports)."""
    rows = []
    for o in attempt.result.outcomes:
        row = {
            "test_id": o.test_id,
            "name": o.name,
            "passed": o.passed,
            "status": o.status.value,
            "solve_time_ms": round(o.solve_time_ms, 3),
            "peak_memory_mb": round(o.peak_memory_mb, 2),
            "message": o.message,
        }
        if not o.passed:
            row["expected"] = _trunc(o.expected)
            row["actual"] = _trunc(o.actual)
        rows.append(row)
    return rows


def _format_attempt_stats(attempt, task) -> str:
    """A multi-line per-attempt stats block printed as each attempt finishes."""
    res = attempt.result
    resp = attempt.response
    verdict = "CORRECT" if res.is_correct else "INCORRECT"

    # Tally per-test outcomes by category and collect the failing test names.
    buckets = {"wrong-answer": 0, "TLE": 0, "MLE": 0, "RTE": 0, "BAD": 0, "CE": 0, "ERR": 0}
    failed = []
    for o in res.outcomes:
        if o.passed:
            continue
        label = "wrong-answer" if o.status is RunStatus.OK else _STATUS_LABEL.get(o.status, "ERR")
        buckets[label] += 1
        failed.append((o.name, label))
    breakdown = ", ".join(f"{n} {k}" for k, n in buckets.items() if n)

    code_len = len(attempt.extracted_solution or "")
    extracted = f"{code_len} chars" if code_len else "NONE (no code block)"

    lines = [
        f"  -> attempt {attempt.index}: {verdict}  {res.tests_passed}/{res.num_tests} passed"
        + (f"  ({breakdown})" if breakdown else ""),
        f"       tokens : prompt {resp.prompt_tokens}, reasoning {resp.reasoning_tokens}, "
        f"completion {resp.completion_tokens}  | finish {resp.finish_reason}",
        f"       time   : max solve {res.max_solve_time_ms:.1f} ms (limit {task.time_limit_ms}) "
        f"| peak mem {res.peak_memory_mb:.1f} MB (limit {task.memory_limit_mb})",
        f"       code   : extracted {extracted}",
    ]
    if failed:
        shown = ", ".join(f"{name} [{label}]" for name, label in failed[:12])
        if len(failed) > 12:
            shown += f", +{len(failed) - 12} more"
        lines.append(f"       failed : {shown}")
    return "\n".join(lines)


def _cmd_run(args) -> int:
    task = load_task(args.task)
    code = _read_solution(args, task.solution_language)
    if code is None or not code.strip():
        print("error: no solution provided (use --solution/--response/--code)", file=sys.stderr)
        return 2

    print(f"Task : {task.problem_title} ({task.problem_id})")
    print(f"Tests: {task.num_tests}   limits: {task.time_limit_ms} ms / {task.memory_limit_mb} MB   comparison: {task.comparison}   language: {task.solution_language}")
    result = evaluate_solution(task, code, stop_on_first_failure=args.stop_on_first_failure)
    _print_attempt(task, result, verbose=args.verbose, quiet=args.quiet)

    if args.json:
        _dump_json(args.json, _attempt_to_dict(result))
    return 0 if result.is_correct else 1


def _metadata_solution(entry: dict, language: str = "python") -> str:
    """Recover a stored attempt's solution code from a metadata entry."""
    code = entry.get("extracted_solution") or ""
    if not code.strip():
        code = extract_solution(entry.get("model_response", ""), language) or ""
    return code


def _cmd_score(args) -> int:
    task = load_task(args.task)
    print(f"Task : {task.problem_title} ({task.problem_id})")
    entries = task.metadata.get("model_outcomes", [])
    if not entries:
        print("No model_outcomes found in metadata.json.")
        return 1

    # Focus mode: re-evaluate a single stored attempt and show per-test detail
    # (including expected/actual with --verbose). Avoids re-running every attempt.
    if args.attempt is not None:
        if args.attempt < 1 or args.attempt > len(entries):
            print(f"error: --attempt {args.attempt} out of range (1..{len(entries)})", file=sys.stderr)
            return 2
        entry = entries[args.attempt - 1]
        code = _metadata_solution(entry, task.solution_language)
        print(
            f"Attempt {args.attempt} ({entry.get('model_tested', '?')}) - "
            f"re-evaluating the stored solution"
        )
        print(f"Tests: {task.num_tests}   limits: {task.time_limit_ms} ms / {task.memory_limit_mb} MB   comparison: {task.comparison}")
        if not code.strip():
            print("  => no solution code stored for this attempt (empty).")
            return 1
        result = evaluate_solution(task, code, stop_on_first_failure=args.stop_on_first_failure)
        _print_attempt(task, result, verbose=args.verbose, quiet=args.quiet)
        if args.json:
            _dump_json(args.json, _attempt_to_dict(result))
        return 0 if result.is_correct else 1

    report = score_model_outcomes(task, stop_on_first_failure=args.stop_on_first_failure)

    for i, attempt in enumerate(report.attempts, 1):
        verdict = "CORRECT" if attempt.is_correct else "INCORRECT"
        print(f"  attempt {i}: {verdict:9s} {attempt.tests_passed}/{attempt.num_tests}")
        if args.verbose and not attempt.is_correct:
            for o in attempt.outcomes:
                if o.passed:
                    continue
                label = "WA" if o.status is RunStatus.OK else _STATUS_LABEL.get(o.status, "FAIL")
                print(f"        - {label:4s} {o.name}: {o.message or o.status.value}")

    print(
        f"\naverage@{report.num_attempts} = {report.average_at_8:.3f} "
        f"({report.num_correct}/{report.num_attempts} attempts fully correct)"
    )
    status = "OK (<= 0.5)" if report.meets_difficulty else "FAILS (> 0.5)"
    print(f"difficulty requirement: {status}")
    if not args.verbose:
        print("(tip: add --verbose to list failing tests, or --attempt N --verbose for expected/actual)")

    if args.json:
        _dump_json(args.json, {
            "average_at_8": report.average_at_8,
            "num_attempts": report.num_attempts,
            "num_correct": report.num_correct,
            "meets_difficulty": report.meets_difficulty,
            "attempts": [_attempt_to_dict(a) for a in report.attempts],
        })
    return 0 if report.meets_difficulty else 1


def _cmd_difficulty(args) -> int:
    from .difficulty import run_difficulty, write_back_metadata

    task = load_task(args.task)
    print(f"Task : {task.problem_title} ({task.problem_id})")
    print(f"Model: {args.model}   attempts: {args.attempts}   concurrency: {args.concurrency}   limits: {task.time_limit_ms} ms / {task.memory_limit_mb} MB")
    if args.stream:
        print(f"Thinking traces -> {os.path.join(args.stream, 'attempt-NN.thinking.log')}")

    def _progress(i, n, phase):
        if i == 0:
            print(f"  {phase}...")
        else:
            print(f"  attempt {i}/{n}: {phase}...", end="\r" if phase == "generating" else "\n")

    def _done(attempt):
        print(_format_attempt_stats(attempt, task))

    run = run_difficulty(
        task,
        args.model,
        num_attempts=args.attempts,
        api_model=args.api_model,
        effort=args.effort,
        concurrency=args.concurrency,
        stream_dir=args.stream,
        on_progress=_progress,
        on_attempt_complete=_done,
    )

    print()
    for a in run.attempts:
        verdict = "CORRECT" if a.result.is_correct else "INCORRECT"
        detail = a.outcome_record["error_message"] or "all tests passed"
        print(f"  attempt {a.index}: {verdict:9s} {a.result.tests_passed}/{a.result.num_tests}  ({detail})")

    print(
        f"\naverage@{run.num_attempts} = {run.average_at_n:.3f} "
        f"({run.num_correct}/{run.num_attempts} attempts fully correct)"
    )
    status = "OK (<= 0.5)" if run.meets_difficulty else "FAILS (> 0.5)"
    print(f"difficulty requirement: {status}")

    if args.write_metadata:
        write_back_metadata(task, run)
        print(f"\nUpdated {os.path.join(task.task_dir, 'metadata.json')} (model_outcomes + pass_rate)")
    if args.json:
        _dump_json(args.json, {
            "model": run.model_label,
            "average_at_n": run.average_at_n,
            "num_attempts": run.num_attempts,
            "num_correct": run.num_correct,
            "meets_difficulty": run.meets_difficulty,
            "model_outcomes": [
                {**a.outcome_record, "tests": _attempt_outcomes_list(a)}
                for a in run.attempts
            ],
        })
    return 0 if run.meets_difficulty else 1


def _cmd_cascade(args) -> int:
    from .cascade import run_cascade
    from .difficulty import write_back_metadata

    task = load_task(args.task)
    aliases = [a.strip() for a in args.models.split(",") if a.strip()]
    overrides = {}
    for item in args.api_model or []:
        alias, _, model_id = item.partition("=")
        if model_id:
            overrides[alias.strip()] = model_id.strip()
    effort_overrides = {}
    for item in args.effort or []:
        alias, _, eff = item.partition("=")
        if eff:
            effort_overrides[alias.strip()] = eff.strip()

    print(f"Task : {task.problem_title} ({task.problem_id})")
    print(f"Cascade: {' -> '.join(aliases)}   attempts: {args.attempts}   concurrency: {args.concurrency}   escalate if average@N <= {args.escalate_threshold}")
    print("(models only see problem.md; reference.py is never sent)")
    if args.stream:
        print(f"Thinking traces -> {os.path.join(args.stream, '<model>', 'attempt-NN.thinking.log')}")
    print()

    def _on_event(kind, info):
        if kind == "model_start":
            print(f"[{info['index']}/{info['total']}] {info['label']}: generating {args.attempts} attempts...")
        elif kind == "attempt":
            if info["current"] == 0:
                print(f"    {info['phase']}...")
            else:
                print(f"    attempt {info['current']}/{info['total']}: {info['phase']}...", end="\r" if info["phase"] == "generating" else "\n")
        elif kind == "model_done":
            print(f"  => {info['label']}: average@{info['attempts']} = {info['average']:.3f} ({info['correct']}/{info['attempts']} fully correct)")
        elif kind == "stopped_early":
            print(f"  STOP: {info['label']} solved it too easily; not escalating.")

    def _done(attempt):
        print(_format_attempt_stats(attempt, task))

    result = run_cascade(
        task,
        aliases=aliases,
        num_attempts=args.attempts,
        escalate_threshold=args.escalate_threshold,
        api_model_overrides=overrides,
        effort_overrides=effort_overrides,
        concurrency=args.concurrency,
        stream_dir=args.stream,
        on_event=_on_event,
        on_attempt_complete=_done,
    )

    print("\n--- Cascade summary ---")
    for step in result.steps:
        verdict = "escalated (struggled)" if step.escalated else ("STOPPED (too easy)" if result.stopped_early and step is result.final_step else "final")
        print(f"  {step.label:12s} average@{step.run.num_attempts} = {step.run.average_at_n:.3f}   [{verdict}]")

    if result.stopped_early:
        print(f"\nResult: TOO EASY — {result.stop_reason}")
        print("Recommendation: this sample does NOT meet the difficulty bar (rework or replace).")
    elif result.final_step is not None:
        avg = result.final_step.run.average_at_n
        ok = result.meets_spec
        print(f"\nResult: authoritative model {result.final_step.label} average@{result.final_step.run.num_attempts} = {avg:.3f}")
        print(f"Difficulty bar (average@8 <= 0.5): {'MET' if ok else 'NOT MET'}")

    if args.write_metadata:
        if result.reached_authoritative and result.final_step is not None:
            write_back_metadata(task, result.final_step.run)
            print(f"\nUpdated metadata.json with {result.final_step.label} outcomes + pass_rate.")
        else:
            print("\nSkipped metadata write: cascade stopped early (too easy); no authoritative measurement.")
    if args.json:
        _dump_json(args.json, {
            "stopped_early": result.stopped_early,
            "stop_reason": result.stop_reason,
            "meets_spec": result.meets_spec,
            "steps": [
                {
                    "alias": s.alias,
                    "label": s.label,
                    "average_at_n": s.run.average_at_n,
                    "num_correct": s.run.num_correct,
                    "num_attempts": s.run.num_attempts,
                    "escalated": s.escalated,
                    "model_outcomes": [
                        {**a.outcome_record, "tests": _attempt_outcomes_list(a)}
                        for a in s.run.attempts
                    ],
                }
                for s in result.steps
            ],
        })
    return 0 if result.meets_spec else 1


def _attempt_to_dict(result: AttemptResult) -> dict:
    return {
        "is_correct": result.is_correct,
        "tests_passed": result.tests_passed,
        "num_tests": result.num_tests,
        "max_solve_time_ms": round(result.max_solve_time_ms, 3),
        "peak_memory_mb": round(result.peak_memory_mb, 2),
        "outcomes": [
            {
                "test_id": o.test_id,
                "name": o.name,
                "passed": o.passed,
                "status": o.status.value,
                "solve_time_ms": round(o.solve_time_ms, 3),
                "peak_memory_mb": round(o.peak_memory_mb, 2),
                "message": o.message,
            }
            for o in result.outcomes
        ],
    }


def _dump_json(path: str, payload: dict) -> None:
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2)
    print(f"\nWrote JSON report to {path}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="harness", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    run = sub.add_parser("run", help="evaluate a single solution against a task")
    run.add_argument("task", help="path to the task directory")
    src = run.add_mutually_exclusive_group()
    src.add_argument("--solution", help="path to a .py file defining solve(input_data)")
    src.add_argument("--response", help="path to a saved raw model response to extract code from")
    src.add_argument("--code", help="inline solution code string")
    run.add_argument("--verbose", action="store_true", help="show expected/actual for failures")
    run.add_argument("--quiet", action="store_true", help="only print the final verdict")
    run.add_argument("--stop-on-first-failure", action="store_true")
    run.add_argument("--json", help="write a JSON report to this path")
    run.set_defaults(func=_cmd_run)

    score = sub.add_parser("score", help="evaluate metadata.json model_outcomes and report average@8")
    score.add_argument("task", help="path to the task directory")
    score.add_argument(
        "--attempt",
        type=int,
        metavar="N",
        help="re-evaluate only the Nth stored attempt (1-based) and show its per-test detail",
    )
    score.add_argument(
        "--verbose",
        action="store_true",
        help="list failing tests per attempt (with --attempt also shows expected/actual)",
    )
    score.add_argument("--quiet", action="store_true", help="with --attempt, print only the verdict")
    score.add_argument("--stop-on-first-failure", action="store_true")
    score.add_argument("--json", help="write a JSON report to this path")
    score.set_defaults(func=_cmd_score)

    diff = sub.add_parser(
        "difficulty",
        help="generate N attempts with a frontier model and report average@N",
    )
    diff.add_argument("task", help="path to the task directory")
    diff.add_argument(
        "--model",
        default="opus-4.8",
        help="model alias from prompts.MODEL_CONFIGS (opus-4.8, gpt-5.4, gpt-5.5)",
    )
    diff.add_argument(
        "--api-model",
        help="override the concrete API model id (e.g. your account's Opus/GPT id)",
    )
    diff.add_argument("--attempts", type=int, default=8, help="number of attempts (default 8)")
    diff.add_argument(
        "--concurrency",
        type=int,
        default=1,
        help="number of attempts to run in parallel (default 1 = sequential)",
    )
    diff.add_argument(
        "--effort",
        help="override reasoning effort (e.g. low/medium/high/max); Opus uses max by default",
    )
    diff.add_argument(
        "--write-metadata",
        action="store_true",
        help="write model_outcomes + pass_rate back into the task's metadata.json",
    )
    diff.add_argument(
        "--stream",
        metavar="DIR",
        help="write each attempt's thinking trace to DIR/attempt-NN.thinking.log",
    )
    diff.add_argument("--json", help="write a JSON report to this path")
    diff.set_defaults(func=_cmd_difficulty)

    casc = sub.add_parser(
        "cascade",
        help="run models weakest->strongest, stopping early if a weak model solves it",
    )
    casc.add_argument("task", help="path to the task directory")
    casc.add_argument(
        "--models",
        default="haiku-4.5,sonnet-4.6,opus-4.8",
        help="comma-separated model aliases, weakest first",
    )
    casc.add_argument("--attempts", type=int, default=8, help="attempts per model (default 8)")
    casc.add_argument(
        "--concurrency",
        type=int,
        default=1,
        help="number of attempts to run in parallel per model (default 1 = sequential)",
    )
    casc.add_argument(
        "--escalate-threshold",
        type=float,
        default=0.5,
        help="escalate to the next model only if average@N <= this (else stop: too easy)",
    )
    casc.add_argument(
        "--api-model",
        action="append",
        metavar="ALIAS=ID",
        help="override an alias's API model id (repeatable), e.g. opus-4.8=claude-opus-4-8",
    )
    casc.add_argument(
        "--effort",
        action="append",
        metavar="ALIAS=EFFORT",
        help="override an alias's reasoning effort (repeatable), e.g. opus-4.8=high",
    )
    casc.add_argument(
        "--write-metadata",
        action="store_true",
        help="write the authoritative (final) model's outcomes + pass_rate into metadata.json",
    )
    casc.add_argument(
        "--stream",
        metavar="DIR",
        help="write each model's per-attempt thinking traces to DIR/<model>/attempt-NN.thinking.log",
    )
    casc.add_argument("--json", help="write a full JSON report to this path")
    casc.set_defaults(func=_cmd_cascade)

    return parser


def main(argv: Optional[list] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return args.func(args)
    except FileNotFoundError as exc:
        print(f"error: file not found: {exc.filename or exc}", file=sys.stderr)
        return 2
    except (ValueError, json.JSONDecodeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        # Kill any in-flight solution subprocesses and remove temp dirs first, so
        # the interrupt never strands an orphan process or junk temp folder.
        from .runner import cleanup_all

        sys.stderr.write("\ninterrupted; cleaning up...\n")
        sys.stderr.flush()
        cleanup_all()
        # Worker threads may still be blocked in uninterruptible network I/O (the
        # provider SDKs), which would otherwise keep the interpreter alive at
        # exit. Force a prompt termination instead of hanging on thread joins.
        os._exit(130)


if __name__ == "__main__":
    raise SystemExit(main())
