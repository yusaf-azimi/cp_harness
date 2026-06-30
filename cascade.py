"""Cost-saving difficulty cascade.

Problems that are easily solved by a cheaper model (e.g. Sonnet or Haiku) are
unlikely to be hard for a stronger one, so they can be filtered out before
spending on the authoritative models.

This module runs a sequence of models from weakest to strongest. After each
model it measures ``average@N`` and decides:

* If the model **solves the task too easily** (``average@N`` strictly above the
  escalation threshold), the cascade **stops early** — the task is too easy to
  justify running the stronger, more expensive models.
* Otherwise (the model **struggled**), it **escalates** to the next model.

Only if every weaker model struggles do we reach the authoritative model
(e.g. Opus 4.8), whose ``average@N`` is the difficulty measurement
(must be ``<= 0.5``).

Note: models only ever receive ``problem.md`` (via :mod:`harness.difficulty`).
The reference solution is never shown to any model, so there is no answer leak.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional

from .difficulty import DifficultyRun, run_difficulty
from .evaluator import TaskSpec
from .prompts import DEFAULT_CASCADE, MODEL_CONFIGS

# Difficulty bar: a sample is acceptably hard iff average@8 <= 0.5.
DIFFICULTY_BAR = 0.5


@dataclass
class CascadeStep:
    alias: str
    label: str
    run: DifficultyRun
    escalated: bool          # did we move on to a stronger model after this?


@dataclass
class CascadeResult:
    task: TaskSpec
    steps: List[CascadeStep] = field(default_factory=list)
    stopped_early: bool = False
    stop_reason: str = ""

    @property
    def final_step(self) -> Optional[CascadeStep]:
        return self.steps[-1] if self.steps else None

    @property
    def reached_authoritative(self) -> bool:
        """True if the last (strongest) configured model was actually run."""
        return bool(self.steps) and not self.stopped_early

    @property
    def meets_spec(self) -> bool:
        """True only if the strongest model ran and scored <= the difficulty bar.

        If the cascade stopped early because a weaker model solved the task, the
        sample is too easy and does NOT meet the bar.
        """
        if self.stopped_early or not self.steps:
            return False
        return self.final_step.run.average_at_n <= DIFFICULTY_BAR


def run_cascade(
    task: TaskSpec,
    *,
    aliases: Optional[List[str]] = None,
    num_attempts: int = 8,
    escalate_threshold: float = DIFFICULTY_BAR,
    api_model_overrides: Optional[Dict[str, str]] = None,
    effort_overrides: Optional[Dict[str, str]] = None,
    concurrency: int = 1,
    stream_dir: Optional[str] = None,
    on_event: Optional[Callable[[str, dict], None]] = None,
    on_attempt_complete: Optional[Callable] = None,
) -> CascadeResult:
    """Run models weakest-to-strongest, stopping early if one solves the task.

    Parameters
    ----------
    aliases
        Ordered model aliases (default :data:`DEFAULT_CASCADE`).
    escalate_threshold
        Escalate to the next model only if the current model's ``average@N`` is
        ``<=`` this value (i.e. it struggled). If ``average@N`` is strictly
        greater, the task is judged too easy and the cascade stops.
    """
    aliases = aliases or list(DEFAULT_CASCADE)
    api_model_overrides = api_model_overrides or {}
    effort_overrides = effort_overrides or {}
    result = CascadeResult(task=task)

    for i, alias in enumerate(aliases):
        if alias not in MODEL_CONFIGS:
            raise ValueError(f"unknown model alias {alias!r}; choices: {sorted(MODEL_CONFIGS)}")
        label = MODEL_CONFIGS[alias]["label"]
        is_last = i == len(aliases) - 1

        if on_event:
            on_event("model_start", {"alias": alias, "label": label, "index": i + 1, "total": len(aliases)})

        # Give each model its own subfolder of thinking traces.
        model_stream_dir = os.path.join(stream_dir, alias) if stream_dir else None

        run = run_difficulty(
            task,
            alias,
            num_attempts=num_attempts,
            api_model=api_model_overrides.get(alias),
            effort=effort_overrides.get(alias),
            concurrency=concurrency,
            stream_dir=model_stream_dir,
            on_progress=(lambda c, n, phase, _l=label: on_event("attempt", {"label": _l, "current": c, "total": n, "phase": phase}) if on_event else None),
            on_attempt_complete=on_attempt_complete,
        )
        avg = run.average_at_n

        if on_event:
            on_event("model_done", {"alias": alias, "label": label, "average": avg, "correct": run.num_correct, "attempts": run.num_attempts})

        # Decide: solved too easily -> stop; struggled -> escalate.
        solved_easily = avg > escalate_threshold
        will_escalate = (not solved_easily) and (not is_last)

        result.steps.append(CascadeStep(alias=alias, label=label, run=run, escalated=will_escalate))

        if solved_easily:
            result.stopped_early = True
            result.stop_reason = (
                f"{label} solved the task with average@{run.num_attempts}={avg:.3f} "
                f"> threshold {escalate_threshold:.2f}; task is too easy to escalate."
            )
            if on_event:
                on_event("stopped_early", {"label": label, "average": avg})
            break

    return result
