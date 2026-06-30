"""Compare a candidate's output against the expected output.

``tests.json`` declares two relevant fields:

* ``comparison``: ``"exact"`` or ``"float"``.
* ``float_tolerance``: absolute tolerance used when comparing floating-point
  numbers.

Both expected and actual values are already-parsed JSON (``dict``/``list``/
``int``/``float``/``str``/``bool``/``None``). Comparison is structural and
recursive. Even in ``exact`` mode, floating-point numbers are compared within
``float_tolerance`` so that benign representation differences (e.g. ``0.1`` vs
the nearest double) do not spuriously fail; integers are compared exactly.
"""

from __future__ import annotations

import math
from numbers import Number
from typing import Any


def outputs_match(
    expected: Any,
    actual: Any,
    comparison: str = "exact",
    float_tolerance: float = 1e-9,
) -> bool:
    """Return ``True`` if ``actual`` matches ``expected`` under the rules."""
    return _match(expected, actual, comparison, float_tolerance)


def _match(expected: Any, actual: Any, comparison: str, tol: float) -> bool:
    # bool is a subclass of int; treat it as its own type to avoid 1 == True.
    if isinstance(expected, bool) or isinstance(actual, bool):
        return type(expected) is type(actual) and expected == actual

    if isinstance(expected, Number) and isinstance(actual, Number):
        return _numbers_match(expected, actual, comparison, tol)

    if isinstance(expected, str) or isinstance(actual, str):
        return expected == actual

    if isinstance(expected, dict) and isinstance(actual, dict):
        if expected.keys() != actual.keys():
            return False
        return all(_match(expected[k], actual[k], comparison, tol) for k in expected)

    if isinstance(expected, (list, tuple)) and isinstance(actual, (list, tuple)):
        if len(expected) != len(actual):
            return False
        return all(_match(e, a, comparison, tol) for e, a in zip(expected, actual))

    return expected == actual


def _numbers_match(expected: Number, actual: Number, comparison: str, tol: float) -> bool:
    exp_is_float = isinstance(expected, float)
    act_is_float = isinstance(actual, float)

    # Pure integer comparison is always exact.
    if not exp_is_float and not act_is_float:
        return expected == actual

    # Any float involved: compare with absolute tolerance. In "float" mode this
    # is the contract; in "exact" mode it guards against representation noise.
    e = float(expected)
    a = float(actual)
    if math.isnan(e) or math.isnan(a):
        return math.isnan(e) and math.isnan(a)
    if math.isinf(e) or math.isinf(a):
        return e == a
    return abs(e - a) <= tol
