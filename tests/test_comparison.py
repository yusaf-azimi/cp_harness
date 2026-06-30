"""Tests for harness.comparison.outputs_match."""

import math

from harness.comparison import outputs_match


def test_exact_ints():
    assert outputs_match(5, 5)
    assert not outputs_match(5, 6)


def test_strings():
    assert outputs_match("abc", "abc")
    assert not outputs_match("abc", "abd")


def test_bool_not_equal_to_int():
    # bool is a subclass of int; must not treat 1 == True.
    assert not outputs_match(True, 1)
    assert not outputs_match(1, True)
    assert outputs_match(True, True)
    assert not outputs_match(True, False)


def test_nested_structures():
    a = {"xs": [1, 2, {"y": 3}], "ok": True}
    b = {"xs": [1, 2, {"y": 3}], "ok": True}
    assert outputs_match(a, b)


def test_dict_key_mismatch():
    assert not outputs_match({"a": 1}, {"b": 1})
    assert not outputs_match({"a": 1}, {"a": 1, "b": 2})


def test_list_length_mismatch():
    assert not outputs_match([1, 2, 3], [1, 2])


def test_float_tolerance_in_exact_mode():
    # Representation noise tolerated even in exact mode.
    assert outputs_match(0.1 + 0.2, 0.3, comparison="exact")


def test_float_outside_tolerance_fails():
    assert not outputs_match(1.0, 1.5, comparison="float", float_tolerance=1e-9)


def test_float_within_explicit_tolerance():
    assert outputs_match(1.0, 1.0001, comparison="float", float_tolerance=1e-3)


def test_int_compared_exactly_even_with_tolerance():
    assert not outputs_match(1000000, 1000001, comparison="float", float_tolerance=1e-3)


def test_nan_matches_nan():
    assert outputs_match(float("nan"), float("nan"), comparison="float")
    assert not outputs_match(float("nan"), 1.0, comparison="float")


def test_inf_handling():
    assert outputs_match(float("inf"), float("inf"), comparison="float")
    assert not outputs_match(float("inf"), float("-inf"), comparison="float")
    assert not outputs_match(float("inf"), 1e308, comparison="float")
