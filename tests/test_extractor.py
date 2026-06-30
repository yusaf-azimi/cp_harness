"""Tests for harness.extractor.extract_solution."""

from harness.extractor import extract_solution


def test_returns_none_for_empty():
    assert extract_solution("") is None
    assert extract_solution(None) is None


def test_extracts_single_python_block():
    resp = "blah\n```python\ndef solve(x):\n    return x\n```\nthanks"
    assert extract_solution(resp) == "def solve(x):\n    return x"


def test_prefers_last_python_block():
    resp = (
        "```python\ndef solve(x):\n    return 1\n```\n"
        "some text\n"
        "```python\ndef solve(x):\n    return 2\n```\n"
    )
    assert extract_solution(resp) == "def solve(x):\n    return 2"


def test_prefers_tagged_block_over_untagged():
    resp = (
        "```\njust some pseudocode\n```\n"
        "```python\ndef solve(x):\n    return 42\n```\n"
    )
    assert extract_solution(resp) == "def solve(x):\n    return 42"


def test_falls_back_to_last_untagged_block():
    resp = "```\ndef solve(x):\n    return 7\n```"
    assert extract_solution(resp) == "def solve(x):\n    return 7"


def test_bare_code_with_solve_signature():
    resp = "def solve(input_data):\n    return input_data"
    assert extract_solution(resp) == resp


def test_bare_text_without_solve_returns_none():
    assert extract_solution("I cannot solve this problem.") is None


def test_python_tag_aliases():
    for tag in ("python", "py", "python3"):
        resp = f"```{tag}\ndef solve(x):\n    return 1\n```"
        assert extract_solution(resp) == "def solve(x):\n    return 1"


def test_cpp_language_prefers_cpp_block():
    resp = (
        "```python\ndef solve(x):\n    return 1\n```\n"
        "```cpp\nnlohmann::json solve(const nlohmann::json& in){return in;}\n```\n"
    )
    out = extract_solution(resp, language="cpp")
    assert "nlohmann::json solve" in out
    assert "def solve" not in out


def test_cpp_signature_fallback():
    resp = "nlohmann::json solve(const nlohmann::json& in) { return in; }"
    assert extract_solution(resp, language="cpp") == resp
