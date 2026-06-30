"""System prompts and model configuration used to generate answering attempts.

The system prompts below instruct the model to emit a single fenced solution in
the expected ``solve`` form (Python 3.11 and C++17 variants). The user message
is the full problem statement (`problem.md`).
"""

from __future__ import annotations

# Python 3.11 variant.
PYTHON_SYSTEM_PROMPT = """\
You are an expert competitive programmer solving problems in Python (3.11).
Format:
```python
from collections import defaultdict # any needed imports from the standard library
def solve(input_data: dict):
# Your solution
return result
```
Rules:
- Include necessary imports at the top
- Define `solve(input_data: dict)` that returns the result
- Do NOT include main() or if __name__ blocks
- Put your final solution in a single ```python code block. If you include multiple code blocks, only the last one will be used."""


# C++17 variant.
CPP_SYSTEM_PROMPT = """\
You are an expert competitive programmer solving problems in C++ (C++17).
Format:
```cpp
#include <nlohmann/json.hpp>
#include <vector>
// any other standard library headers
nlohmann::json solve(const nlohmann::json& input_data) {
// Your solution
return result;
}
```
Rules:
- Include `<nlohmann/json.hpp>` for JSON handling (provided, do not implement yourself)
- Define `solve(const nlohmann::json& input_data)` that returns `nlohmann::json`
- Do NOT include a main() function
- Use `nlohmann::json` to access input fields (e.g. `input_data["key"]`)
- Return a `nlohmann::json` value as the result"""


_CPP_LANGS = {"cpp", "c++", "cxx", "cpp17", "c++17", "cc"}


def system_prompt_for(language: str) -> str:
    """Return the system prompt for ``language``."""
    return CPP_SYSTEM_PROMPT if language.lower() in _CPP_LANGS else PYTHON_SYSTEM_PROMPT


# Model settings keyed by a short alias.
#
# The *authoritative* difficulty models are **Opus 4.8** and **GPT-5.4** (both
# 128k tokens; Opus: adaptive thinking / effort Max; GPT: reasoning xhigh). The
# final difficulty assessment should use one of these two.
#
# ``haiku-4.5`` / ``sonnet-4.6`` are cheaper models for the pre-filter cascade
# (a cheaper model performs an initial difficulty assessment). ``gpt-5.5`` is a
# convenience alias (same settings as 5.4) for accounts where that id is
# available; it is not authoritative.
#
# ``thinking_budget`` (Anthropic) enables extended thinking with that many
# tokens; omit/None to disable. ``reasoning_effort`` (OpenAI) sets effort.
MODEL_CONFIGS = {
    # ---- Pre-filter cascade (cheap -> capable) -----------------------------
    "haiku-4.5": {
        "provider": "anthropic",
        "api_model": "claude-haiku-4-5-20251001",
        "label": "Haiku 4.5",
        "max_tokens": 16_000,
        "thinking_budget": None,              # fast/cheap, no extended thinking
    },
    "sonnet-4.6": {
        "provider": "anthropic",
        "api_model": "claude-sonnet-4-6",
        "label": "Sonnet 4.6",
        "max_tokens": 32_000,
        "thinking_budget": None,
    },
    # ---- Authoritative difficulty models ------------------------------------
    "opus-4.8": {
        "provider": "anthropic",
        "api_model": "claude-opus-4-8",
        "label": "Opus 4.8",
        "max_tokens": 128_000,
        # Opus 4.8 uses the adaptive thinking API (thinking.type=adaptive +
        # output_config.effort), at effort Max.
        "thinking_type": "adaptive",
        "effort": "max",
    },
    "gpt-5.4": {
        "provider": "openai",
        "api_model": "gpt-5.4",
        "label": "GPT-5.4",
        "max_tokens": 128_000,
        "reasoning_effort": "xhigh",          # reasoning enabled, xhigh
    },
    "gpt-5.5": {
        "provider": "openai",
        "api_model": "gpt-5.5",
        "label": "GPT-5.5",
        "max_tokens": 128_000,
        "reasoning_effort": "xhigh",
    },
}

# Default cascade order: weakest first. Escalation stops as soon as a model
# solves the task above the threshold (i.e. the task is too easy to bother
# running the stronger, more expensive models).
DEFAULT_CASCADE = ["haiku-4.5", "sonnet-4.6", "opus-4.8"]


def build_messages(problem_statement: str, language: str = "python") -> dict:
    """Return the system prompt and user message for a problem."""
    return {
        "system": system_prompt_for(language),
        "user": problem_statement,
    }
