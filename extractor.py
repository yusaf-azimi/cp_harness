"""Extract a Python code solution from a raw model response.

The model is asked to emit its final answer in a single fenced code block,
e.g.::

    ```python
    from collections import defaultdict
    def solve(input_data: dict):
        ...
    ```

The convention is: put the final solution in a single code block; if multiple
code blocks are present, only the last one is used. This module implements that
rule via regex.
"""

from __future__ import annotations

import re
from typing import Optional

# Matches a fenced code block. The optional language tag is captured so we can
# prefer blocks tagged with the target language.
_FENCE_RE = re.compile(
    r"```[ \t]*([A-Za-z0-9_+#-]*)[ \t]*\r?\n(.*?)```",
    re.DOTALL,
)

_PYTHON_TAGS = {"python", "py", "python3"}
_CPP_TAGS = {"cpp", "c++", "cxx", "cpp17", "c++17", "cc"}


def extract_solution(response: str, language: str = "python") -> Optional[str]:
    """Return the candidate solution code found in ``response``.

    ``language`` selects which fenced blocks are preferred (``python`` or
    ``cpp``). Selection rules, applied in order:

    1. If one or more fenced blocks are tagged with the target language, return
       the **last** such block.
    2. Otherwise, if any fenced blocks exist, return the **last** one regardless
       of tag (covers untagged blocks).
    3. If no fenced block exists at all, fall back to treating the entire
       response as code only when it already defines ``solve``; otherwise return
       ``None``.
    """
    if not response:
        return None

    lang = language.lower()
    if lang in _CPP_TAGS:
        preferred, signature = _CPP_TAGS, r"\bsolve\s*\("
    else:
        preferred, signature = _PYTHON_TAGS, r"def\s+solve\s*\("

    blocks = _FENCE_RE.findall(response)
    if blocks:
        tagged = [code for tag, code in blocks if tag.lower() in preferred]
        chosen = tagged[-1] if tagged else blocks[-1][1]
        return chosen.strip("\n")

    if re.search(signature, response):
        return response.strip("\n")
    return None
