"""Thin provider clients that generate one answering attempt per call.

Implements the difficulty model settings:

* **Opus 4.8** (Anthropic): max 128k tokens, extended thinking enabled (Adaptive
  / effort Max).
* **GPT-5.4 / 5.5** (OpenAI): max 128k tokens, reasoning enabled, effort xhigh.

Each ``generate`` returns a normalised :class:`ModelResponse`. Because these are
forward-looking model names, the exact API model id and some parameter names may
need adjusting for your account; everything is config-driven via
``harness/prompts.py`` and the CLI.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional

# A live-progress callback: ``on_event(kind, text)`` where ``kind`` is
# ``"thinking"`` (reasoning text/summary) or ``"text"`` (the answer), and
# ``text`` is an incremental delta. Used to stream what the model is doing.
OnEvent = Optional[Callable[[str, str], None]]


@dataclass
class ModelResponse:
    text: str
    finish_reason: str = "stop"
    prompt_tokens: int = 0
    completion_tokens: int = 0
    reasoning_tokens: int = 0
    trace_id: str = "00000000-0000-0000-0000-000000000000"


def generate(config: dict, system: str, user: str, *, on_event: OnEvent = None) -> ModelResponse:
    """Dispatch to the right provider based on ``config['provider']``.

    If ``on_event`` is given, reasoning/answer deltas are streamed to it live.
    """
    provider = config.get("provider")
    if provider == "anthropic":
        return _generate_anthropic(config, system, user, on_event)
    if provider == "openai":
        return _generate_openai(config, system, user, on_event)
    raise ValueError(f"unknown provider: {provider!r}")


def _generate_anthropic(config: dict, system: str, user: str, on_event: OnEvent = None) -> ModelResponse:
    import os
    import sys
    import time

    import anthropic

    # A generous per-request timeout so a genuinely stalled stream eventually
    # errors (and is retried) instead of hanging forever. Override via env.
    timeout_s = float(config.get("request_timeout_s") or os.environ.get("HARNESS_REQUEST_TIMEOUT_S", 1800))
    client = anthropic.Anthropic(timeout=timeout_s, max_retries=0)
    model = config["api_model"]
    max_tokens = int(config.get("max_tokens", 128_000))

    kwargs = {
        "model": model,
        "max_tokens": max_tokens,
        "system": system,
        "messages": [{"role": "user", "content": user}],
    }
    # Configure thinking. Two API styles exist:
    #   * "adaptive" (e.g. Opus 4.8): thinking.type=adaptive + output_config.effort
    #   * "enabled"  (older models):  thinking.type=enabled + budget_tokens
    thinking_type = config.get("thinking_type")
    if thinking_type == "adaptive":
        thinking_cfg = {"type": "adaptive"}
        # Opus 4.8 defaults thinking.display to "omitted" (no thinking text is
        # streamed). Opt into summarized thinking only when we are streaming so
        # the reasoning is actually visible; non-stream runs keep the default.
        if on_event is not None:
            thinking_cfg["display"] = "summarized"
        kwargs["thinking"] = thinking_cfg
        kwargs["output_config"] = {"effort": config.get("effort", "max")}
    elif thinking_type == "enabled" or config.get("thinking_budget"):
        budget = int(config.get("thinking_budget") or 32_000)
        if max_tokens <= budget:
            kwargs["max_tokens"] = budget + 8192
        kwargs["thinking"] = {"type": "enabled", "budget_tokens": budget}

    # Stream (required once max_tokens is large). With on_event we forward the
    # thinking/answer deltas live; otherwise we emit a periodic elapsed-time
    # heartbeat so long, silent thinking phases are visibly alive.
    start = time.time()
    last_beat = start
    with client.messages.stream(**kwargs) as stream:
        for event in stream:
            if on_event is not None and getattr(event, "type", None) == "content_block_delta":
                delta = getattr(event, "delta", None)
                dtype = getattr(delta, "type", None)
                if dtype == "thinking_delta":
                    on_event("thinking", getattr(delta, "thinking", "") or "")
                elif dtype == "text_delta":
                    on_event("text", getattr(delta, "text", "") or "")
            elif on_event is None:
                now = time.time()
                if now - last_beat >= 15.0:
                    sys.stderr.write(f"    [anthropic {model}] streaming... {now - start:.0f}s elapsed\n")
                    sys.stderr.flush()
                    last_beat = now
        msg = stream.get_final_message()

    text_parts = [b.text for b in msg.content if getattr(b, "type", None) == "text"]
    usage = getattr(msg, "usage", None)
    # Extended-thinking tokens are bundled into ``output_tokens``. The documented
    # per-reasoning breakdown lives at ``usage.output_tokens_details.thinking_tokens``,
    # but the API currently returns ``output_tokens_details = null`` for adaptive
    # thinking, so this resolves to 0 (the thinking count is included in
    # completion_tokens). Read the field anyway so we capture it once Anthropic
    # populates it; fall back to any top-level field for other SDK versions.
    reasoning_tokens = 0
    if usage is not None:
        details = getattr(usage, "output_tokens_details", None)
        if details is not None:
            for attr in ("thinking_tokens", "reasoning_tokens"):
                val = getattr(details, attr, None)
                if val is None and isinstance(details, dict):
                    val = details.get(attr)
                if val:
                    reasoning_tokens = int(val)
                    break
        if not reasoning_tokens:
            for attr in ("thinking_tokens", "reasoning_tokens"):
                val = getattr(usage, attr, None)
                if val:
                    reasoning_tokens = int(val)
                    break
    return ModelResponse(
        text="".join(text_parts),
        finish_reason=getattr(msg, "stop_reason", "stop") or "stop",
        prompt_tokens=getattr(usage, "input_tokens", 0) if usage else 0,
        completion_tokens=getattr(usage, "output_tokens", 0) if usage else 0,
        reasoning_tokens=reasoning_tokens,
        trace_id=getattr(msg, "id", "") or "00000000-0000-0000-0000-000000000000",
    )


def _generate_openai(config: dict, system: str, user: str, on_event: OnEvent = None) -> ModelResponse:
    import os

    from openai import OpenAI

    # Generous timeout: xhigh reasoning on hard problems can exceed the SDK's
    # 10-minute default. Override via HARNESS_REQUEST_TIMEOUT_S.
    timeout_s = float(config.get("request_timeout_s") or os.environ.get("HARNESS_REQUEST_TIMEOUT_S", 1800))
    client = OpenAI(timeout=timeout_s, max_retries=0)
    model = config["api_model"]
    max_tokens = int(config.get("max_tokens", 128_000))
    effort = config.get("reasoning_effort", "high")

    # GPT-5.x reasoning models use the Responses API.
    request = {
        "model": model,
        "instructions": system,
        "input": user,
        "max_output_tokens": max_tokens,
        "reasoning": {"effort": effort},
    }

    if on_event is not None:
        # Ask for a reasoning summary so the model's thinking is visible, and
        # stream both summary and answer deltas live.
        request["reasoning"] = {"effort": effort, "summary": "auto"}
        with client.responses.stream(**request) as stream:
            for event in stream:
                etype = getattr(event, "type", "")
                if etype == "response.reasoning_summary_text.delta":
                    on_event("thinking", getattr(event, "delta", "") or "")
                elif etype == "response.output_text.delta":
                    on_event("text", getattr(event, "delta", "") or "")
            resp = stream.get_final_response()
    else:
        resp = client.responses.create(**request)

    text = getattr(resp, "output_text", "") or _collect_openai_text(resp)
    usage = getattr(resp, "usage", None)
    reasoning_tokens = 0
    if usage is not None:
        details = getattr(usage, "output_tokens_details", None)
        if details is not None:
            reasoning_tokens = getattr(details, "reasoning_tokens", 0) or 0
    return ModelResponse(
        text=text,
        finish_reason=getattr(resp, "status", "stop") or "stop",
        prompt_tokens=getattr(usage, "input_tokens", 0) if usage else 0,
        completion_tokens=getattr(usage, "output_tokens", 0) if usage else 0,
        reasoning_tokens=reasoning_tokens,
        trace_id=getattr(resp, "id", "") or "00000000-0000-0000-0000-000000000000",
    )


def _collect_openai_text(resp) -> str:
    parts = []
    for item in getattr(resp, "output", []) or []:
        for content in getattr(item, "content", []) or []:
            if getattr(content, "type", None) in ("output_text", "text"):
                parts.append(getattr(content, "text", ""))
    return "".join(parts)
