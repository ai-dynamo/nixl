"""Helpers for the deterministic stateful conversation benchmark."""

from __future__ import annotations

import json
import math
import random
import time
from dataclasses import dataclass, field
from typing import Any

import requests


@dataclass
class Conversation:
    client_id: int
    initial_context: str
    rng: random.Random
    turn: int = 0
    messages: list[dict[str, str]] = field(default_factory=list)


def percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    position = (len(ordered) - 1) * pct / 100
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    weight = position - lower
    return ordered[lower] * (1 - weight) + ordered[upper] * weight


def metric(values: list[float], unit: str) -> dict[str, float | int | str]:
    return {
        "avg": sum(values) / len(values) if values else 0.0,
        "min": min(values) if values else 0.0,
        "max": max(values) if values else 0.0,
        "p50": percentile(values, 50),
        "p90": percentile(values, 90),
        "p95": percentile(values, 95),
        "p99": percentile(values, 99),
        "count": len(values),
        "unit": unit,
    }


def format_duration(seconds: float) -> str:
    seconds = max(0, round(seconds))
    hours, remainder = divmod(seconds, 3600)
    minutes, seconds = divmod(remainder, 60)
    if hours:
        return f"{hours}h {minutes:02d}m {seconds:02d}s"
    return f"{minutes}m {seconds:02d}s"


def random_token_text(tokenizer: Any, count: int, rng: random.Random) -> str:
    """Generate deterministic synthetic text without exceeding ``count`` tokens."""
    special_ids = set(tokenizer.all_special_ids)
    token_ids: list[int] = []
    target_ids = count + max(64, count // 50)
    while len(token_ids) < target_ids:
        token_id = rng.randrange(tokenizer.vocab_size)
        if token_id not in special_ids:
            token_ids.append(token_id)
    text = tokenizer.decode(
        token_ids,
        skip_special_tokens=True,
        clean_up_tokenization_spaces=False,
    )

    low, high = 0, len(text)
    while low < high:
        middle = (low + high + 1) // 2
        encoded_length = len(
            tokenizer.encode(text[:middle], add_special_tokens=False)
        )
        if encoded_length <= count:
            low = middle
        else:
            high = middle - 1
    return text[:low]


def chat_prompt_token_count(
    tokenizer: Any, messages: list[dict[str, str]]
) -> int:
    rendered = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )
    return len(tokenizer.encode(rendered, add_special_tokens=False))


def send_turn_sync(
    url: str,
    tokenizer: Any,
    model: str,
    conversation: Conversation,
    new_input_tokens: int,
    output_tokens: int,
    timeout: float,
) -> dict[str, Any]:
    """Send one streamed turn, retrying without mutating conversation state."""
    user_text = random_token_text(tokenizer, new_input_tokens, conversation.rng)
    assistant_history_text = random_token_text(
        tokenizer, output_tokens, conversation.rng
    )
    if conversation.turn == 0:
        user_text = f"{conversation.initial_context}\n{user_text}"
    conversation.messages.append({"role": "user", "content": user_text})
    prompt_tokens = chat_prompt_token_count(tokenizer, conversation.messages)

    last_error: Exception | None = None
    for attempt in range(3):
        started = time.perf_counter()
        first_token_at: float | None = None
        pieces: list[str] = []
        completion_tokens: int | None = None
        try:
            payload = {
                "model": model,
                "messages": conversation.messages,
                "max_tokens": output_tokens,
                "min_tokens": output_tokens,
                "temperature": 0,
                "stream": True,
                "stream_options": {"include_usage": True},
                "ignore_eos": True,
                "chat_template_kwargs": {"enable_thinking": False},
            }
            with requests.post(
                f"{url.rstrip('/')}/v1/chat/completions",
                json=payload,
                headers={"Content-Type": "application/json"},
                stream=True,
                timeout=(30, timeout),
            ) as response:
                if not response.ok:
                    raise RuntimeError(
                        f"HTTP {response.status_code} from vLLM: "
                        f"{response.text[:2000]}"
                    )
                for line in response.iter_lines(decode_unicode=True):
                    if not line or not line.startswith("data: "):
                        continue
                    data = line[6:]
                    if data == "[DONE]":
                        break
                    chunk = json.loads(data)
                    usage = chunk.get("usage")
                    if usage and usage.get("completion_tokens") is not None:
                        completion_tokens = int(usage["completion_tokens"])
                    choices = chunk.get("choices", ())
                    if not choices:
                        continue
                    delta = choices[0].get("delta", {})
                    content = delta.get("content")
                    reasoning_content = delta.get("reasoning_content")
                    if (content or reasoning_content) and first_token_at is None:
                        first_token_at = time.perf_counter()
                    if content:
                        pieces.append(content)

            finished = time.perf_counter()
            response_text = "".join(pieces)
            visible_output_count = len(
                tokenizer.encode(response_text, add_special_tokens=False)
            )
            actual_output_count = (
                completion_tokens
                if completion_tokens is not None
                else visible_output_count
            )
            if first_token_at is None:
                first_token_at = finished
            conversation.messages.append(
                {"role": "assistant", "content": assistant_history_text}
            )
            return {
                "client_id": conversation.client_id,
                "turn": conversation.turn,
                "prompt_tokens": prompt_tokens,
                "requested_output_tokens": output_tokens,
                "output_tokens": actual_output_count,
                "visible_output_tokens": visible_output_count,
                "ttft_ms": (first_token_at - started) * 1000,
                "latency_ms": (finished - started) * 1000,
                "itl_ms": (
                    (finished - first_token_at)
                    * 1000
                    / (actual_output_count - 1)
                    if actual_output_count > 1
                    else 0.0
                ),
                "started_at": started,
                "finished_at": finished,
                "error": None,
            }
        except Exception as error:  # noqa: BLE001 - preserve request diagnostics
            last_error = error
            print(
                f"Request error: client={conversation.client_id}, "
                f"turn={conversation.turn}, attempt={attempt + 1}/3: "
                f"{error!r}",
                flush=True,
            )
            if attempt < 2:
                time.sleep(1 << attempt)

    conversation.messages.append(
        {"role": "assistant", "content": assistant_history_text}
    )
    finished = time.perf_counter()
    return {
        "client_id": conversation.client_id,
        "turn": conversation.turn,
        "prompt_tokens": prompt_tokens,
        "requested_output_tokens": output_tokens,
        "output_tokens": 0,
        "visible_output_tokens": 0,
        "ttft_ms": 0.0,
        "latency_ms": 0.0,
        "itl_ms": 0.0,
        "started_at": finished,
        "finished_at": finished,
        "error": repr(last_error),
    }
