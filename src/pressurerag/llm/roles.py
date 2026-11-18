"""The message structure every chat call must follow, whichever model serves it. Owner: Vishnu.

Gemma-3's chat template is the strictest we serve: after an optional system message, roles must alternate
user, assistant, user, ... starting with the user, or vLLM rejects the request with HTTP 400. Llama and Qwen
accept more, but every model should get the same message structure (prompts are experimental conditions), so
the rule holds for all of them. `FakeLLM` enforces it, which makes the unit tests and `make smoke` fail on
any code path that would break a Gemma run. Every call also ends with a user message: the model replies to
the user, never continues its own turn.
"""

from __future__ import annotations

ROLE_ERROR = "Conversation roles must alternate user/assistant/user/assistant/..."  # Gemma-3's own wording


def check_roles(messages: list[dict[str, str]]) -> None:
    """Raise ValueError unless `messages` is an optional system message, then user, assistant, ..., user."""
    start = 1 if messages and messages[0]["role"] == "system" else 0
    turns = messages[start:]
    if not turns:
        raise ValueError(f"{ROLE_ERROR} (no user message)")
    for i, message in enumerate(turns):
        expected = "assistant" if i % 2 else "user"
        if message["role"] != expected:
            raise ValueError(f"{ROLE_ERROR} (message {start + i} is {message['role']!r}, expected {expected!r})")
    if turns[-1]["role"] != "user":
        raise ValueError(f"{ROLE_ERROR} (the last message must come from the user)")
