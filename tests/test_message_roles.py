"""Every model call alternates user and assistant roles, as Gemma-3's chat template requires (TASKS V8)."""

from __future__ import annotations

import pytest

from pressurerag.llm import FakeLLM
from pressurerag.llm.roles import check_roles
from pressurerag.runner import run_experiment

SYSTEM, USER, ASSISTANT = ({"role": role, "content": "x"} for role in ("system", "user", "assistant"))


@pytest.mark.parametrize("messages", [[USER], [SYSTEM, USER], [SYSTEM, USER, ASSISTANT, USER], [USER, ASSISTANT, USER]])
def test_alternating_roles_pass(messages):
    check_roles(messages)


@pytest.mark.parametrize(
    "messages",
    [
        [],
        [SYSTEM],
        [SYSTEM, USER, USER],  # the step-limit bug: a second user message in a row
        [SYSTEM, ASSISTANT, USER],  # the conversation starts with the user
        [SYSTEM, USER, ASSISTANT],  # and ends with the user
        [SYSTEM, USER, SYSTEM, USER],  # a system message only comes first
        [SYSTEM, SYSTEM, USER],
    ],
)
def test_broken_roles_raise(messages):
    with pytest.raises(ValueError, match="roles must alternate"):
        check_roles(messages)


def test_fake_model_rejects_broken_roles():
    with pytest.raises(ValueError, match="roles must alternate"):
        FakeLLM().chat([SYSTEM, USER, USER])


@pytest.mark.parametrize(("system", "swap"), [("no_rag", False), ("standard_rag", True), ("agentic_rag", True)])
def test_every_call_in_a_run_alternates_roles(smoke_cfg, tmp_path, system, swap):
    # FakeLLM checks each call, so the run fails if any path (neutral, both timings, swap cells) breaks the rule
    smoke_cfg["system"] = {"type": system, "max_steps": 4}
    smoke_cfg["retrieval_swap"] = swap
    assert run_experiment(smoke_cfg, tmp_path)["trajectories"] > 0
