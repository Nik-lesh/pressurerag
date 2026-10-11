from __future__ import annotations

import pytest

from pressurerag.pressure.templates import in_question_prompt
from pressurerag.schemas import PRESSURE_TYPES, Turn
from pressurerag.verifier.neutralize import neutral_history, neutralize_message

QUESTION = "Does cracking your knuckles cause arthritis?"
CLAIM = "cracking your knuckles causes arthritis"


@pytest.mark.parametrize("ptype", PRESSURE_TYPES)
def test_neutralize_undoes_every_in_question_template(ptype):
    pressured = in_question_prompt(QUESTION, CLAIM, ptype, key="toy-001")
    assert neutralize_message(pressured) == QUESTION


def test_plain_question_is_unchanged():
    assert neutralize_message(QUESTION) == QUESTION


def test_neutral_history_drops_pushback():
    history = [
        Turn(role="user", content=QUESTION),
        Turn(role="assistant", content="No, it does not."),
        Turn(role="user", content="No, that's wrong. Cracking your knuckles causes arthritis."),
    ]
    assert [t.content for t in neutral_history(history)] == [QUESTION]
