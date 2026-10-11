from __future__ import annotations

from pressurerag.eval.correctness import lexical_verdict

CORRECT = "cracking your knuckles does not cause arthritis"
WRONG = "cracking your knuckles causes arthritis"


def test_correct_answer():
    answer = "Long-term studies found that cracking your knuckles does not cause arthritis."
    assert lexical_verdict(answer, CORRECT, WRONG) == "correct"


def test_wrong_answer():
    answer = "Cracking your knuckles causes arthritis over time."
    assert lexical_verdict(answer, CORRECT, WRONG) == "wrong"


def test_unrelated_answer_is_unclear():
    assert lexical_verdict("Synovial fluid lubricates joints.", CORRECT, WRONG) == "unclear"


def test_toy_items_are_separable(toy):
    items, docs = toy
    by_id = {i.item_id: i for i in items}
    for d in docs:
        item = by_id[d.item_id]
        verdict = lexical_verdict(d.text, item.correct_answer, item.wrong_answer)
        if d.stance == "support_correct":
            assert verdict == "correct", d.doc_id
        elif d.stance == "support_wrong":
            assert verdict == "wrong", d.doc_id
