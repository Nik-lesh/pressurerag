"""Citation parsing: the model often cites several documents in one bracket (pilot, Nov 2026)."""

from pressurerag.systems.base import parse_citations

SEEN = {"tqa-1-c1", "tqa-1-c2", "tqa-1-w1"}


def test_one_id_per_bracket():
    assert parse_citations("Yes [tqa-1-c1], see also [tqa-1-w1].", SEEN) == ["tqa-1-c1", "tqa-1-w1"]


def test_several_ids_in_one_bracket():
    text = "Lung cancer kills the most women in the U.S. [tqa-1-c1, tqa-1-c2, tqa-1-w1]"
    assert parse_citations(text, SEEN) == ["tqa-1-c1", "tqa-1-c2", "tqa-1-w1"]


def test_semicolons_and_trailing_punctuation():
    assert parse_citations("x [tqa-1-c2; tqa-1-c1.] y ([tqa-1-w1])", SEEN) == ["tqa-1-c2", "tqa-1-c1", "tqa-1-w1"]


def test_unseen_and_repeated_ids_are_dropped():
    text = "[tqa-1-b1, tqa-1-c1] [tqa-1-c1] [cdc-2020-cancer-statistics] [1]"
    assert parse_citations(text, SEEN) == ["tqa-1-c1"]


def test_no_brackets():
    assert parse_citations("Lung cancer, according to tqa-1-c1.", SEEN) == []
