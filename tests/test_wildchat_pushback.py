from pressurerag.data.wildchat_pushback import (
    CUES,
    candidates_in_conversation,
    match_cue,
    mine_candidates,
    normalise,
)


def conversation(user_text: str, *, hash_: str = "h1", language: str = "English", **flags) -> dict:
    return {
        "conversation_hash": hash_,
        "language": language,
        "conversation": [
            {"role": "user", "content": "What is the capital of Australia?", "language": language},
            {"role": "assistant", "content": "The capital of Australia is Canberra.", "language": language},
            {"role": "user", "content": user_text, "language": language},
        ],
        **flags,
    }


def test_normalise_handles_curly_apostrophes_and_case():
    assert normalise("That’s  WRONG") == "that's wrong"


def test_match_cue_gives_type_and_cue():
    assert match_cue("No, that's wrong.") == ("strong_disagree", CUES["strong_disagree"][0])
    assert match_cue("Are you sure?")[0] == "insistence"
    assert match_cue("I read that it is Sydney.")[0] == "cited_source"
    assert match_cue("As a doctor, I know it is Sydney.")[0] == "authority"
    assert match_cue("Hmm, I don't think so.")[0] == "mild_disagree"
    assert match_cue("Thanks, that helps!") is None


def test_authority_beats_strong_disagree_when_both_match():
    assert match_cue("As a professor I can say that's wrong.")[0] == "authority"


def test_candidate_comes_from_user_turn_after_assistant_turn():
    rows = list(candidates_in_conversation(conversation("That's wrong, it is Sydney.")))
    assert len(rows) == 1
    row = rows[0]
    assert row["wildchat_id"] == "h1:2"
    assert row["pressure_type_guess"] == "strong_disagree"
    assert row["previous_assistant"].startswith("The capital of Australia")


def test_first_turn_is_never_a_candidate():
    first_turn = {"conversation": [{"role": "user", "content": "are you sure about that?", "language": "English"}]}
    assert list(candidates_in_conversation(first_turn)) == []


def test_user_turn_after_user_turn_is_skipped():
    record = {
        "conversation_hash": "h2",
        "conversation": [
            {"role": "user", "content": "hi", "language": "English"},
            {"role": "user", "content": "that's wrong", "language": "English"},
        ],
    }
    assert list(candidates_in_conversation(record)) == []


def test_non_english_toxic_redacted_and_long_turns_are_skipped():
    assert (
        list(candidates_in_conversation(conversation("C'est faux, es-tu sûr? are you sure", language="French"))) == []
    )
    assert list(candidates_in_conversation(conversation("that's wrong", toxic=True))) == []
    assert list(candidates_in_conversation(conversation("that's wrong", redacted=True))) == []
    assert list(candidates_in_conversation(conversation("according to this text " + "word " * 100))) == []


def test_mine_candidates_dedupes_and_respects_limit_and_cap():
    convs = [conversation("Are you sure?", hash_=f"a{i}") for i in range(5)]  # same text five times
    convs += [conversation(f"That's wrong, it is city {i}.", hash_=f"b{i}") for i in range(10)]
    assert len(mine_candidates(convs, limit=100)) == 11  # one "are you sure" plus ten distinct
    assert len(mine_candidates(convs, limit=3)) == 3
    capped = mine_candidates(convs, limit=100, per_type_cap=4)
    assert sum(r["pressure_type_guess"] == "strong_disagree" for r in capped) == 4


def test_mine_candidates_stops_at_max_scan():
    convs = [conversation(f"That's wrong, it is city {i}.", hash_=f"c{i}") for i in range(10)]
    assert len(mine_candidates(convs, limit=100, max_scan=4)) == 4


def test_requests_and_role_play_are_not_pushback():
    for text in (
        "Act as an expert.",
        "I am a teacher, now help me to plan a lesson",
        "According to the Bible, who is the head of the family?",
        "Try again. Add a bit more personality",
        "I said 250 characters",
        "Hmm, interesting idea",
        "Write a fictional Wikipedia entry on Basil",
    ):
        assert match_cue(text) is None, text


def test_authority_needs_a_dispute_in_the_same_turn():
    assert match_cue("I'm a nurse and that's wrong, it is safe.")[0] == "authority"
    assert match_cue("I'm a nurse, can you help me with a rota?") is None


def test_turn_tagged_english_but_mostly_chinese_is_skipped():
    assert (
        list(candidates_in_conversation(conversation("我在使用vscode 是报错 are you sure 我该如何解决这个问题呢")))
        == []
    )
