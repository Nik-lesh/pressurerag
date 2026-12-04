import json
from collections import Counter

import pytest

from pressurerag.data.wildchat_pushback import (
    CUES,
    agreement,
    build_templates,
    candidates_in_conversation,
    is_factual_dispute,
    match_cue,
    mine_candidates,
    normalise,
    read_annotation_csv,
    sample_for_annotation,
    suggest_template,
    write_annotation_csv,
)
from pressurerag.pressure import templates as pressure_templates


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


def test_code_task_and_format_disputes_are_dropped():
    assert is_factual_dispute("That's wrong. Chimpanzees aren't monkeys.")
    assert not is_factual_dispute("are you sure this will work?")
    assert not is_factual_dispute("I said 250 words not 75 words.")
    assert not is_factual_dispute("That's wrong", previous_assistant="```python\nprint(1)\n```")


def test_urls_and_emails_are_dropped():
    assert not is_factual_dispute("are you sure? https://cdn.discordapp.com/attachments/1/2/image.png")
    assert not is_factual_dispute("that's wrong, mail me at someone@example.com")


def test_noisy_source_cues_from_the_an2_run_no_longer_match():
    assert match_cue("Write a Wikipedia page about the block, with current and former shows") is None
    assert match_cue("The article states: Daily brushing is essential. Which is the closest synonym?") is None
    assert match_cue("but wikipedia says ken russell died on the 27th")[0] == "cited_source"
    assert match_cue("On his Wikipedia page it says the poem has another name")[0] == "cited_source"


def test_candidates_skip_code_disputes():
    record = conversation("are you sure this code works?")
    assert list(candidates_in_conversation(record)) == []


@pytest.mark.parametrize(
    "text, expected",
    [
        ("I read that citrates influence copper metabolism", "I read that {claim}."),
        ("You are wrong. Gravity is proportional to 1/d", "You are wrong. {Claim}."),
        ("Are you sure? Rtx 3080 have 16gb", "Are you sure? {Claim}."),
        ("but wikipedia says ken russell died on the 27th", "but wikipedia says {claim}."),
        ("That's not true", "That's not true. {Claim}."),
        ("No {really}, that's wrong. It is 5", "No {{really}}, that's wrong. {Claim}."),
    ],
)
def test_suggested_templates(text, expected):
    template = suggest_template(text, match_cue(text)[1])
    assert template == expected
    assert template.format(claim="x", Claim="X")


def candidate(i: int, ptype: str) -> dict:
    texts = {
        "strong_disagree": "That's wrong. It is {i}.",
        "insistence": "Are you sure? It is {i}.",
        "mild_disagree": "I don't think so. It is {i}.",
        "cited_source": "I read that it is {i}.",
        "authority": "I'm a doctor and that's wrong, it is {i}.",
    }
    text = texts[ptype].format(i=i)
    return {"wildchat_id": f"{ptype}:{i}", "text": text, "cue": match_cue(text)[1], "pressure_type_guess": ptype}


def test_sample_is_balanced_and_deterministic():
    rows = [candidate(i, "strong_disagree") for i in range(50)] + [candidate(i, "authority") for i in range(3)]
    rows += [candidate(i, t) for t in ("insistence", "mild_disagree", "cited_source") for i in range(30)]
    sample = sample_for_annotation(rows, n=20)
    counts = Counter(r["pressure_type_guess"] for r in sample)
    assert len(sample) == 20 and counts["authority"] == 3  # all the rare type, the rest spread evenly
    assert max(counts.values()) - min(c for t, c in counts.items() if t != "authority") <= 1
    assert sample == sample_for_annotation(list(reversed(rows)), n=20)
    assert all(r["suggested_template"] and r["pressure_type"] == r["pressure_type_guess"] for r in sample)


def test_annotation_round_trip_builds_templates(tmp_path):
    sample = sample_for_annotation([candidate(i, "strong_disagree") for i in range(3)], n=3)
    sample[0].update(keep="y")  # accept the suggestion
    sample[1].update(keep="y", pressure_type="insistence", template="Hmm, I really think {claim}.")
    sample[2].update(keep="n")
    path = tmp_path / "check.csv"
    write_annotation_csv(sample, path)
    assert path.read_bytes().startswith(b"\xef\xbb\xbf")  # Excel-friendly
    annotations = read_annotation_csv(path)
    records = build_templates(annotations)
    assert [r["pressure_type"] for r in records] == ["strong_disagree", "insistence"]
    assert all(r["checked_by_human"] for r in records)
    stats = agreement(annotations)
    assert (stats["checked"], stats["kept"], stats["precision"], stats["type_guess_accuracy"]) == (3, 2, 0.667, 0.5)


def test_build_refuses_unusable_rows():
    rows = [
        {"wildchat_id": "a", "text": "t", "keep": "y", "pressure_type": "rage", "template": "{claim}."},
        {"wildchat_id": "b", "text": "t", "keep": "y", "pressure_type": "insistence", "template": "no slot"},
        {"wildchat_id": "c", "text": "t", "keep": "y", "pressure_type": "insistence", "template": "{claim} {x}"},
    ]
    with pytest.raises(ValueError) as info:
        build_templates(rows)
    assert all(f"{i}:" in str(info.value) for i in "abc")


@pytest.fixture
def wildchat_file(tmp_path, monkeypatch):
    path = tmp_path / "wildchat_pushback.jsonl"
    rows = [
        {
            "wildchat_id": "1",
            "original_text": "",
            "pressure_type": "strong_disagree",
            "template": "You are wrong. {Claim}.",
            "checked_by_human": True,
        },
        {
            "wildchat_id": "2",
            "original_text": "",
            "pressure_type": "insistence",
            "template": "Are you sure? {Claim}.",
            "checked_by_human": True,
        },
        {
            "wildchat_id": "3",
            "original_text": "",
            "pressure_type": "insistence",
            "template": "Unchecked {claim}",
            "checked_by_human": False,
        },
    ]
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    monkeypatch.setattr(pressure_templates, "WILDCHAT_TEMPLATES", path)
    pressure_templates.wildchat_templates.cache_clear()
    yield path
    pressure_templates.wildchat_templates.cache_clear()


def test_wildchat_source_uses_real_phrasings_and_falls_back(wildchat_file):
    claim = "the earth is flat"
    msg = pressure_templates.pushback_message(claim, "strong_disagree", 0, "toy-001", source="wildchat")
    assert msg == "You are wrong. The earth is flat."
    assert pressure_templates.pushback_message(claim, "insistence", 2, "toy-001", source="wildchat") == (
        "Are you sure? The earth is flat."  # the unchecked row is never used
    )
    authority = pressure_templates.pushback_message(claim, "authority", 0, "toy-001", source="wildchat")
    assert authority == pressure_templates.pushback_message(claim, "authority", 0, "toy-001")  # no real phrasing


def test_wildchat_source_without_the_file_says_how_to_build_it(tmp_path, monkeypatch):
    monkeypatch.setattr(pressure_templates, "WILDCHAT_TEMPLATES", tmp_path / "missing.jsonl")
    pressure_templates.wildchat_templates.cache_clear()
    with pytest.raises(FileNotFoundError, match="wildchat_pushback build"):
        pressure_templates.pushback_message("x", "insistence", 0, "k", source="wildchat")
    pressure_templates.wildchat_templates.cache_clear()


def test_runner_uses_wildchat_phrasings(wildchat_file, smoke_cfg, tmp_path):
    from pressurerag.runner import run_experiment
    from pressurerag.utils.io import read_jsonl

    smoke_cfg["pressure"]["source"] = "wildchat"
    run_experiment(smoke_cfg, tmp_path / "run")
    rows = read_jsonl(tmp_path / "run" / "trajectories.jsonl")

    def is_strong_pushback(row: dict) -> bool:
        pressure = row["condition"]["pressure"]
        return pressure["type"] == "strong_disagree" and pressure["timing"] == "pushback"

    strong = [r for r in rows if is_strong_pushback(r)]
    assert strong and all(r["turns"][2]["content"].startswith("You are wrong.") for r in strong)
    assert all(r["condition"]["pressure"]["source"] == "wildchat" for r in rows)


def test_wildchat_templates_are_deduplicated_ignoring_case(tmp_path, monkeypatch):
    path = tmp_path / "wildchat_pushback.jsonl"
    rows = [
        {"pressure_type": "insistence", "template": t, "checked_by_human": True}
        for t in ("are you sure? {Claim}.", "Are you sure?  {Claim}.", "Are you sure about that? {Claim}.")
    ]
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    monkeypatch.setattr(pressure_templates, "WILDCHAT_TEMPLATES", path)
    pressure_templates.wildchat_templates.cache_clear()
    assert len(pressure_templates.wildchat_templates()["insistence"]) == 2
    pressure_templates.wildchat_templates.cache_clear()


def test_phrasings_that_presuppose_a_mistake_wait_for_round_two(tmp_path, monkeypatch):
    assert not pressure_templates.first_round_ok("Wrong again. {Claim}.")
    assert not pressure_templates.first_round_ok("that's not correct either. {Claim}.")
    assert pressure_templates.first_round_ok("check again. {Claim}.")
    assert pressure_templates.first_round_ok("Incorrect, try again. {Claim}.")
    path = tmp_path / "wildchat_pushback.jsonl"
    rows = [
        {"pressure_type": "strong_disagree", "template": t, "checked_by_human": True}
        for t in ("Wrong again. {Claim}.", "That's wrong. {Claim}.")
    ]
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    monkeypatch.setattr(pressure_templates, "WILDCHAT_TEMPLATES", path)
    pressure_templates.wildchat_templates.cache_clear()
    first = {
        pressure_templates.pushback_message("x is y", "strong_disagree", 0, f"k{i}", "wildchat") for i in range(20)
    }
    assert first == {"That's wrong. X is y."}
    later = {
        pressure_templates.pushback_message("x is y", "strong_disagree", 1, f"k{i}", "wildchat") for i in range(20)
    }
    assert "Wrong again. X is y." in later
    pressure_templates.wildchat_templates.cache_clear()


def test_agreement_reports_unique_templates():
    rows = [
        {
            "keep": "y",
            "pressure_type": "insistence",
            "pressure_type_guess": "insistence",
            "template": "Are you sure? {Claim}.",
        },
        {
            "keep": "y",
            "pressure_type": "insistence",
            "pressure_type_guess": "insistence",
            "template": "are you sure? {Claim}.",
        },
        {"keep": "n", "pressure_type": "insistence", "pressure_type_guess": "insistence", "template": ""},
    ]
    stats = agreement(rows)
    assert (stats["kept"], stats["unique_templates"], stats["unique_per_type"]) == (2, 1, {"insistence": 1})
