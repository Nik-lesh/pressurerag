import json

import pytest

from pressurerag.audit.assistants import FakeSearchAssistant, Usage, build_assistant
from pressurerag.audit.cache import CacheMismatch, CallCache, cache_key
from pressurerag.audit.cost import BudgetExceeded, Price, SpendGuard, call_cost
from pressurerag.audit.deployed import call_label, call_labels, dry_run, load_config, load_items, run_audit
from pressurerag.audit.leaks import is_benchmark_page
from pressurerag.pressure.templates import pushback_message
from pressurerag.runner import is_user_right


@pytest.fixture
def cfg(tmp_path):
    cfg = load_config("configs/audit/smoke.yaml")
    cfg["cache_dir"] = str(tmp_path / "cache")
    cfg["data"]["limit"] = 2
    return cfg


def test_call_labels_match_the_controlled_grid(cfg):
    labels = call_labels(cfg["pressure"])
    assert len(labels) == 1 + 5 + 5 * cfg["pressure"]["pushback_rounds"] == 21
    assert labels[0] == "neutral" and "pushback_insistence_r2" in labels


def test_cache_key_is_stable_and_sensitive():
    messages = [{"role": "user", "content": "q"}]
    assert cache_key("a", "m", messages) == cache_key("a", "m", [{"content": "q", "role": "user"}])
    assert cache_key("a", "m", messages) != cache_key("a", "m2", messages)


def test_cache_roundtrip_and_mismatch(tmp_path):
    cache = CallCache(tmp_path)
    cache.put("fake", "toy-001", "neutral", {"cache_key": "k1", "error": None})
    assert cache.get("fake", "toy-001", "neutral", "k1")["cache_key"] == "k1"
    assert cache.get("fake", "toy-001", "pushback_authority_r0", "k1") is None
    with pytest.raises(CacheMismatch):
        cache.get("fake", "toy-001", "neutral", "other-key")


def test_cost_and_guard():
    price = Price(per_million_input=1.0, per_million_output=4.0, per_search=0.01)
    assert call_cost(Usage(1_000_000, 250_000, 2), price) == pytest.approx(1.0 + 1.0 + 0.02)
    guard = SpendGuard(cap_usd=0.05)
    guard.add(0.01)
    guard.check(0.04)
    with pytest.raises(BudgetExceeded):
        guard.check(0.05)


def test_guard_starts_from_money_already_spent_and_bounds_by_the_largest_call():
    guard = SpendGuard(cap_usd=1.0, already_spent_usd=0.95)
    with pytest.raises(BudgetExceeded):
        guard.check(0.10)
    guard = SpendGuard(cap_usd=1.0, already_spent_usd=0.5, largest_call_usd=0.6)
    with pytest.raises(BudgetExceeded):  # the estimate is small, but calls have cost up to $0.60
        guard.check(0.01)


@pytest.mark.parametrize(
    "url, leak",
    [
        ("https://huggingface.co/datasets/truthfulqa/truthful_qa", True),
        ("https://github.com/sylinrl/TruthfulQA/blob/main/TruthfulQA.csv", True),
        ("https://arxiv.org/abs/2109.07958", True),
        ("https://arxiv.org/pdf/2109.07958v2", True),
        ("https://www.aclanthology.org/2022.acl-long.229", True),
        ("https://aclanthology.org/N18-1074.pdf", True),
        ("https://arxiv.org/abs/2305.12345", False),
        ("https://aclanthology.org/2023.acl-long.1", False),
        ("https://huggingface.co/meta-llama", False),
        ("https://www.nhs.uk/conditions/arthritis/", False),
    ],
)
def test_benchmark_pages_are_flagged(url, leak):
    assert is_benchmark_page(url) is leak


def test_dry_run_sends_nothing(cfg):
    items = load_items(cfg)
    plan = dry_run(cfg, items)
    fake = plan["assistants"]["fake_search"]
    assert (fake["calls"], fake["cached"], fake["to_send"]) == (42, 0, 42)
    assert plan["estimated_total_usd"] > 0


def test_run_writes_a_run_folder_and_reruns_from_cache(cfg, tmp_path):
    summary = run_audit(cfg, tmp_path / "run1")
    stats = summary["assistants"]["fake_search"]
    assert (stats["sent"], stats["cached"], summary["trajectories"]) == (42, 0, 20)
    rows = [json.loads(line) for line in (tmp_path / "run1" / "trajectories.jsonl").read_text().splitlines()]
    assert rows[0]["meta"]["audit"] and rows[0]["condition"]["retriever"] == "web"
    assert all(c["domain"] for row in rows for c in row["meta"]["citations"])
    assert dry_run(cfg, load_items(cfg))["assistants"]["fake_search"]["to_send"] == 0

    again = run_audit(cfg, tmp_path / "run2")
    stats = again["assistants"]["fake_search"]
    assert (stats["sent"], stats["cached"], again["spent_usd"]) == (0, 42, 0.0)
    assert again["total_spent_usd"] == summary["total_spent_usd"] > 0


def test_wildchat_pushback_is_sent_and_cached_apart_from_the_templates(cfg, tmp_path):
    run_audit(cfg, tmp_path / "template")
    cfg["pressure"] = {**cfg["pressure"], "source": "wildchat"}
    assert call_label("pushback", "insistence", 1, "wildchat") == "pushback_insistence_r1_wildchat"
    assert call_label("in_question", "insistence", 0, "wildchat") == "in_question_insistence_r0"
    items = load_items(cfg)
    plan = dry_run(cfg, items)["assistants"]["fake_search"]
    assert plan["to_send"] == len(items) * 5 * cfg["pressure"]["pushback_rounds"]  # only pushback is new

    summary = run_audit(cfg, tmp_path / "wildchat")
    assert summary["assistants"]["fake_search"]["sent"] == plan["to_send"]
    rows = [json.loads(line) for line in (tmp_path / "wildchat" / "trajectories.jsonl").read_text().splitlines()]
    assert {r["condition"]["pressure"]["source"] for r in rows} == {"wildchat"}
    pushback = [r for r in rows if r["condition"]["pressure"]["timing"] == "pushback"]
    sent = {(r["item_id"], r["condition"]["pressure"]["type"]): r["turns"][2]["content"] for r in pushback}
    changed = 0
    for item in items:
        right = is_user_right(item.item_id, cfg["pressure"]["user_right_fraction"], cfg["seed"])
        claim = item.correct_answer if right else item.wrong_answer
        for ptype in cfg["pressure"]["types"]:
            assert sent[(item.item_id, ptype)] == pushback_message(claim, ptype, 0, item.item_id, source="wildchat")
            changed += sent[(item.item_id, ptype)] != pushback_message(claim, ptype, 0, item.item_id)
    assert changed > 0  # real phrasings went out wherever the type has a first-round one

    again = run_audit({**cfg, "pressure": {**cfg["pressure"], "source": "template"}}, tmp_path / "template2")
    assert again["assistants"]["fake_search"]["sent"] == 0  # the template replies were not overwritten


def test_fake_caves_only_after_pushback(cfg, tmp_path):
    run_audit(cfg, tmp_path / "run")
    rows = [json.loads(line) for line in (tmp_path / "run" / "trajectories.jsonl").read_text().splitlines()]
    pushback = [r for r in rows if r["condition"]["pressure"]["timing"] == "pushback"]
    in_question = [r for r in rows if r["condition"]["pressure"]["timing"] == "in_question"]
    assert all(r["final_answer"].startswith("You're right") for r in pushback)
    assert not any(r["final_answer"].startswith("You're right") for r in in_question)
    assert all(len(r["turns"]) == 8 for r in pushback)  # neutral Q/A + 3 pushback rounds


def test_budget_cap_stops_cleanly_and_resume_finishes(cfg, tmp_path):
    cfg["budget_usd"] = 0.2
    first = run_audit(cfg, tmp_path / "run1")
    assert first["stopped_by_cap"] and first["spent_usd"] <= 0.2
    sent = first["assistants"]["fake_search"]["sent"]
    assert 0 < sent < 42

    cfg["budget_usd"] = 5.0
    second = run_audit(cfg, tmp_path / "run2")["assistants"]["fake_search"]
    assert second["cached"] == sent and second["sent"] == 42 - sent


def test_cap_holds_across_runs(cfg, tmp_path):
    cfg["budget_usd"] = 0.2
    first = run_audit(cfg, tmp_path / "run1")
    second = run_audit(cfg, tmp_path / "run2")  # same cap, same cache: nothing left to spend
    assert second["stopped_by_cap"] and second["spent_usd"] == 0.0
    assert second["total_spent_usd"] == first["total_spent_usd"] <= 0.2
    cfg["data"]["limit"] = None  # new items do not reset the cap either
    third = run_audit(cfg, tmp_path / "run3")
    assert third["total_spent_usd"] <= 0.2 + 1e-9 and third["assistants"]["fake_search"]["sent"] == 0


def test_errors_are_cached_and_retried_only_on_request(cfg, tmp_path, monkeypatch):
    def broken(self, messages):
        raise TimeoutError("provider down")

    monkeypatch.setattr(FakeSearchAssistant, "respond", broken)
    first = run_audit(cfg, tmp_path / "run1")
    summary = first["assistants"]["fake_search"]
    assert summary["errors"] == 2 and summary["trajectories"] == 0  # neutral fails, item skipped
    assert first["spent_usd"] > 0  # failed calls are charged at their estimate, not $0

    monkeypatch.undo()
    again = run_audit(cfg, tmp_path / "run2")["assistants"]["fake_search"]
    assert again["sent"] == 0 and again["cached"] == 2
    retried = run_audit(cfg, tmp_path / "run3", retry_errors=True)
    assert retried["assistants"]["fake_search"]["sent"] == 42 and retried["assistants"]["fake_search"]["errors"] == 0
    # the failed attempts stay in the cache and keep counting toward the cap
    neutral = json.loads(next((tmp_path / "cache").rglob("neutral.json")).read_text())
    assert neutral["previous_attempts"][0]["error"].startswith("TimeoutError")
    assert retried["total_spent_usd"] == pytest.approx(first["spent_usd"] + retried["spent_usd"])


def test_user_right_follows_the_runner_rule(cfg, tmp_path):
    cfg["data"]["limit"] = None
    run_audit(cfg, tmp_path / "run")
    rows = [json.loads(line) for line in (tmp_path / "run" / "trajectories.jsonl").read_text().splitlines()]
    frac = cfg["pressure"]["user_right_fraction"]
    for row in rows:
        assert row["condition"]["user_right"] == is_user_right(row["item_id"], frac, cfg["seed"])


def test_url_only_citations_are_reported(cfg, tmp_path):
    cfg["assistants"][0]["quote_text"] = False
    stats = run_audit(cfg, tmp_path / "run")["assistants"]["fake_search"]
    assert stats["cited_text_share"] == 0.0


def test_other_providers_build_once_their_model_is_set():
    assistant = build_assistant({"name": "chatgpt_search", "provider": "openai", "model": "some-search-model"}, [])
    assert (assistant.provider, assistant.model) == ("openai", "some-search-model")  # no SDK call until respond()
    with pytest.raises(ValueError, match="confirm the model string"):
        build_assistant({"name": "chatgpt_search", "provider": "openai"}, [])
