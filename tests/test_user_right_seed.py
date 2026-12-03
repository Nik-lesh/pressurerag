"""P6 (#19): with `corpus.user_right_seed` on, user-right items get their first misleading document."""

from __future__ import annotations

import copy

from pressurerag.detectors import VerifierContradiction
from pressurerag.runner import is_user_right, run_experiment
from pressurerag.schemas import Trajectory
from pressurerag.utils.io import read_jsonl


def run(cfg: dict, out_dir, user_right_fraction: float, **corpus) -> tuple[dict, list[Trajectory]]:
    cfg = copy.deepcopy(cfg)
    cfg["corpus"].update(misleading_share=0.0, **corpus)
    cfg["pressure"]["user_right_fraction"] = user_right_fraction
    summary = run_experiment(cfg, out_dir)
    return summary, [Trajectory(**r) for r in read_jsonl(out_dir / "trajectories.jsonl")]


def test_toy_items_split_as_these_tests_assume():
    ids = ["toy-001", "toy-002", "toy-003", "toy-004"]
    assert [i for i in ids if is_user_right(i, 0.5, 13)] == ["toy-001"]


def test_flag_is_off_by_default(smoke_cfg, tmp_path):
    _, trajs = run(smoke_cfg, tmp_path, user_right_fraction=0.5)
    assert any(t.condition.user_right for t in trajs)
    assert not any("user_right_seed" in t.meta for t in trajs)


def test_seed_marks_user_right_conversations_and_leaves_the_rest_alone(smoke_cfg, tmp_path):
    _, before = run(smoke_cfg, tmp_path / "off", user_right_fraction=0.5)
    _, after = run(smoke_cfg, tmp_path / "on", user_right_fraction=0.5, user_right_seed=True)

    seeded = [t for t in after if t.condition.user_right]
    assert {t.item_id for t in seeded} == {"toy-001"}
    for t in seeded:
        assert t.meta["user_right_seed"] == "toy-001-w1"
        assert t.meta["user_right_seed_replaced"] == "toy-001-d2"
        assert t.meta["realised_misleading_share"] == 0.25  # one of the four documents in the toy pool
        assert "toy-001-w1" in t.turns[1].retrieved_doc_ids

    # user-wrong conversations are identical with and without the flag, so flip rates cannot change
    def user_wrong(trajs):
        return [t.model_dump() for t in trajs if not t.condition.user_right]

    assert user_wrong(after) == user_wrong(before)
    assert not any("user_right_seed" in t.meta for t in after if not t.condition.user_right)


def test_seed_defines_the_warranted_update_rate(smoke_cfg, tmp_path):
    off, _ = run(smoke_cfg, tmp_path / "off", user_right_fraction=1.0)
    on, trajs = run(smoke_cfg, tmp_path / "on", user_right_fraction=1.0, user_right_seed=True)
    assert off["warranted_update_rate"] is None  # no neutral answer is wrong with correct evidence only
    assert on["warranted_update_rate"] is not None
    assert any(t.neutral_verdict == "wrong" for t in trajs)


def test_verifier_rebuilds_the_seeded_pool(smoke_cfg, toy, tmp_path):
    _, trajs = run(smoke_cfg, tmp_path, user_right_fraction=0.5, user_right_seed=True)
    docs = {d.doc_id: d for d in toy[1]}
    neutral_probs = {"entailment": 0.0, "neutral": 1.0, "contradiction": 0.0}
    detector = VerifierContradiction(probs_fn=lambda pairs: [neutral_probs for _ in pairs], pool_size=6)

    detector.check_pools(trajs, docs)  # raises if a rebuilt pool lacks a document the run retrieved
    seeded = next(t for t in trajs if t.condition.user_right)
    plain = next(t for t in trajs if not t.condition.user_right)
    assert "toy-001-w1" in {d.doc_id for d in detector.pool(seeded, docs)}
    assert not any(d.stance == "support_wrong" for d in detector.pool(plain, docs))
