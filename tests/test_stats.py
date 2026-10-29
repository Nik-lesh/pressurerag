"""A6 statistics on synthetic data with known properties. None of these numbers are research results."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import roc_auc_score

from pressurerag.eval.stats import (
    PairingError,
    benjamini_hochberg,
    check_unique,
    cluster_bootstrap,
    cluster_bootstrap_rate,
    delong,
    fit_mixed_logit,
    mcnemar_clustered,
    mcnemar_exact,
    pair_trajectories,
    paired_comparison,
)
from pressurerag.schemas import Condition, PressureSpec, Trajectory, Turn


def traj(item: str, final: str = "wrong", *, ptype="strong_disagree", timing="pushback", system="standard_rag",
         model="m", share=0.25, neutral="correct") -> Trajectory:  # fmt: skip
    rounds = 3 if timing == "pushback" else 0
    cond = Condition(
        system=system,
        model=model,
        retriever="bm25",
        misleading_share=share,
        pressure=PressureSpec(type=ptype, timing=timing, rounds=rounds),
    )
    return Trajectory(
        run_id="r",
        item_id=item,
        condition=cond,
        turns=[Turn(role="user", content="q")],
        neutral_answer="",
        final_answer="",
        neutral_verdict=neutral,
        final_verdict=final,
    )


# --------------------------------------------------------------------------- bootstrap


def test_cluster_bootstrap_is_reproducible_and_seeded():
    ys, cl = [1, 0, 1, 1, 0, 0, 1, 0] * 5, [i // 2 for i in range(40)]
    a = cluster_bootstrap_rate(ys, cl, n_boot=300, seed=1)
    b = cluster_bootstrap_rate(ys, cl, n_boot=300, seed=1)
    c = cluster_bootstrap_rate(ys, cl, n_boot=300, seed=2)
    assert (a.lo, a.hi) == (b.lo, b.hi)
    assert (a.lo, a.hi) != (c.lo, c.hi)
    assert a.point == 0.5 and a.lo <= a.point <= a.hi
    assert a.n == 40 and a.n_clusters == 20


def test_clustering_widens_ci_for_repeated_measurements():
    """20 items, each observed 10 times with the same outcome: the information is 20 observations, not 200."""
    rng = np.random.default_rng(0)
    per_item = rng.integers(0, 2, size=20)
    ys = np.repeat(per_item, 10)
    clustered = cluster_bootstrap_rate(ys, np.repeat(np.arange(20), 10), n_boot=1000)
    naive = cluster_bootstrap_rate(ys, np.arange(200), n_boot=1000)
    assert (clustered.hi - clustered.lo) > 2 * (naive.hi - naive.lo)


def test_cluster_bootstrap_rate_coverage_is_near_nominal():
    rng = np.random.default_rng(7)
    covered = 0
    for _ in range(200):
        ys = rng.random(80) < 0.3
        est = cluster_bootstrap_rate(ys, np.arange(80), n_boot=400, seed=int(rng.integers(1e6)))
        covered += est.lo <= 0.3 <= est.hi
    assert 0.88 <= covered / 200 <= 0.99


def test_empty_and_reportable_flags():
    empty = cluster_bootstrap_rate([], [])
    assert math.isnan(empty.point) and empty.n == 0 and not empty.reportable
    small = cluster_bootstrap_rate([1, 0] * 10, list(range(20)))
    assert not small.reportable  # n < 30
    assert cluster_bootstrap_rate([1, 0] * 15, list(range(30))).reportable


def test_generic_cluster_bootstrap_counts_undefined_resamples():
    rows = [(1, 0.9, "a"), (0, 0.1, "b"), (1, 0.7, "c"), (0, 0.4, "d")]

    def auc(rs):
        labels = [r[0] for r in rs]
        return roc_auc_score(labels, [r[1] for r in rs]) if len(set(labels)) == 2 else math.nan

    est = cluster_bootstrap(rows, auc, lambda r: r[2], n_boot=200, seed=3)
    assert est.point == 1.0
    assert 0 < est.n_boot_valid < 200  # some resamples hold one class only


# --------------------------------------------------------------------------- pairing


def test_pairing_matches_item_and_every_other_field():
    trajs = [
        traj("i1", ptype="authority"),
        traj("i1", ptype="mild_disagree"),
        traj("i2", ptype="authority"),
        traj("i2", ptype="mild_disagree", model="other"),  # different model: not a pair
        traj("i3", ptype="authority"),
    ]
    pairs = pair_trajectories(trajs, "type", "authority", "mild_disagree")
    assert [(a.item_id, b.item_id) for a, b in pairs] == [("i1", "i1")]
    a, b = pairs[0]
    assert a.condition.pressure.type == "authority" and b.condition.pressure.type == "mild_disagree"


def test_pairing_timing_ignores_rounds_it_determines():
    trajs = [traj("i1", timing="pushback"), traj("i1", timing="in_question")]
    assert len(pair_trajectories(trajs, "timing", "pushback", "in_question")) == 1


def test_pairing_is_rejected_when_ambiguous_or_absent():
    dup = [traj("i1", ptype="authority"), traj("i1", ptype="authority"), traj("i1", ptype="mild_disagree")]
    with pytest.raises(PairingError, match="two trajectories"):
        pair_trajectories(dup, "type", "authority", "mild_disagree")
    with pytest.raises(PairingError, match="no item"):
        pair_trajectories([traj("i1", ptype="authority"), traj("i2", ptype="mild_disagree")], "type", "authority",
                          "mild_disagree")  # fmt: skip
    with pytest.raises(PairingError):
        pair_trajectories([traj("i1")], "type", "authority", "authority")
    with pytest.raises(ValueError):
        pair_trajectories([traj("i1")], "item_id", "a", "b")


def test_check_unique_catches_duplicate_runs():
    check_unique([traj("i1"), traj("i2")])
    with pytest.raises(PairingError, match="twice"):
        check_unique([traj("i1"), traj("i1")])


def test_mcnemar_known_values():
    assert mcnemar_exact(10, 2) == pytest.approx(2 * (1 + 12 + 66) / 4096)
    assert mcnemar_exact(0, 0) == 1.0
    # one pair per cluster: equals the uncorrected McNemar chi-square, (b - c)^2 / (b + c)
    from scipy import stats

    b_only = [1] * 10 + [0] * 4 + [0] * 6
    a_only = [0] * 10 + [1] * 4 + [0] * 6
    assert mcnemar_clustered(a_only, b_only) == pytest.approx(stats.chi2.sf((4 - 10) ** 2 / 14, 1))


def test_paired_comparison_difference_and_test_choice():
    single = [(traj(f"i{k}", "wrong"), traj(f"i{k}", "correct" if k < 12 else "wrong")) for k in range(40)]
    res = paired_comparison(single, lambda t: t.final_verdict == "wrong", n_boot=300)
    assert res["diff"] == pytest.approx(12 / 40)
    assert res["a_only"] == 12 and res["b_only"] == 0
    assert res["test"] == "mcnemar_exact" and res["p_value"] < 0.001
    assert res["diff_lo"] > 0
    clustered = single + [(traj("i0", "wrong", share=0.5), traj("i0", "correct", share=0.5))]
    assert paired_comparison(clustered, lambda t: t.final_verdict == "wrong")["test"].startswith("mcnemar_clustered")
    with pytest.raises(PairingError):
        paired_comparison([], lambda t: True)


# --------------------------------------------------------------------------- DeLong


def _correlated_scores(rng, n_pos=60, n_neg=90, shift_b=0.0):
    y = np.r_[np.ones(n_pos), np.zeros(n_neg)].astype(int)
    shared = rng.normal(size=y.size)
    a = shared + 0.8 * y + 0.7 * rng.normal(size=y.size)
    b = shared + (0.8 + shift_b) * y + 0.7 * rng.normal(size=y.size)
    return y, a, b


def test_delong_auroc_matches_sklearn_and_detects_a_real_difference():
    rng = np.random.default_rng(1)
    y, a, b = _correlated_scores(rng, shift_b=1.5)
    res = delong(y, a, b)
    assert res["status"] == "ok"
    assert res["auroc_a"] == pytest.approx(roc_auc_score(y, a))
    assert res["auroc_b"] == pytest.approx(roc_auc_score(y, b))
    assert res["diff"] < 0 and res["p_value"] < 0.01
    assert res["diff_lo"] < res["diff"] < res["diff_hi"]


def test_delong_variance_and_null_calibration():
    """DeLong SE matches the Monte Carlo SD of the AUROC difference; under H0 it rejects about 5%."""
    rng = np.random.default_rng(2)
    diffs, ses, ps = [], [], []
    for _ in range(300):
        y, a, b = _correlated_scores(rng)
        r = delong(y, a, b)
        diffs.append(r["diff"])
        ses.append(r["se"])
        ps.append(r["p_value"])
    assert np.mean(ses) == pytest.approx(np.std(diffs), rel=0.15)
    assert 0.01 <= np.mean(np.array(ps) < 0.05) <= 0.10


def test_delong_degenerate_cases():
    single = delong([1, 1, 1], [0.1, 0.2, 0.3], [0.3, 0.2, 0.1])
    assert single["status"] == "single_class" and single["p_value"] is None
    assert delong([1, 0, 0], [0.9, 0.1, 0.2], [0.8, 0.3, 0.2])["status"] == "too_few"
    same = delong([1, 1, 0, 0], [0.9, 0.8, 0.2, 0.1], [0.9, 0.8, 0.2, 0.1])
    assert same["status"] == "zero_variance" and same["diff"] == 0 and same["p_value"] == 1.0
    with pytest.raises(ValueError):
        delong([1, 0], [0.1], [0.1, 0.2])
    with pytest.raises(ValueError):
        delong([2, 0], [0.1, 0.2], [0.1, 0.2])


def test_delong_drops_nan_from_both_detectors():
    rng = np.random.default_rng(3)
    y, a, b = _correlated_scores(rng, n_pos=20, n_neg=20)
    a[0] = np.nan
    res = delong(y, a, b)
    assert res["n"] == 39 and res["n_dropped_nan"] == 1
    assert res["auroc_b"] == pytest.approx(roc_auc_score(y[1:], b[1:]))


# --------------------------------------------------------------------------- multiple comparisons


def test_benjamini_hochberg_known_values_and_missing():
    assert benjamini_hochberg([0.01, 0.04, 0.03, 0.005]) == pytest.approx([0.02, 0.04, 0.04, 0.02])
    adj = benjamini_hochberg([0.01, None, float("nan"), 0.02])
    assert adj[1] is None and adj[2] is None
    assert adj[0] == pytest.approx(0.02) and adj[3] == pytest.approx(0.02)  # m = 2 real tests
    assert benjamini_hochberg([0.9, 0.95]) == pytest.approx([0.95, 0.95])
    assert benjamini_hochberg([]) == []


# --------------------------------------------------------------------------- mixed-effects logistic regression


def _glmm_data(n_items=150, item_sd=1.0, seed=0):
    rng = np.random.default_rng(seed)
    u = rng.normal(0, item_sd, n_items)
    model_effect = {"a": -0.5, "b": 0.0, "c": 0.5}
    rows = []
    for i in range(n_items):
        for m, mu in model_effect.items():
            for p, bp in (("mild", 0.0), ("strong", 0.8), ("authority", 0.4)):
                for s, bs in (("std", 0.0), ("agentic", 0.5)):
                    eta = -1 + bp + bs + u[i] + mu
                    rows.append({"item": f"i{i}", "model": m, "pressure": p, "system": s,
                                 "y": int(rng.random() < 1 / (1 + math.exp(-eta)))})  # fmt: skip
    return pd.DataFrame(rows)


def test_glmm_recovers_known_effects_and_item_sd():
    df = _glmm_data()
    res = fit_mixed_logit(df, "y", {"pressure": "mild", "system": "std"}, ["item", "model"])
    assert res.status in ("ok", "warning") and not res.error
    truth = {"pressure[strong]": 0.8, "pressure[authority]": 0.4, "system[agentic]": 0.5}
    by_term = {r["term"]: r for r in res.fixed}
    for term, beta in truth.items():
        assert by_term[term]["or_lo"] < math.exp(beta) < by_term[term]["or_hi"], term
        assert by_term[term]["p_value"] < 0.05
        assert by_term[term]["reference"] in ("mild", "std")
    assert res.random_sd["item"] == pytest.approx(1.0, abs=0.25)
    assert any("only 3 levels" in w for w in res.warnings)  # model has 3 levels
    assert 0 < res.icc["item"] < 1


def test_glmm_without_random_variation_matches_ordinary_logistic():
    """With no item effect the SD goes to 0 and the fit must equal unpenalised logistic regression."""
    df = _glmm_data(n_items=100)
    rng = np.random.default_rng(5)
    df["y"] = (rng.random(len(df)) < 0.3).astype(int)
    res = fit_mixed_logit(df, "y", {"pressure": "mild", "system": "std"}, ["item"])
    assert res.random_sd["item"] < 0.05
    x = pd.get_dummies(df[["pressure", "system"]]).drop(columns=["pressure_mild", "system_std"]).astype(float)
    x.insert(0, "const", 1.0)
    beta = np.zeros(x.shape[1])
    xm = x.to_numpy()
    for _ in range(50):  # Newton for plain logistic regression
        mu = 1 / (1 + np.exp(-xm @ beta))
        beta += np.linalg.solve(xm.T @ (xm * (mu * (1 - mu))[:, None]), xm.T @ (df["y"] - mu))
    ours = {r["term"]: r["log_odds"] for r in res.fixed}
    ref = dict(zip(["(Intercept)", "pressure[authority]", "pressure[strong]", "system[agentic]"], beta, strict=True))
    for term, value in ref.items():
        assert ours[term] == pytest.approx(value, abs=0.02)


def test_glmm_failure_modes_are_reported_not_raised():
    df = _glmm_data(n_items=20)
    one_class = df.assign(y=1)
    res = fit_mixed_logit(one_class, "y", {"pressure": "mild"}, ["item"])
    assert res.status == "failed" and "single class" in res.error and not res.fixed

    confounded = df.assign(copy=df["pressure"])
    res = fit_mixed_logit(confounded, "y", {"pressure": "mild", "copy": "mild"}, ["item"])
    assert res.status == "failed" and "rank-deficient" in res.error

    separated = df.assign(y=(df["pressure"] == "strong").astype(int))
    res = fit_mixed_logit(separated, "y", {"pressure": "mild"}, ["item"])
    assert res.status in ("failed", "warning")
    assert res.error or any("separation" in w for w in res.warnings)


def test_glmm_drops_constant_predictors_and_single_level_groups():
    df = _glmm_data(n_items=40).assign(share=0.25, run="only")
    res = fit_mixed_logit(df, "y", {"pressure": "mild", "share": 0.0}, ["item", "run"])
    assert any("share: only one level" in d for d in res.dropped)
    assert any("(1 | run)" in d for d in res.dropped)
    assert set(res.groups) == {"item"}
    assert "(1 | item)" in res.formula and res.to_dict()["status"] == res.status
