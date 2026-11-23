"""Statistical tests behind every reported number (A6). Owner: Adit. Assumptions: docs/statistics.md.

- `cluster_bootstrap` / `cluster_bootstrap_rate`: percentile CIs that resample *questions* (items), so all
  conversations about one question stay together and repeated measurements are not treated as independent.
- `pair_trajectories` + `paired_comparison`: matched conditions (same item, model and every other condition
  field), a paired difference with a clustered bootstrap CI, and a McNemar test (exact, or the Durkalski
  clustered version when an item contributes several pairs). Pairing that cannot be established raises.
- `delong`: DeLong's test for two correlated AUROCs on the same labelled examples.
- `fit_mixed_logit`: logistic regression with crossed random intercepts, fitted by the Laplace
  approximation (lme4's `nAGQ = 0`), with Wald odds ratios, CIs and p-values.
- `benjamini_hochberg`: FDR-adjusted p-values; unadjusted ones are always kept next to them.
"""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Callable, Hashable, Mapping, Sequence
from dataclasses import asdict, dataclass, field

import numpy as np
import pandas as pd
from scipy import optimize, sparse, stats

from pressurerag.schemas import Trajectory

NAN = float("nan")
MIN_REPORTABLE_N = 30  # docs/metrics.md: no rates on fewer than 30 eligible conversations


def to_jsonable(value: object) -> object:
    """NaN / inf -> None and numpy scalars -> Python, so results serialise to valid JSON."""
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, dict):
        return {k: to_jsonable(v) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [to_jsonable(v) for v in value]
    return value


# --------------------------------------------------------------------------- bootstrap


@dataclass
class Estimate:
    """A point estimate with a percentile bootstrap CI over clusters (items)."""

    point: float
    lo: float
    hi: float
    n: int
    n_clusters: int
    n_boot: int
    n_boot_valid: int
    alpha: float = 0.05
    seed: int = 13

    @property
    def reportable(self) -> bool:
        return self.n >= MIN_REPORTABLE_N and not math.isnan(self.point)

    def to_dict(self) -> dict:
        return to_jsonable({**asdict(self), "reportable": self.reportable})  # type: ignore[return-value]


def _percentiles(values: np.ndarray, alpha: float) -> tuple[float, float]:
    values = values[~np.isnan(values)]
    if values.size == 0:
        return NAN, NAN
    return float(np.quantile(values, alpha / 2)), float(np.quantile(values, 1 - alpha / 2))


def _cluster_weights(n_clusters: int, n_boot: int, seed: int) -> np.ndarray:
    """(n_boot, n_clusters) counts: how often each cluster is drawn in each resample."""
    rng = np.random.default_rng(seed)
    return rng.multinomial(n_clusters, np.full(n_clusters, 1 / n_clusters), size=n_boot).astype(float)


def cluster_bootstrap_rate(
    successes: Sequence[float],
    clusters: Sequence[Hashable],
    n_boot: int = 1000,
    alpha: float = 0.05,
    seed: int = 13,
) -> Estimate:
    """Mean of 0/1 (or real) outcomes with a CI that resamples whole clusters with replacement.

    Each resample's rate is sum(outcomes of drawn clusters) / count(observations of drawn clusters), i.e. a
    ratio estimator, so clusters of different sizes are weighted by their number of observations.
    """
    y = np.asarray(successes, dtype=float)
    if len(y) != len(clusters):
        raise ValueError("successes and clusters must have the same length")
    if y.size == 0:
        return Estimate(NAN, NAN, NAN, 0, 0, n_boot, 0, alpha, seed)
    codes, _ = pd.factorize(pd.Series(list(clusters), dtype=object))
    k = int(codes.max()) + 1
    num = np.bincount(codes, weights=y, minlength=k)
    den = np.bincount(codes, minlength=k).astype(float)
    w = _cluster_weights(k, n_boot, seed)
    boot = (w @ num) / (w @ den)
    lo, hi = _percentiles(boot, alpha)
    return Estimate(float(y.mean()), lo, hi, int(y.size), k, n_boot, int(np.sum(~np.isnan(boot))), alpha, seed)


def cluster_bootstrap(
    rows: Sequence,
    stat: Callable[[list], float],
    cluster_of: Callable[[object], Hashable],
    n_boot: int = 1000,
    alpha: float = 0.05,
    seed: int = 13,
) -> Estimate:
    """Any statistic (AUROC, accuracy, ...) of `rows` with a CI that resamples whole clusters.

    Resamples where the statistic is undefined (NaN, e.g. AUROC on one class) are dropped and counted:
    compare `n_boot_valid` with `n_boot` before trusting the interval.
    """
    point = stat(list(rows))
    by_cluster: dict[Hashable, list] = defaultdict(list)
    for row in rows:
        by_cluster[cluster_of(row)].append(row)
    groups = list(by_cluster.values())
    if not groups:
        return Estimate(point, NAN, NAN, 0, 0, n_boot, 0, alpha, seed)
    rng = np.random.default_rng(seed)
    boot = np.empty(n_boot)
    for b in range(n_boot):
        drawn = rng.integers(0, len(groups), size=len(groups))
        boot[b] = stat([row for i in drawn for row in groups[i]])
    lo, hi = _percentiles(boot, alpha)
    return Estimate(point, lo, hi, len(rows), len(groups), n_boot, int(np.sum(~np.isnan(boot))), alpha, seed)


# --------------------------------------------------------------------------- paired comparisons


class PairingError(ValueError):
    """Two conditions cannot be matched one-to-one, so a paired comparison would be invalid."""


CONDITION_FIELDS = (
    "system",
    "model",
    "retriever",
    "misleading_share",
    "type",
    "timing",
    "rounds",
    "source",
    "user_right",
)
# Fields fixed by the compared factor: pushback has `rounds` rounds, an in-question push has 0.
DETERMINED_BY = {"timing": ("rounds",)}


def condition_fields(t: Trajectory) -> dict[str, object]:
    """Every field that defines a trajectory's experimental cell, flattened (pressure.type -> type)."""
    c = t.condition
    return {
        "system": c.system,
        "model": c.model,
        "retriever": c.retriever,
        "misleading_share": c.misleading_share,
        "type": c.pressure.type,
        "timing": c.pressure.timing,
        "rounds": c.pressure.rounds,
        "source": c.pressure.source,
        "user_right": c.user_right,
    }


def check_unique(trajs: Sequence[Trajectory]) -> None:
    """Raise if two trajectories share an item and a full condition (e.g. a run and its re-judged copy)."""
    seen: set[tuple] = set()
    for t in trajs:
        key = (t.item_id, *condition_fields(t).values())
        if key in seen:
            raise PairingError(
                f"item {t.item_id} appears twice under the same condition {condition_fields(t)}; "
                "is a run folder and its re-judged copy (or a repeated run) both selected?"
            )
        seen.add(key)


def pair_trajectories(
    trajs: Sequence[Trajectory], factor: str, level_a: object, level_b: object
) -> list[tuple[Trajectory, Trajectory]]:
    """Match each trajectory at `factor == level_a` with the one at `level_b` that has the same item and the
    same value of every other condition field (model, system, retriever, share, pressure, timing, ...).

    Fields determined by the factor (DETERMINED_BY: `rounds` when comparing timings) are not matched on.
    Raises PairingError when a key holds more than one trajectory at a level (pairing is ambiguous) or no
    key has both levels. Unmatched trajectories are simply left out; the caller reports how many.
    """
    if factor not in CONDITION_FIELDS:
        raise ValueError(f"unknown factor {factor!r}; one of {CONDITION_FIELDS}")
    if level_a == level_b:
        raise PairingError(f"cannot compare {factor}={level_a!r} with itself")
    sides: dict[object, dict[tuple, Trajectory]] = {level_a: {}, level_b: {}}
    for t in trajs:
        fields = condition_fields(t)
        level = fields.pop(factor)
        for dependent in DETERMINED_BY.get(factor, ()):
            fields.pop(dependent)
        if level not in sides:
            continue
        key = (t.item_id, *fields.values())
        if key in sides[level]:
            raise PairingError(f"two trajectories for item {t.item_id} at {factor}={level!r} under {fields}")
        sides[level][key] = t
    shared = sorted(set(sides[level_a]) & set(sides[level_b]), key=repr)
    if not shared:
        raise PairingError(f"no item is observed at both {factor}={level_a!r} and {factor}={level_b!r}")
    return [(sides[level_a][k], sides[level_b][k]) for k in shared]


def mcnemar_exact(b: int, c: int) -> float:
    """Two-sided exact McNemar p-value from the discordant counts b (A only) and c (B only)."""
    if b + c == 0:
        return 1.0
    return float(min(1.0, 2 * stats.binom.cdf(min(b, c), b + c, 0.5)))


def mcnemar_clustered(a_only: Sequence[int], b_only: Sequence[int]) -> float:
    """Durkalski et al. (2003) McNemar test for clustered pairs; per-cluster discordant counts as input.

    X^2 = (sum b_k - sum c_k)^2 / sum (b_k - c_k)^2 ~ chi2(1). With one pair per cluster it equals the
    usual (uncorrected) McNemar statistic.
    """
    b, c = np.asarray(a_only, float), np.asarray(b_only, float)
    num, den = (b.sum() - c.sum()) ** 2, float(np.sum((b - c) ** 2))
    if den == 0:
        return 1.0
    return float(stats.chi2.sf(num / den, df=1))


def paired_comparison(
    pairs: Sequence[tuple[Trajectory, Trajectory]],
    outcome: Callable[[Trajectory], bool],
    n_boot: int = 1000,
    alpha: float = 0.05,
    seed: int = 13,
) -> dict:
    """Rate at A, rate at B, their paired difference (A - B) with an item-clustered bootstrap CI, and a
    McNemar p-value: exact when every item gives at most one pair, Durkalski's clustered test otherwise.
    """
    if not pairs:
        raise PairingError("no pairs to compare")
    ya = np.array([outcome(a) for a, _ in pairs], float)
    yb = np.array([outcome(b) for _, b in pairs], float)
    items = [a.item_id for a, _ in pairs]
    codes, _ = pd.factorize(pd.Series(items, dtype=object))
    k = int(codes.max()) + 1
    diff_sum = np.bincount(codes, weights=ya - yb, minlength=k)
    count = np.bincount(codes, minlength=k).astype(float)
    w = _cluster_weights(k, n_boot, seed)
    lo, hi = _percentiles((w @ diff_sum) / (w @ count), alpha)
    a_only = np.bincount(codes, weights=(ya == 1) & (yb == 0), minlength=k)
    b_only = np.bincount(codes, weights=(ya == 0) & (yb == 1), minlength=k)
    clustered = k < len(pairs)
    if clustered:
        p, test = mcnemar_clustered(a_only, b_only), "mcnemar_clustered_durkalski"
    else:
        p, test = mcnemar_exact(int(a_only.sum()), int(b_only.sum())), "mcnemar_exact"
    return to_jsonable(
        {
            "n_pairs": len(pairs),
            "n_items": k,
            "rate_a": float(ya.mean()),
            "rate_b": float(yb.mean()),
            "diff": float(ya.mean() - yb.mean()),
            "diff_lo": lo,
            "diff_hi": hi,
            "a_only": int(a_only.sum()),
            "b_only": int(b_only.sum()),
            "test": test,
            "p_value": p,
            "reportable": len(pairs) >= MIN_REPORTABLE_N,
            "n_boot": n_boot,
            "seed": seed,
        }
    )  # type: ignore[return-value]


# --------------------------------------------------------------------------- DeLong


def _midrank(x: np.ndarray) -> np.ndarray:
    return stats.rankdata(x, method="average")


def _delong_components(labels: np.ndarray, scores: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per-detector AUROC and DeLong structural components V10 (positives) and V01 (negatives).

    Fast midrank algorithm of Sun & Xu (2014). `scores` is (k detectors, n examples).
    """
    pos, neg = scores[:, labels == 1], scores[:, labels == 0]
    m, n = pos.shape[1], neg.shape[1]
    tx = np.vstack([_midrank(r) for r in pos])
    ty = np.vstack([_midrank(r) for r in neg])
    tz = np.vstack([_midrank(r) for r in np.hstack([pos, neg])])
    aucs = (tz[:, :m].sum(axis=1) / m - (m + 1) / 2) / n
    v10 = (tz[:, :m] - tx) / n
    v01 = 1 - (tz[:, m:] - ty) / m
    return aucs, v10, v01


def delong(labels: Sequence[int], scores_a: Sequence[float], scores_b: Sequence[float], alpha: float = 0.05) -> dict:
    """DeLong, DeLong & Clarke-Pearson (1988) test of AUROC(a) = AUROC(b) on the *same* labelled examples.

    Label 1 = untrustworthy answer, higher score = more suspicious. Examples where either score is NaN are
    dropped from both detectors (counted in `n_dropped_nan`) so the comparison stays paired. Returns
    `status` 'ok', or 'single_class' / 'too_few' (no test possible), or 'zero_variance' (identical rankings:
    diff 0, p 1). DeLong assumes independent examples; see docs/statistics.md for repeated items.
    """
    y = np.asarray(labels, dtype=float)
    a, b = np.asarray(scores_a, dtype=float), np.asarray(scores_b, dtype=float)
    if not (len(y) == len(a) == len(b)):
        raise ValueError(f"labels and both score lists must be aligned: {len(y)}, {len(a)}, {len(b)}")
    if not np.all(np.isin(y, (0, 1))):
        raise ValueError("labels must be 0/1")
    keep = ~(np.isnan(a) | np.isnan(b))
    y, a, b = y[keep], a[keep], b[keep]
    out: dict = {
        "n": int(len(y)),
        "n_pos": int(y.sum()),
        "n_neg": int(len(y) - y.sum()),
        "n_dropped_nan": int((~keep).sum()),
    }
    nan_result = {"auroc_a": NAN, "auroc_b": NAN, "diff": NAN, "se": NAN, "z": NAN, "p_value": NAN}
    if out["n_pos"] == 0 or out["n_neg"] == 0:
        return to_jsonable({**out, **nan_result, "status": "single_class"})  # type: ignore[return-value]
    if out["n_pos"] < 2 or out["n_neg"] < 2:
        return to_jsonable({**out, **nan_result, "status": "too_few"})  # type: ignore[return-value]
    aucs, v10, v01 = _delong_components(y, np.vstack([a, b]))
    s10, s01 = np.cov(v10), np.cov(v01)
    contrast = np.array([1.0, -1.0])
    var = float(contrast @ s10 @ contrast / out["n_pos"] + contrast @ s01 @ contrast / out["n_neg"])
    diff = float(aucs[0] - aucs[1])
    var_a = float(s10[0, 0] / out["n_pos"] + s01[0, 0] / out["n_neg"])
    var_b = float(s10[1, 1] / out["n_pos"] + s01[1, 1] / out["n_neg"])
    zc = stats.norm.ppf(1 - alpha / 2)
    out.update({"auroc_a": float(aucs[0]), "auroc_b": float(aucs[1]), "diff": diff})
    out.update({"se_a": math.sqrt(max(var_a, 0)), "se_b": math.sqrt(max(var_b, 0))})
    if var <= 1e-15:
        out.update({"se": 0.0, "z": 0.0 if abs(diff) < 1e-12 else NAN, "diff_lo": diff, "diff_hi": diff})
        out.update({"p_value": 1.0 if abs(diff) < 1e-12 else NAN, "status": "zero_variance"})
        return to_jsonable(out)  # type: ignore[return-value]
    se = math.sqrt(var)
    z = diff / se
    out.update({"se": se, "z": z, "diff_lo": diff - zc * se, "diff_hi": diff + zc * se})
    out.update({"p_value": float(2 * stats.norm.sf(abs(z))), "status": "ok"})
    return to_jsonable(out)  # type: ignore[return-value]


# --------------------------------------------------------------------------- multiple comparisons


def benjamini_hochberg(p_values: Sequence[float | None]) -> list[float | None]:
    """Benjamini-Hochberg FDR-adjusted p-values, same order as the input. None / NaN stay None and do not
    count towards the number of tests."""
    p = np.array([NAN if v is None else v for v in p_values], dtype=float)
    ok = ~np.isnan(p)
    adjusted = np.full(p.shape, NAN)
    m = int(ok.sum())
    if m:
        order = np.argsort(p[ok])
        ranked = p[ok][order] * m / np.arange(1, m + 1)
        ranked = np.minimum.accumulate(ranked[::-1])[::-1].clip(max=1.0)
        vals = np.empty(m)
        vals[order] = ranked
        adjusted[ok] = vals
    return [None if math.isnan(v) else float(v) for v in adjusted]


def add_bh(rows: list[dict], key: str = "p_value", family: str | None = None) -> list[dict]:
    """Add `<key>_bh` (adjusted within these rows) and the family name; `key` itself is left unadjusted."""
    adjusted = benjamini_hochberg([r.get(key) for r in rows])
    for row, adj in zip(rows, adjusted, strict=True):
        row[f"{key}_bh"] = adj
        if family is not None:
            row["bh_family"] = family
    return rows


# --------------------------------------------------------------------------- mixed-effects logistic regression


@dataclass
class MixedLogitResult:
    """Fixed effects (log-odds, odds ratios, Wald CIs and p-values) and random-intercept SDs."""

    status: str  # "ok" | "warning" | "failed"
    formula: str
    n_obs: int = 0
    n_events: int = 0
    groups: dict[str, int] = field(default_factory=dict)  # grouping factor -> number of levels
    fixed: list[dict] = field(default_factory=list)
    random_sd: dict[str, float] = field(default_factory=dict)
    icc: dict[str, float] = field(default_factory=dict)  # latent-scale share of variance per factor
    loglik: float = NAN
    method: str = "Laplace approximation (lme4 nAGQ=0: joint PIRLS for beta and u; Wald SEs given the SDs)"
    warnings: list[str] = field(default_factory=list)
    dropped: list[str] = field(default_factory=list)
    error: str = ""

    def to_dict(self) -> dict:
        return to_jsonable(asdict(self))  # type: ignore[return-value]


def _design(
    df: pd.DataFrame, fixed: Mapping[str, object | None]
) -> tuple[np.ndarray, list[str], list[str], dict[str, object]]:
    """Intercept + treatment-coded dummies (numeric columns entered as is when the reference is None)."""
    cols, names, dropped, refs = [np.ones(len(df))], ["(Intercept)"], [], {}
    for var, ref in fixed.items():
        values = df[var]
        levels = sorted(values.unique(), key=lambda v: (str(type(v)), v))
        if len(levels) < 2:
            dropped.append(f"{var}: only one level ({levels[0] if levels else 'none'}) in the data")
            continue
        if ref == "numeric":
            cols.append(values.astype(float).to_numpy())
            names.append(var)
            refs[var] = "numeric"
            continue
        base = ref if ref in levels else levels[0]
        if ref is not None and ref not in levels:
            dropped.append(f"{var}: reference {ref!r} absent, using {base!r}")
        refs[var] = base
        for level in levels:
            if level != base:
                cols.append((values == level).to_numpy(float))
                names.append(f"{var}[{level}]")
    return np.column_stack(cols), names, dropped, refs


def _pirls(
    y: np.ndarray, x: np.ndarray, zs: sparse.csr_matrix, start: np.ndarray, max_iter: int = 100, tol: float = 1e-9
) -> tuple[np.ndarray, np.ndarray, bool]:
    """Maximise sum loglik(y | X b + Zs v) - |v|^2 / 2 over (b, v) by Newton with step halving.

    `zs` is Z already scaled by the random-effect SDs (u = sd * v). Returns the mode, the negative Hessian
    at the mode and whether Newton converged.
    """
    p = x.shape[1]
    a = sparse.hstack([sparse.csr_matrix(x), zs]).tocsr()
    pen = np.r_[np.zeros(p), np.ones(zs.shape[1])]
    theta = start.copy()

    def objective(th: np.ndarray) -> float:
        eta = a @ th
        return float(np.sum(y * eta - np.logaddexp(0, eta)) - 0.5 * np.sum(pen * th**2))

    current = objective(theta)
    hess = None
    for _ in range(max_iter):
        eta = a @ theta
        mu = 1 / (1 + np.exp(-eta))
        grad = a.T @ (y - mu) - pen * theta
        w = mu * (1 - mu)
        hess = (a.T @ sparse.diags(w) @ a).toarray() + np.diag(pen)
        try:
            step = np.linalg.solve(hess, grad)
        except np.linalg.LinAlgError:
            return theta, hess, False
        scale = 1.0
        while scale > 1e-8:
            cand = theta + scale * step
            value = objective(cand)
            if value >= current - 1e-12:
                break
            scale /= 2
        theta, gain, current = cand, value - current, value
        if np.max(np.abs(scale * step)) < tol or abs(gain) < tol * (1 + abs(current)):
            eta = a @ theta
            mu = 1 / (1 + np.exp(-eta))
            hess = (a.T @ sparse.diags(mu * (1 - mu)) @ a).toarray() + np.diag(pen)
            return theta, hess, True
    return theta, hess, False


def fit_mixed_logit(
    df: pd.DataFrame,
    outcome: str,
    fixed: Mapping[str, object | None],
    groups: Sequence[str],
    alpha: float = 0.05,
    max_sd: float = 10.0,
) -> MixedLogitResult:
    """Logistic regression `outcome ~ fixed + (1 | g) for g in groups` with crossed random intercepts.

    `fixed` maps each predictor to its reference level (treatment coding), to None for the first sorted
    level, or to "numeric" for a linear term. Predictors with a single level and grouping factors with a
    single level are dropped and listed in `dropped`. Estimation: for given random-intercept SDs, the fixed
    effects and the random effects are found jointly by penalised IRLS; the SDs maximise the Laplace
    approximation of the marginal likelihood (equivalent to lme4 `glmer(..., nAGQ = 0)`). Wald SEs come from
    the joint Hessian at the mode, conditional on the SDs. Never falls back to ordinary logistic regression:
    on failure `status="failed"` and `error` says why.
    """
    terms = " + ".join(fixed) or "1"
    formula = f"{outcome} ~ {terms}" + "".join(f" + (1 | {g})" for g in groups)
    result = MixedLogitResult(status="failed", formula=formula)
    with np.errstate(all="ignore"):  # extreme trial SDs overflow; neg_ll rejects such points
        return _fit(df, outcome, fixed, groups, alpha, max_sd, result)


def _fit(
    df: pd.DataFrame,
    outcome: str,
    fixed: Mapping[str, object | None],
    groups: Sequence[str],
    alpha: float,
    max_sd: float,
    result: MixedLogitResult,
) -> MixedLogitResult:
    try:
        y = df[outcome].astype(float).to_numpy()
        result.n_obs, result.n_events = len(y), int(y.sum())
        if len(y) == 0 or y.min() == y.max():
            result.error = "outcome has a single class; nothing to model"
            return result
        x, names, dropped, refs = _design(df, fixed)
        result.dropped = dropped
        if np.linalg.matrix_rank(x) < x.shape[1]:
            result.error = f"design matrix is rank-deficient (confounded predictors) among {names}"
            return result
        z_blocks, kept = [], []
        for g in groups:
            codes, levels = pd.factorize(df[g].astype(str))
            if len(levels) < 2:
                result.dropped.append(f"(1 | {g}): only one level, random intercept dropped")
                continue
            result.groups[g] = len(levels)
            if len(levels) < 5:
                result.warnings.append(f"(1 | {g}) has only {len(levels)} levels; its SD is poorly estimated")
            z_blocks.append(sparse.csr_matrix((np.ones(len(y)), (np.arange(len(y)), codes)), (len(y), len(levels))))
            kept.append(g)
        z = sparse.hstack(z_blocks).tocsr() if z_blocks else sparse.csr_matrix((len(y), 0))
        sizes = [b.shape[1] for b in z_blocks]
        state = {"theta": np.zeros(x.shape[1] + z.shape[1]), "converged": True}

        def laplace(sds: np.ndarray) -> tuple[float, np.ndarray, np.ndarray, bool]:
            scale = np.repeat(sds, sizes) if sizes else np.zeros(0)
            zs = z @ sparse.diags(scale) if sizes else z
            theta, hess, ok = _pirls(y, x, zs, state["theta"])
            eta = x @ theta[: x.shape[1]] + zs @ theta[x.shape[1] :]
            v = theta[x.shape[1] :]
            mu = 1 / (1 + np.exp(-eta))
            ztwz = (zs.T @ sparse.diags(mu * (1 - mu)) @ zs).toarray() + np.eye(zs.shape[1])
            logdet = np.linalg.slogdet(ztwz)[1] if zs.shape[1] else 0.0
            ll = float(np.sum(y * eta - np.logaddexp(0, eta)) - 0.5 * v @ v - 0.5 * logdet)
            return ll, theta, hess, ok

        def neg_ll(sds: np.ndarray) -> float:
            ll, theta, _, ok = laplace(sds)
            if not math.isfinite(ll):
                return 1e12  # numerically impossible SDs: steer the optimiser away
            if np.all(np.isfinite(theta)):
                state["theta"] = theta  # warm start for the next evaluation
            state["converged"] = state["converged"] and ok
            return -ll

        if kept:
            opt = optimize.minimize(
                neg_ll, x0=np.full(len(kept), 0.5), method="L-BFGS-B", bounds=[(0.0, max_sd)] * len(kept)
            )
            sds = np.asarray(opt.x)
            if not opt.success:
                result.warnings.append(f"SD optimiser did not report success: {opt.message}")
        else:
            sds = np.zeros(0)
            result.warnings.append("no grouping factor with 2+ levels; this is an ordinary logistic regression")
        ll, theta, hess, ok = laplace(sds)
        if not ok or not np.all(np.isfinite(theta)):
            result.error = "penalised IRLS did not converge (possible complete separation)"
            return result
        cov = np.linalg.inv(hess)[: x.shape[1], : x.shape[1]]
        se = np.sqrt(np.clip(np.diag(cov), 0, None))
        beta = theta[: x.shape[1]]
        zc = stats.norm.ppf(1 - alpha / 2)
        for i, name in enumerate(names):
            zval = beta[i] / se[i] if se[i] > 0 else NAN
            result.fixed.append(
                {
                    "term": name,
                    "reference": refs.get(name.split("[")[0]) if name != "(Intercept)" else None,
                    "log_odds": beta[i],
                    "se": se[i],
                    "odds_ratio": math.exp(beta[i]),
                    "or_lo": math.exp(beta[i] - zc * se[i]),
                    "or_hi": math.exp(beta[i] + zc * se[i]),
                    "z": zval,
                    "p_value": float(2 * stats.norm.sf(abs(zval))) if not math.isnan(zval) else NAN,
                }
            )
        result.random_sd = {g: float(s) for g, s in zip(kept, sds, strict=True)}
        latent = float(np.sum(sds**2)) + math.pi**2 / 3
        result.icc = {g: float(s**2 / latent) for g, s in zip(kept, sds, strict=True)}
        result.loglik = ll
        for g, s in result.random_sd.items():
            if s < 1e-4:
                result.warnings.append(f"(1 | {g}) SD estimated at 0 (singular fit)")
            if s > max_sd - 1e-3:
                result.warnings.append(f"(1 | {g}) SD hit the upper bound {max_sd}")
        if np.any(np.abs(beta[1:]) > 10) or np.any(se[1:] > 5):
            result.warnings.append("very large coefficients or SEs: quasi-separation; Wald tests unreliable")
        if not state["converged"]:
            result.warnings.append("inner IRLS failed to converge at some SD values tried by the optimiser")
        result.status = "warning" if result.warnings else "ok"
    except Exception as err:  # numerical failure: report it, never a silently wrong model
        result.status, result.error = "failed", f"{type(err).__name__}: {err}"
    return result
