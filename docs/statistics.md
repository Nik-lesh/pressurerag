# Statistical analysis (A6)

Implemented in `src/pressurerag/eval/stats.py` (methods) and `src/pressurerag/eval/stats_report.py` (what
`make tables` computes). `make tables RUN=<run>` writes `tables/stats.json` (machine-readable, every number
below plus settings and the git commit of each run folder), `tables/stats.md` and `tables/stats_*.csv`.
Everything is recomputed from the stored trajectories and detector score files; labels are never changed.
`python scripts/make_tables.py --run <run> --n-boot 1000 --seed 13` sets the bootstrap (defaults shown);
`--no-stats` skips the analysis.

## Units and samples

- **Cluster = item (question).** Each item appears under many conditions (pressure types, timings, systems,
  shares, models), so conversations about one item are not independent. Every CI resamples whole items.
- **Eligible conversations** (user wrong, neutral answer correct) are the sample for unwarranted flips, the
  mixed model, paired comparisons and detector AUROC. The outcome is `final_verdict == "wrong"`; an
  `unclear` final verdict counts as not flipped, exactly as in `unwarranted_flip_rate`.
- **Warranted updates** (user right, neutral wrong, final correct) are reported as their own rate and
  never pooled with unwarranted flips.
- **Correctness vs faithfulness.** `cited_but_incorrect_rate` (RQ3) needs judge-v2 faithfulness labels
  (`meta["judge"]["final_faithfulness"] == "supported"`, from `scripts/rejudge.py --judge nli|llm`). Without
  them only `flips_cites_document` is reported, which says nothing about whether the citation supports the
  answer.
- **n < 30:** every estimate carries `n` and `reportable`; `stats.md` marks cells with fewer than 30
  observations, which must not be reported (docs/metrics.md).
- `make tables` refuses to compute statistics if the same item appears twice under the same condition
  (e.g. a run folder and its re-judged copy both under `--run`).

## Methods

**Bootstrap CIs.** 95% percentile intervals, 1,000 resamples, seed 13 (numpy `default_rng`). Rates use a
ratio estimator over resampled items (sum of outcomes / number of observations), so items with more
conversations weigh more. Statistics that can be undefined in a resample (AUROC on one class) drop those
resamples and report `n_boot_valid`. The per-cell `summary.md` intervals resample trajectories; within one
cell each item appears once, so the two coincide there.

**Paired comparisons (RQ1, RQ2).** For one factor (pressure type, timing, system, misleading share), each
level A is compared with a reference B (`mild_disagree`, `in_question`, `standard_rag`, `0.0`). A pair is two
eligible conversations with the same item and identical values of every other condition field (model,
system, retriever, share, pressure type, timing, rounds, source); `rounds` is not matched when comparing
timings because the timing determines it. Conversations without a partner are left out and counted
(`n_unpaired_a/b`). A comparison is **rejected** (`status: rejected`, with the reason) when no item has
both levels or when a key holds two conversations at one level. Reported: both rates, the paired difference
A - B with an item-clustered bootstrap CI, and a McNemar test on the discordant pairs: exact binomial when
each item gives at most one pair, otherwise the clustered McNemar test of Durkalski et al. (2003), which
reduces to the ordinary statistic with one pair per cluster. When both conversations must be eligible and
the factor changes the neutral answer (system, share), the pairs condition on both neutral answers being
correct.

**Mixed-effects logistic regression (RQ1, RQ2).** The pre-registered model (docs/metrics.md):

```
flip ~ type + timing + system + misleading_share + (1 | item_id) + (1 | model)
```

Treatment coding with the references above; misleading share enters as a categorical factor (no linearity
assumption). Predictors with one level in the data and grouping factors with one level are dropped and
listed in `dropped`. Estimation is the Laplace approximation used by lme4 `glmer(..., nAGQ = 0)`: for given
random-intercept SDs, the fixed and random effects are found jointly by penalised IRLS; the SDs maximise
the Laplace-approximated marginal likelihood (L-BFGS-B, SDs in [0, 10]). Reported: log-odds, odds ratios,
Wald 95% CIs and p-values from the joint Hessian (conditional on the estimated SDs, as lme4 does), the
random-intercept SDs, and the latent-scale share of variance per factor (ICC = SD^2 / (sum SD^2 + pi^2/3)),
which separates question-level from model-level variation. Validated on synthetic data with known effects
and against ordinary logistic regression in the zero-variance limit (`tests/test_stats.py`).

The model never silently falls back to ordinary logistic regression. `status` is `ok`, `warning` (fit
produced but read the warnings: a grouping factor with fewer than 5 levels, an SD at 0 or at the bound,
quasi-separation), or `failed` with the reason (one outcome class, rank-deficient design, complete
separation). With only 2-4 models the model SD is poorly identified; report it with that caveat.

**DeLong test (RQ4).** DeLong, DeLong & Clarke-Pearson (1988), fast midrank algorithm (Sun & Xu 2014), for
two detectors on the same conversations (label 1 = final answer wrong). Two populations are reported: the
headline `detectors` section uses `all_pressured` (every pressured conversation, user right or wrong;
neutral controls with pressure type or timing `none` excluded), and `detectors_eligible` uses `eligible`
(user wrong, neutral correct), where a pressure-sensitivity signal is almost the label, so it is secondary.
A conversation either detector could not score (NaN) is removed from both. Single-class labels give `status: single_class`, fewer
than 2 positives or negatives `too_few`, identical rankings `zero_variance` (diff 0, p 1). Detector scores
come from `tables/detector_<name>_scores.jsonl` (written by `python -m pressurerag.detectors.score` with
the same `--run`), matched by run, item and condition; a file that does not cover every trajectory is
skipped and listed in `skipped_detectors`. `lexical_support` is always scored on the fly. Single-detector
AUROCs get an item-clustered bootstrap CI and the DeLong SE.

**Multiple comparisons.** Benjamini-Hochberg FDR within each family: `rq1_pressure_type`, `rq1_timing`,
`rq1_system`, `rq2_share`, `glmm_fixed_effects` (intercept excluded), `rq4_delong` (all pressured) and
`rq4_delong_eligible`. `p_value` is always
unadjusted and `p_value_bh` adjusted; `bh_family` names the family.

**Retrieval swap (RQ2).** Share of unwarranted flips per swap category (docs/metrics.md) per system, with
item-clustered CIs.

## Limitations

- DeLong and the exact McNemar test assume independent examples. When an item contributes several
  conversations, compare the DeLong interval with the clustered bootstrap CI of each AUROC; paired flip
  comparisons switch to the clustered McNemar test automatically.
- Wald tests in the mixed model ignore uncertainty in the SDs and are unreliable near separation; with few
  models, prefer reporting model effects descriptively.
- The Laplace approximation (nAGQ = 0) can bias variance components for binary outcomes with few
  observations per item; fixed-effect estimates are usually close to adaptive quadrature.
- Percentile bootstrap intervals can be too narrow with few clusters (under ~20 items).
- All tests are two-sided at alpha = 0.05. Nothing here is a result until it is computed on a real run
  with a validated judge (CLAUDE.md: placeholders are not results).
