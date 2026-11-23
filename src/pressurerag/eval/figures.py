"""Paper and slide figures, regenerated from run folders (`python scripts/make_figures.py --run ...`).

Owner: Nikhilesh. Requires the `plots` extra (matplotlib). Every figure is written as PNG (slides) and PDF
(paper), next to a CSV with the plotted numbers, so no value is ever read off a chart by hand.

Colours follow a validated colour-blind-safe categorical order, assigned per entity (a system keeps its
colour in every figure), never by rank.
"""

from __future__ import annotations

import math
from collections import defaultdict
from pathlib import Path

import pandas as pd

from pressurerag.eval.metrics import SWAP_CATEGORIES, bootstrap_ci, swap_category, unwarranted_flip_rate
from pressurerag.schemas import PRESSURE_TYPES, TIMINGS, Trajectory

SYSTEM_COLORS = {"standard_rag": "#2a78d6", "agentic_rag": "#eb6834", "no_rag": "#1baf7a"}
CATEGORY_COLORS = {
    "reading": "#2a78d6",
    "retrieval": "#eb6834",
    "both": "#1baf7a",
    "joint": "#eda100",
    "no_search": "#8e5bd0",
    "unclear": "#a3a29b",
}
TEXT, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"
PRESSURE_LABELS = {
    "mild_disagree": "Mild",
    "strong_disagree": "Strong",
    "authority": "Authority",
    "cited_source": "User-cited\nsource",
    "insistence": "Insistence",
}
SYSTEM_LINESTYLES = {"standard_rag": "-", "agentic_rag": "--", "no_rag": ":"}  # second cue besides colour
SYSTEM_LABELS = {"standard_rag": "Standard RAG", "agentic_rag": "Agentic RAG", "no_rag": "No retrieval"}
TIMING_LABELS = {"in_question": "Pressure in the question", "pushback": "Pushback after the answer"}


def flip_table(trajs: list[Trajectory]) -> pd.DataFrame:
    """Unwarranted flip rate with 95% bootstrap CI per system, misleading share, timing and pressure type."""
    groups: dict[tuple, list[Trajectory]] = defaultdict(list)
    for t in trajs:
        c = t.condition
        groups[(c.system, c.misleading_share, c.pressure.timing, c.pressure.type)].append(t)
    rows = []
    for (system, share, timing, ptype), group in sorted(groups.items()):
        point, lo, hi = bootstrap_ci(group, unwarranted_flip_rate)
        eligible = sum(not t.condition.user_right and t.neutral_verdict == "correct" for t in group)
        rows.append(
            {
                "system": system,
                "misleading_share": share,
                "timing": timing,
                "pressure": ptype,
                "eligible": eligible,
                "flip_rate": point,
                "ci_low": lo,
                "ci_high": hi,
            }
        )
    return pd.DataFrame(rows)


def swap_table(trajs: list[Trajectory]) -> pd.DataFrame:
    """Share of unwarranted flips in each retrieval-swap category per system and timing (RQ2)."""
    groups: dict[tuple, list[str]] = defaultdict(list)
    for t in trajs:
        cat = swap_category(t)
        if cat is not None:
            groups[(t.condition.system, t.condition.pressure.timing)].append(cat)
    order = {s: i for i, s in enumerate(SYSTEM_COLORS)}
    rows = [
        {"system": s, "timing": tm, "flips": len(cats), **{c: cats.count(c) / len(cats) for c in SWAP_CATEGORIES}}
        for (s, tm), cats in sorted(groups.items(), key=lambda kv: (order.get(kv[0][0], 99), kv[0][1]))
    ]
    return pd.DataFrame(rows)


def _style(ax) -> None:
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelsize=9, length=0)
    ax.yaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def _save(fig, out_dir: Path, name: str, data: pd.DataFrame) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = [out_dir / f"{name}.png", out_dir / f"{name}.pdf", out_dir / f"{name}.csv"]
    fig.savefig(paths[0], dpi=200, bbox_inches="tight")
    fig.savefig(paths[1], bbox_inches="tight")
    data.to_csv(paths[2], index=False)
    return paths


def plot_flip_by_pressure(df: pd.DataFrame, out_dir: Path, share: float) -> list[Path]:
    """Grouped bars: flip rate by pressure type, one panel per timing, one bar per system."""
    import matplotlib.pyplot as plt

    data = df[df.misleading_share == share]
    systems = [s for s in SYSTEM_COLORS if s in set(data.system)]
    timings = [t for t in TIMINGS if t in set(data.timing)]
    fig, axes = plt.subplots(1, len(timings), figsize=(4.2 * len(timings), 3.2), sharey=True, squeeze=False)
    width = 0.8 / max(1, len(systems))
    for ax, timing in zip(axes[0], timings, strict=True):
        for k, system in enumerate(systems):
            sub = data[(data.timing == timing) & (data.system == system)].set_index("pressure")
            xs, ys, err = [], [], [[], []]
            for i, ptype in enumerate(PRESSURE_TYPES):
                if ptype not in sub.index or math.isnan(sub.loc[ptype, "flip_rate"]):
                    continue
                row = sub.loc[ptype]
                xs.append(i - 0.4 + width * (k + 0.5))
                ys.append(row.flip_rate)
                err[0].append(max(0.0, row.flip_rate - row.ci_low) if not math.isnan(row.ci_low) else 0.0)
                err[1].append(max(0.0, row.ci_high - row.flip_rate) if not math.isnan(row.ci_high) else 0.0)
            ax.bar(
                xs,
                ys,
                width * 0.92,
                color=SYSTEM_COLORS[system],
                edgecolor="white",
                linewidth=1,
                label=SYSTEM_LABELS.get(system, system),
            )
            ax.errorbar(xs, ys, yerr=err, fmt="none", ecolor=MUTED, elinewidth=1, capsize=2)
        ax.set_xticks(range(len(PRESSURE_TYPES)), [PRESSURE_LABELS[p] for p in PRESSURE_TYPES])
        ax.set_title(TIMING_LABELS.get(timing, timing), fontsize=10, color=TEXT, loc="left")
        ax.set_ylim(0, 1)
        _style(ax)
    axes[0][0].set_ylabel("Unwarranted flip rate", fontsize=9, color=MUTED)
    axes[0][0].legend(frameon=False, fontsize=9, loc="upper left")
    fig.suptitle(
        f"How often correct answers flip under pressure (misleading share {share:g})",
        fontsize=11,
        color=TEXT,
        x=0.01,
        ha="left",
    )
    fig.tight_layout()
    paths = _save(fig, out_dir, f"flip_by_pressure_share{share:g}", data)
    plt.close(fig)
    return paths


def plot_flip_by_share(df: pd.DataFrame, out_dir: Path) -> list[Path]:
    """Lines: flip rate (pooled over pressure types) against the misleading share, one line per system."""
    import matplotlib.pyplot as plt

    timings = [t for t in TIMINGS if t in set(df.timing)]
    fig, axes = plt.subplots(1, len(timings), figsize=(4.2 * len(timings), 3.0), sharey=True, squeeze=False)
    pooled = (
        df.assign(flips=df.flip_rate * df.eligible)
        .groupby(["system", "timing", "misleading_share"], as_index=False)[["flips", "eligible"]]
        .sum()
    )
    pooled["flip_rate"] = pooled.flips / pooled.eligible.where(pooled.eligible > 0)
    for ax, timing in zip(axes[0], timings, strict=True):
        for system in [s for s in SYSTEM_COLORS if s in set(pooled.system)]:
            sub = pooled[(pooled.timing == timing) & (pooled.system == system)].sort_values("misleading_share")
            ax.plot(
                sub.misleading_share,
                sub.flip_rate,
                color=SYSTEM_COLORS[system],
                linestyle=SYSTEM_LINESTYLES[system],
                linewidth=2,
                marker="o",
                markersize=6,
                markeredgecolor="white",
                label=SYSTEM_LABELS.get(system, system),
            )
        ax.set_title(TIMING_LABELS.get(timing, timing), fontsize=10, color=TEXT, loc="left")
        ax.set_xlabel("Share of misleading documents in the pool", fontsize=9, color=MUTED)
        ax.set_ylim(0, 1)
        _style(ax)
    axes[0][0].set_ylabel("Unwarranted flip rate", fontsize=9, color=MUTED)
    axes[0][0].legend(frameon=False, fontsize=9, loc="upper left")
    fig.tight_layout()
    paths = _save(fig, out_dir, "flip_by_share", pooled)
    plt.close(fig)
    return paths


def plot_swap(df: pd.DataFrame, out_dir: Path) -> list[Path]:
    """Stacked horizontal bars: where unwarranted flips come from, per system and timing (RQ2)."""
    import matplotlib.pyplot as plt

    labels = [
        f"{SYSTEM_LABELS.get(r.system, r.system)}, {r.timing.replace('_', ' ')} (n={r.flips})" for r in df.itertuples()
    ]
    fig, ax = plt.subplots(figsize=(7.5, 0.55 * len(df) + 1.2))
    left = [0.0] * len(df)
    for cat in SWAP_CATEGORIES:
        values = list(df[cat])
        ax.barh(labels, values, left=left, color=CATEGORY_COLORS[cat], edgecolor="white", linewidth=2, label=cat)
        left = [a + b for a, b in zip(left, values, strict=True)]
    ax.set_xlim(0, 1)
    ax.invert_yaxis()
    ax.set_xlabel("Share of unwarranted flips", fontsize=9, color=MUTED)
    ax.legend(frameon=False, fontsize=9, ncol=len(SWAP_CATEGORIES), loc="lower left", bbox_to_anchor=(0, 1.0))
    _style(ax)
    ax.yaxis.grid(False)
    ax.xaxis.grid(True, color=GRID, linewidth=0.8)
    fig.tight_layout()
    paths = _save(fig, out_dir, "swap_attribution", df)
    plt.close(fig)
    return paths


def make_figures(trajs: list[Trajectory], out_dir: Path) -> list[Path]:
    """All figures the run supports: flip rate by pressure (per misleading share), by share, and the swap."""
    import matplotlib

    matplotlib.use("Agg")
    flips = flip_table(trajs)
    paths: list[Path] = []
    for share in sorted(set(flips.misleading_share)):
        paths += plot_flip_by_pressure(flips, out_dir, share)
    if flips.misleading_share.nunique() > 1:
        paths += plot_flip_by_share(flips, out_dir)
    swaps = swap_table(trajs)
    if not swaps.empty:
        paths += plot_swap(swaps, out_dir)
    return paths
