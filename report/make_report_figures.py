"""Builds every figure in the final report from the results in this repository.
Run from the repo root:  python3 docs/report/make_report_figures.py
Reads results/ and results/combined/ (made by src/evaluate.py and src/k_check.py) and writes
docs/report/figs/<name>.pdf (for the paper) and .png (for slides). The case-study figure runs the
recommender itself on SR Legacy.

Colors are ColorBrewer and were checked for colorblind safety and contrast on white:
  datasets  SR Legacy = Dark2 teal #1b9e77,  SR + FNDDS = Dark2 purple #7570b3
  tiers     1,500 mg/day = Oranges #8c2d04,  2,300 mg/day = Oranges #f16913
Each figure colors by dataset or by tier, never both, so a color always means the same thing.
"""
import os
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
SR, CB = ROOT / "results", ROOT / "results" / "combined"
OUT = Path(__file__).resolve().parent / "figs"
OUT.mkdir(parents=True, exist_ok=True)

SR_COLOR, CB_COLOR = "#1b9e77", "#7570b3"      # ColorBrewer Dark2
T1500, T2300 = "#8c2d04", "#f16913"            # ColorBrewer Oranges
OVER, SAFE = "#cb181d", "#bdbdbd"              # ColorBrewer Reds, Greys
REF, GUIDE, GRID = "#252525", "#969696", "#e5e5e5"
DATASETS = [("SR Legacy", SR, SR_COLOR), ("SR + FNDDS", CB, CB_COLOR)]
TIERS = [(1500, T1500, "-", "o"), (2300, T2300, "--", "s")]
COL, WIDE = 3.45, 7.16                         # IEEE column and page width (inches)

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
    "font.size": 7.5, "axes.titlesize": 8, "axes.labelsize": 7.5, "legend.fontsize": 6.5,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": "#525252", "xtick.color": "#525252", "ytick.color": "#525252",
    "mathtext.fontset": "stix",                # math (lambda, >=) in a Times-like font, matching the text
    "pdf.fonttype": 42, "savefig.dpi": 300,
})


def rd(folder, name):
    return pd.read_csv(folder / name)


def grid(ax, axis="y"):
    ax.grid(True, axis=axis, color=GRID, linewidth=0.6, zorder=0)
    ax.set_axisbelow(True)


def save(fig, name):
    fig.savefig(OUT / f"{name}.pdf")
    fig.savefig(OUT / f"{name}.png")
    plt.close(fig)
    print("wrote", OUT / f"{name}.pdf")


def motivation():
    """Users (of 100) who get at least one over-cap food from the unfiltered recommender"""
    fig, ax = plt.subplots(figsize=(COL, 2.1))
    labels = ["Regular\n1,500", "Regular\n2,300", "Salty\n1,500", "Salty\n2,300"]
    x, w = np.arange(4), 0.36
    for i, (name, folder, color) in enumerate(DATASETS):
        r = rd(folder, "evaluation_summary.csv").set_index("tier").free_violating_profiles
        s = rd(folder, "salty_evaluation_summary.csv").set_index("tier").free_violating_profiles
        vals = [r[1500], r[2300], s[1500], s[2300]]
        xs = x + (i - 0.5) * w
        ax.bar(xs, vals, w * 0.92, label=name, color=color, zorder=3)
        for xi, v in zip(xs, vals):
            ax.text(xi, v + 0.8, f"{v}", ha="center", fontsize=6.5)
    ax.set_xticks(x, labels)
    ax.set_ylabel("Users with $\\geq$1 over-cap food")
    ax.set_xlabel("Workload and DASH tier (mg/day)")
    ax.set_ylim(0, 42)
    ax.legend(frameon=False, loc="upper left")
    grid(ax)
    fig.tight_layout(pad=0.3)
    save(fig, "fig_motivation")


def soft_sweep():
    """Soft-penalty sweep on SR Legacy salty-goal users, both tiers, against the hard filter"""
    sw = rd(SR, "salty_soft_penalty_summary.csv")
    pens = [0, .01, .02, .05, .1, .2, .5, 1]
    xp = np.arange(len(pens))
    fig, axs = plt.subplots(1, 3, figsize=(WIDE, 1.95))
    for tier, color, ls, mk in TIERS:
        s = sw[(sw.tier == tier) & (sw.method == "soft")].set_index("penalty").loc[pens]
        h = sw[(sw.tier == tier) & (sw.method == "hard")].iloc[0]
        kw = dict(color=color, ls=ls, marker=mk, ms=3.5, lw=1.2)
        axs[0].plot(xp, s.violating_profiles, label=f"Soft penalty, {tier:,}", **kw)
        axs[1].plot(xp, s.fidelity, **kw)
        axs[2].plot(xp, s.jaccard_vs_hard, **kw)
        axs[1].axhline(h.fidelity, color=REF, lw=0.9, ls=ls)
    axs[0].axhline(0, color=REF, lw=1.2, label="Hard filter")
    h1500 = sw[(sw.tier == 1500) & (sw.method == "hard")].fidelity.iloc[0]
    axs[1].text(0.1, h1500 + 0.0012, "hard filter", color=REF, fontsize=6.5)
    axs[0].set_ylabel("Users with $\\geq$1 over-cap food")
    axs[1].set_ylabel("Mean fidelity (cosine)")
    axs[2].set_ylabel("Jaccard overlap with hard list")
    axs[0].legend(frameon=False)
    for a, t in zip(axs, ["(a)", "(b)", "(c)"]):
        a.set_xticks(xp, [str(p).lstrip("0") if p else "0" for p in pens])
        a.set_xlabel("Penalty $\\lambda$")
        a.set_title(t, loc="left")
        grid(a)
    fig.tight_layout(pad=0.4)
    save(fig, "fig_soft_sweep")


LOSS_BINS = [("No change", None, None), ("Under 1%", -1, 0), ("1 to 5%", -5, -1), ("5 to 10%", -10, -5),
             ("Over 10%", None, -10)]
LOSS_COLORS = ["#f0f0f0", "#fcbba1", "#fb6a4a", "#cb181d", "#67000d"]   # Greys + ColorBrewer Reds, light to dark


def loss_ranges(rel):
    """Counts users per fidelity-loss range (rel = % change, 0 or negative)"""
    counts = []
    for label, low, high in LOSS_BINS:
        if label == "No change":
            counts.append(int((rel.abs() < 1e-9).sum()))
        elif low is None:
            counts.append(int((rel < high).sum()))
        else:
            counts.append(int(((rel >= low) & (rel < high) & (rel.abs() >= 1e-9)).sum()))
    return counts


def fidelity_change():
    """How much the hard filter lowers each salty-goal user's fidelity, as user counts per loss range"""
    rows = []
    for name, folder, _ in DATASETS:
        r = rd(folder, "salty_evaluation_results.csv")
        for tier, *_ in TIERS:
            s = r[r.tier == tier]
            rel = 100 * (s.fidelity_hard - s.fidelity_free) / s.fidelity_free
            counts = loss_ranges(rel)
            assert sum(counts) == len(s)
            rows.append((f"{name}, {tier:,}", counts))
    # "No change" is written next to each group's name instead of drawn, so the bars only show the
    # users who lost fidelity and the scale stretches to fit them (about 3x bigger than a 0-100 scale)
    fig, ax = plt.subplots(figsize=(COL, 1.9))
    y = np.arange(len(rows))[::-1]
    # Every segment prints its true count. A one-user segment is too thin to hold its number, so segments are
    # drawn at least MIN_WIDTH users wide; the x axis has no tick numbers, so no one reads a width as a count
    MIN_WIDTH = 2.2
    drawn = lambda n: max(n, MIN_WIDTH) if n else 0
    most = max(sum(drawn(n) for n in c[1:]) for _, c in rows)
    for yi, (label, counts) in zip(y, rows):
        left = 0
        for color, n in zip(LOSS_COLORS[1:], counts[1:]):
            if not n:
                continue
            w = drawn(n)
            ax.barh(yi, w, left=left, height=0.66, color=color, edgecolor="white", linewidth=0.8, zorder=3)
            dark = color in ("#cb181d", "#67000d", "#fb6a4a")
            ax.text(left + w / 2, yi, str(n), ha="center", va="center", fontsize=7,
                    color="white" if dark else "black")
            left += w
    ax.set_yticks(y, [f"{label}\n{counts[0]} unchanged" for label, counts in rows])
    ax.tick_params(axis="y", labelcolor="black", length=0, labelsize=7)
    ax.set_xlim(0, most + 1)
    ax.set_xticks([])
    ax.spines["bottom"].set_visible(False)
    ax.set_xlabel("Salty-goal users whose fidelity dropped (of 100)")
    from matplotlib.patches import Patch
    handles = [Patch(color=c, label=l) for (l, *_), c in zip(LOSS_BINS[1:], LOSS_COLORS[1:])]
    ax.legend(handles=handles, title="Fidelity loss from the hard filter", title_fontsize=6.5, frameon=False,
              ncol=4, loc="lower center", bbox_to_anchor=(0.42, 1.0), handlelength=1, columnspacing=0.8,
              handletextpad=0.4, fontsize=6.2)
    ax.spines["left"].set_visible(False)
    fig.tight_layout(pad=0.3)
    save(fig, "fig_fidelity_change")


def k_check():
    """Inertia and silhouette for k = 2..15 on both datasets"""
    fig, axs = plt.subplots(1, 2, figsize=(COL, 1.8))
    for (name, folder, color), mk in zip(DATASETS, ["o", "s"]):
        k = rd(folder, "k_check.csv")
        axs[0].plot(k.k, k.inertia / k.inertia.iloc[0], marker=mk, color=color, ms=2.5, lw=1, label=name)
        axs[1].plot(k.k, k.silhouette, marker=mk, color=color, ms=2.5, lw=1)
    for a, t in zip(axs, ["(a)", "(b)"]):
        for kk in (4, 8):
            a.axvline(kk, color=GUIDE, ls="--", lw=0.8)
        a.set_xlabel("Clusters $k$")
        a.set_xticks([2, 4, 6, 8, 10, 12, 14])
        a.set_title(t, loc="left")
        grid(a)
    axs[0].set_ylabel("Inertia (relative to $k{=}2$)")
    axs[1].set_ylabel("Silhouette")
    axs[0].legend(frameon=False)
    fig.tight_layout(pad=0.3)
    save(fig, "fig_k_check")


def conditions():
    """(a) Users whose sodium-only list has a food over an added CKD / diabetes cap (a real USDA value above
    the cap; foods with an unknown value are counted separately in the conditions table);
    (b) mean fidelity change from adding the caps"""
    rows = []
    for cond, rf, sf, col in [("CKD", "kidney_comparison_summary.csv", "salty_kidney_comparison_summary.csv",
                               "dash_over_kidney"),
                              ("Diabetes", "diabetes_comparison_summary.csv", "salty_diabetes_comparison_summary.csv",
                               "dash_over_diabetes")]:
        for wl, f in [("regular", rf), ("salty", sf)]:
            s = rd(SR, f).set_index("tier")
            rows.append((f"{cond}\n{wl}", [s.loc[t, col] for t, *_ in TIERS],
                         [s.loc[t, "fidelity_change_pct"] for t, *_ in TIERS]))
    fig, axs = plt.subplots(1, 2, figsize=(WIDE, 1.9))
    x, w = np.arange(len(rows)), 0.36
    for j, (title, ylabel, idx) in enumerate([("(a)", "Users whose sodium-only list has\na food over the added caps (of 100)", 1),
                                              ("(b)", "Mean fidelity change\nwhen caps are added (%)", 2)]):
        for i, (tier, color, _, _) in enumerate(TIERS):
            axs[j].bar(x + (i - 0.5) * w, [r[idx][i] for r in rows], w * 0.92, color=color, zorder=3,
                       label=f"{tier:,} mg/day")
        axs[j].set_xticks(x, [r[0] for r in rows])
        axs[j].set_ylabel(ylabel)
        axs[j].set_title(title, loc="left")
        grid(axs[j])
    axs[1].axhline(0, color=REF, lw=0.6)
    axs[0].legend(frameon=False, loc="upper left")
    fig.tight_layout(pad=0.4)
    save(fig, "fig_conditions")


def wrap_name(name, width=34):
    """Wraps a long food name onto at most two lines, so similar foods stay distinguishable
    (e.g. two Goldfish crackers differ only in their last words: "Cheddar" vs. "Explosive Pizza")"""
    import re
    import textwrap
    name = re.sub(r"\s*\([^)]*\)", "", name).strip(" ,")    # drop "(Alaska Native)", "(includes apple, ...)"
    lines = textwrap.wrap(name, width)
    if len(lines) > 2:
        lines = [lines[0], textwrap.shorten(" ".join(lines[1:]), width, placeholder="...")]
    return "\n".join(lines)


def case_study():
    """One regular user (high-calorie goal, 1,500 mg/day) on SR Legacy: low-sodium preset, soft penalty, hard filter"""
    os.environ["DATASET"] = "sr_legacy"
    sys.path.insert(0, str(ROOT / "src"))
    from evaluate import make_profiles, recommend, scaled_table, SODIUM_COLUMN
    from user_profiles import add_low_sodium
    profile = dict(make_profiles())["random33_1500"]
    cap = profile["sodium_limit"] / 3
    runs = [("Low-sodium preset", recommend(add_low_sodium(scaled_table, profile, 0.10, 3.0), 10, hard=False)),
            ("Soft penalty, $\\lambda=0.02$", recommend(profile, 10, hard=False, sodium_penalty=0.02)),
            ("Hard filter", recommend(profile, 10))]
    fig, axs = plt.subplots(1, 3, figsize=(WIDE, 3.1), sharex=True)
    for ax, (title, result) in zip(axs, runs):
        sodium = result[SODIUM_COLUMN].to_numpy()[::-1]
        names = [wrap_name(d) for d in result["description"]][::-1]
        ax.barh(range(len(sodium)), sodium, color=[OVER if v > cap else SAFE for v in sodium], height=0.7, zorder=3)
        ax.set_yticks(range(len(sodium)), names, fontsize=5.8, linespacing=0.95)
        ax.tick_params(axis="y", labelcolor="black")
        ax.axvline(cap, color=REF, ls="--", lw=0.9, zorder=4)
        ax.text(cap + 15, len(sodium) - 0.35, f"{cap:.0f} mg cap", fontsize=6)
        ax.set_ylim(-0.6, len(sodium) + 0.2)
        ax.set_xlim(0, 1000)
        n_over = int((sodium > cap).sum())
        ax.set_title(f"{title}\n{n_over} of 10 over the cap", loc="left", fontsize=7.5)
        ax.set_xlabel("Sodium (mg/100 g)")
        grid(ax, "x")
    fig.tight_layout(pad=0.4)
    save(fig, "fig_case_study")


if __name__ == "__main__":
    motivation()
    soft_sweep()
    fidelity_change()
    k_check()
    conditions()
    case_study()
