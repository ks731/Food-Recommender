"""Makes the figures about the combined SR Legacy + FNDDS food data.
Run from the repo root, after src/combine_data.py and DATASET=combined python3 src/evaluate.py:
    python3 docs/slides/make_combined_figures.py
Writes to docs/slides/combined/:
  combined_food_groups.png   which kinds of foods FNDDS adds, and how often users get them
  combined_example_user.png  one user's top 10, SR Legacy only vs. combined
  combined_results.png       the main results on both datasets
"""
import json
import os
import subprocess
import sys
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

os.environ["DATASET"] = "combined"          # this script is about the combined data
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from evaluate import make_profiles, recommend  # noqa: E402
from dataset import SLIDES_DIR as OUT, DATA_PROCESSED  # noqa: E402
OUT.mkdir(parents=True, exist_ok=True)

USER = "random35_1500"   # regular user whose combined top 10 is all FNDDS dishes
TIER = 1500
RESULTS, RESULTS_COMBINED = ROOT / "results", ROOT / "results" / "combined"

SR, FNDDS, GONE = "#c3c2b7", "#3b6fd0", "#d03b3b"
INK, INK2, GRID, AXIS = "#0b0b0b", "#52514e", "#e1e0d9", "#c3c2b7"
plt.rcParams.update({
    "font.family": ["Helvetica", "Arial", "DejaVu Sans"], "font.size": 12,
    "text.color": INK, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "axes.edgecolor": AXIS, "axes.spines.top": False, "axes.spines.right": False,
    "figure.facecolor": "white", "axes.facecolor": "white",
})
foods = pd.read_csv(DATA_PROCESSED / "combined_foods.csv", index_col="fdc_id")


def save(fig, name):
    fig.savefig(OUT / name, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("wrote", OUT / name)


def food_groups_figure():
    """Left: biggest food groups FNDDS adds. Right: how many FNDDS foods users get in their top 10"""
    fndds = foods[foods["source"] == "fndds"]
    top = fndds["category"].value_counts().head(12)[::-1]
    counts = []
    for name, p in make_profiles():
        if name.endswith(f"_{TIER}"):
            r = recommend(p, 10)
            counts.append(int((foods.loc[r.index, "source"] == "fndds").sum()))
    counts = pd.Series(counts)
    per_n = counts.value_counts().reindex(range(11), fill_value=0)

    fig, (a, b) = plt.subplots(1, 2, figsize=(16, 5.8), gridspec_kw={"width_ratios": [1.2, 1]})
    a.barh(range(len(top)), top.values, color=FNDDS, height=0.65, zorder=3)
    for i, v in enumerate(top.values):
        a.text(v + 3, i, str(v), va="center", fontsize=10)
    a.set_yticks(range(len(top)), top.index, fontsize=10)
    a.set_xlabel("FNDDS foods kept")
    a.xaxis.grid(True, color=GRID, linewidth=0.8, zorder=0)
    a.set_title(f"What FNDDS adds: {len(fndds):,} foods as people eat them\nbiggest food groups",
                loc="left", fontsize=13, fontweight="bold")

    b.bar(per_n.index, per_n.values, color=FNDDS, width=0.7, zorder=3)
    for k, v in per_n.items():
        if v:
            b.text(k, v + 0.8, str(v), ha="center", fontsize=10)
    b.set_xticks(range(11))
    b.set_xlabel("FNDDS foods in the user's top 10")
    b.set_ylabel("Users (of 100)")
    b.yaxis.grid(True, color=GRID, linewidth=0.8, zorder=0)
    b.set_title(f"Do users actually get them?\n{(counts > 0).sum()} of 100 users get at least one "
                f"(average {counts.mean():.1f} per list)", loc="left", fontsize=13, fontweight="bold")
    fig.suptitle(f"New foods from FNDDS  ({TIER:,} mg/day plan, hard sodium filter on)",
                 x=0.01, ha="left", fontsize=15, fontweight="bold")
    fig.tight_layout()
    save(fig, "combined_food_groups.png")


def sr_only_top10(user):
    """The user's top 10 on SR Legacy only, run in a separate process (the dataset is picked at import)"""
    code = ("import json; from evaluate import make_profiles, recommend; "
            f"r = recommend(dict(make_profiles())[{user!r}], 10); "
            "print(json.dumps({'description': r['description'].tolist(), 'scores': r['scores'].tolist()}))")
    out = subprocess.run([sys.executable, "-c", code], cwd=ROOT / "src", capture_output=True, text=True,
                         check=True, env=dict(os.environ, DATASET="sr_legacy"))
    return pd.DataFrame(json.loads(out.stdout.strip().splitlines()[-1]))


def example_user_figure():
    before = sr_only_top10(USER)
    after = recommend(dict(make_profiles())[USER], 10)
    after_src = foods.loc[after.index, "source"].tolist()
    fig, axes = plt.subplots(1, 2, figsize=(16, 5.8), sharex=True)
    panels = [("SR Legacy only (7,793 foods)", before["description"], before["scores"], [SR] * 10),
              ("Combined (11,499 foods)", after["description"], after["scores"],
               [FNDDS if s == "fndds" else SR for s in after_src])]
    for ax, (title, names, scores, colors) in zip(axes, panels):
        names = [d if len(d) <= 42 else d[:41] + "…" for d in names][::-1]
        ax.barh(range(10), list(scores)[::-1], color=colors[::-1], height=0.7, zorder=3)
        ax.set_yticks(range(10), names, fontsize=9)
        ax.set_xlim(0, 1)
        ax.xaxis.grid(True, color=GRID, linewidth=0.8, zorder=0)
        ax.set_xlabel("Match to the user's goal (cosine similarity)")
        ax.set_title(f"{title}\naverage match {np.mean(scores):.3f}", loc="left", fontsize=12, fontweight="bold")
    n_new = after_src.count("fndds")
    fig.suptitle(f"Same user, more foods  ({USER}, {TIER:,} mg/day plan): {n_new} of 10 are now real dishes (blue)",
                 x=0.01, ha="left", fontsize=14, fontweight="bold")
    fig.tight_layout()
    save(fig, "combined_example_user.png")


def results_figure():
    """Side by side: the headline numbers on SR Legacy only vs. combined"""
    def tier(path, col):
        return pd.read_csv(path, index_col=0).loc[TIER, col]
    metrics = [
        ("Unsafe foods with\nthe hard filter", "evaluation_summary.csv", "vr_hard", 100, "%"),
        ("Match to goal\n(fidelity)", "evaluation_summary.csv", "fidelity_hard", 1, ""),
        ("Worst user's loss from\nthe sodium filter", "evaluation_summary.csv", "worst_fidelity_change_pct", -1, "%"),
        ("Avg. cost of the\nkidney filter", "kidney_comparison_summary.csv", "fidelity_change_pct", -1, "%"),
    ]
    fig, axes = plt.subplots(1, len(metrics), figsize=(16, 4.8))
    for ax, (label, f, col, mult, unit) in zip(axes, metrics):
        vals = [tier(RESULTS / f, col) * mult, tier(RESULTS_COMBINED / f, col) * mult]
        if max(vals) == 0:      # nothing to draw: say it in words instead of an empty chart
            for i in (0, 1):
                ax.text(i, 0.5, "0%", ha="center", va="center", fontsize=28, fontweight="bold")
            ax.set_xlim(-0.6, 1.6)
            ax.set_ylim(0, 1)
            ax.set_yticks([])
            ax.spines["left"].set_visible(False)
            ax.set_xticks([0, 1], ["SR Legacy\nonly", "Combined"])
            ax.set_title(label, loc="left", fontsize=12, fontweight="bold")
            continue
        ax.bar([0, 1], vals, color=[SR, FNDDS], width=0.6, zorder=3)
        for i, v in enumerate(vals):
            ax.text(i, v + max(max(vals), 0.01) * 0.03, f"{v:.3f}" if unit == "" else f"{v:.1f}{unit}",
                    ha="center", fontsize=11)
        ax.set_xticks([0, 1], ["SR Legacy\nonly", "Combined"])
        ax.set_ylim(0, max(max(vals), 0.01) * 1.25 if unit else 1.05)
        ax.yaxis.grid(True, color=GRID, linewidth=0.8, zorder=0)
        ax.set_title(label, loc="left", fontsize=12, fontweight="bold")
    axes[2].set_ylabel("% lower match (smaller is better)")
    fig.suptitle(f"The results hold with more foods  (100 regular users, {TIER:,} mg/day plan)",
                 x=0.01, ha="left", fontsize=15, fontweight="bold")
    fig.tight_layout()
    save(fig, "combined_results.png")


if __name__ == "__main__":
    food_groups_figure()
    example_user_figure()
    results_figure()
