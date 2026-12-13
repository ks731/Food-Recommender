"""Makes the diabetes figures for the 12/14 progress report (1,500 mg tier, both datasets).
Run from the repo root:  python3 docs/slides/make_diabetes_figures.py
  diabetes_violation_split.png  DASH-only foods that fail the diabetes check: over a limit vs. sugar unknown
  diabetes_match_quality.png    average match-quality change with the diabetes limits: carb/sugar goal vs. other goals
Colors are ColorBrewer (colorblind safe): Oranges for the split, Dark2 orange + Greys for the goal groups.
"""
import os
import subprocess
import sys
from io import StringIO
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "docs" / "slides"
TIER = 1500
GROUPS = [  # (label, results folder, file prefix, dataset for the goal flags)
    ("SR Legacy\nnormal users", "results", "", "sr_legacy"),
    ("SR Legacy\nsalty users", "results", "salty_", "sr_legacy"),
    ("Combined\nnormal users", "results/combined", "", "combined"),
    ("Combined\nsalty users", "results/combined", "salty_", "combined"),
]
CARB_SUGAR = {"Carbohydrate, by difference", "Sugars, Total"}

OVER, UNKNOWN = "#e6550d", "#fdae6b"          # ColorBrewer Oranges (dark, light)
CS_GOAL, OTHER = "#d95f02", "#969696"         # ColorBrewer Dark2 orange, Greys
INK, INK2, GRID, AXIS = "#0b0b0b", "#52514e", "#e1e0d9", "#c3c2b7"
plt.rcParams.update({
    "font.family": ["Helvetica", "Arial", "DejaVu Sans"], "font.size": 12,
    "text.color": INK, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "axes.edgecolor": AXIS, "axes.spines.top": False, "axes.spines.right": False,
    "figure.facecolor": "white", "axes.facecolor": "white",
})


def load(folder, prefix):
    """One group's per-user diabetes results at the slide's tier"""
    r = pd.read_csv(ROOT / folder / f"{prefix}diabetes_comparison_results.csv", index_col="profile")
    return r[r["tier"] == TIER]


def goal_flags(dataset):
    """True for each user whose goals include carbs or sugar. The users depend on the dataset,
    which is picked when the modules load, so each dataset runs in its own Python process"""
    env = dict(os.environ, DATASET=dataset)
    out = subprocess.run([sys.executable, __file__, "--flags"], env=env, cwd=ROOT,
                         capture_output=True, text=True, check=True).stdout
    return pd.read_csv(StringIO(out), index_col="profile")["carb_sugar_goal"]


def print_flags():
    sys.path.insert(0, str(ROOT / "src"))
    from evaluate import make_profiles, make_salty_profiles
    rows = [(name, bool(CARB_SUGAR & set(p["weights"][p["weights"] == 3.0].index)))
            for name, p in make_profiles() + make_salty_profiles()]
    pd.DataFrame(rows, columns=["profile", "carb_sugar_goal"]).to_csv(sys.stdout, index=False)


def split_figure():
    over = [100 * load(f, p)["diabetes_over_dash"].mean() for _, f, p, _ in GROUPS]
    unknown = [100 * load(f, p)["diabetes_unknown_dash"].mean() for _, f, p, _ in GROUPS]
    with_filter = [100 * load(f, p)["diabetes_vr_diab"].max() for _, f, p, _ in GROUPS]
    print("over a limit %:", np.round(over, 1), "| sugar unknown %:", np.round(unknown, 1),
          "| with filter (max) %:", with_filter)

    fig, ax = plt.subplots(figsize=(10, 4.8))
    y = np.arange(len(GROUPS))[::-1]
    ax.barh(y, over, height=0.6, color=OVER, zorder=3, label="Over a limit")
    ax.barh(y, unknown, left=over, height=0.6, color=UNKNOWN, zorder=3, label="Sugar unknown")
    for yi, o, u in zip(y, over, unknown):
        if o >= 3 and u >= 3:   # both parts wide enough: label each inside
            ax.text(o / 2, yi, f"{o:.1f}%", ha="center", va="center", color="white", fontsize=11, fontweight="bold")
            ax.text(o + u / 2, yi, f"{u:.1f}%", ha="center", va="center", color=INK, fontsize=11)
        else:                    # a part is too thin for a label: put both at the end
            ax.text(o + u + 0.8, yi, f"{o:.1f}% over + {u:.1f}% unknown", va="center", fontsize=11, color=INK2)
    ax.set_yticks(y, [g[0] for g in GROUPS])
    ax.set_xlabel("Share of recommended foods that fail the diabetes check (sodium filter only)")
    ax.set_xlim(0, max(o + u for o, u in zip(over, unknown)) * 1.15)
    ax.xaxis.grid(True, color=GRID, linewidth=0.8, zorder=0)
    ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(decimals=0))
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), frameon=False, ncol=2)
    ax.text(1.0, 1.02, "With the diabetes filter: 0% in every group", transform=ax.transAxes,
            ha="right", fontsize=11, color=INK2)
    fig.savefig(OUT / "diabetes_violation_split.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def match_quality_figure():
    flags = {d: goal_flags(d) for d in ("sr_legacy", "combined")}
    cs, other, n_cs, n_other = [], [], [], []
    for _, folder, prefix, dataset in GROUPS:
        r = load(folder, prefix)
        change = 100 * (r["fidelity_diab"] - r["fidelity_dash"]) / r["fidelity_dash"]
        f = flags[dataset].reindex(r.index)
        cs.append(change[f].mean()); other.append(change[~f].mean())
        n_cs.append(int(f.sum())); n_other.append(int((~f).sum()))
    print("carb/sugar goal %:", np.round(cs, 1), n_cs, "| other goals %:", np.round(other, 1), n_other)

    fig, ax = plt.subplots(figsize=(10, 4.8))
    x = np.arange(len(GROUPS)); w = 0.36
    ax.bar(x - w / 2, cs, w, color=CS_GOAL, zorder=3, label="Goal includes carbs or sugar")
    ax.bar(x + w / 2, other, w, color=OTHER, zorder=3, label="Other goals")
    for xi, v in zip(x - w / 2, cs):
        ax.text(xi, v - 0.6, f"{v:.1f}%", ha="center", va="top", fontsize=11)
    for xi, v in zip(x + w / 2, other):
        ax.text(xi, v - 0.6, f"{v:.1f}%", ha="center", va="top", fontsize=11, color=INK2)
    ax.set_xticks(x, [g[0] for g in GROUPS])
    ax.axhline(0, color=AXIS, linewidth=1)
    ax.set_ylim(min(cs + other) * 1.25, 1)
    ax.set_ylabel("Average change in match quality")
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(decimals=0))
    ax.yaxis.grid(True, color=GRID, linewidth=0.8, zorder=0)
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), frameon=False, ncol=2)
    fig.savefig(OUT / "diabetes_match_quality.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    if "--flags" in sys.argv:
        print_flags()
    else:
        split_figure()
        match_quality_figure()
