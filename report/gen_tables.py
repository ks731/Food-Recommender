"""Writes the LaTeX tables and the numbers quoted in the report from the CSV files in results/.
Run from the repo root:  python3 docs/report/gen_tables.py
Writes docs/report/tables/*.tex and docs/report/tables/numbers.json"""
import sys, json, re
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import wilcoxon

ROOT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parents[2]
OUT = Path(__file__).parent / "tables"; OUT.mkdir(exist_ok=True)
D = {"SR": ROOT / "results", "CB": ROOT / "results" / "combined"}
rd = lambda ds, f: pd.read_csv(D[ds] / f)
T = (1500, 2300)
nums = {}

def fixminus(t):
    """Typeset minus signs as math minus"""
    return re.sub(r"(?<=[ &\[])-(?=\d)", "$-$", t)

def per_profile(ds, wl):
    r = rd(ds, "evaluation_results.csv" if wl == "reg" else "salty_evaluation_results.csv")
    r["rel"] = 100 * (r.fidelity_hard - r.fidelity_free) / r.fidelity_free
    return r

# ---- Table: main hard-filter results (both datasets, both workloads, both tiers)
cols = [(ds, wl, t) for ds in ("SR", "CB") for wl in ("reg", "salty") for t in T]
rows = {k: [] for k in ["users", "vr_free", "vr_hard", "mean", "worst", "gt10", "jac", "na", "div"]}
for ds, wl, t in cols:
    r = per_profile(ds, wl); r = r[r.tier == t]
    rows["users"].append(f"{int((r.vr_free > 0).sum())}")
    rows["vr_free"].append(f"{100*r.vr_free.mean():.1f}")
    rows["vr_hard"].append(f"{100*r.vr_hard.mean():.0f}")
    rows["mean"].append(f"{r.rel.mean():.2f}")
    rows["worst"].append(f"{r.rel.min():.1f}")
    rows["gt10"].append(f"{int((r.rel < -10).sum())}")
    rows["jac"].append(f"{r.jaccard.mean():.2f}")
    rows["na"].append(f"{r.sodium_hard.mean():.0f}/{r.sodium_free.mean():.0f}")
    rows["div"].append(f"{r.diversity_hard.mean():.2f}/{r.diversity_free.mean():.2f}")
lab = [("users", "Users with over-cap food, no filter"), ("vr_free", "Violation rate, no filter (\\%)"),
       ("vr_hard", "Violation rate, hard filter (\\%)"), ("mean", "Mean $\\Delta_{\\mathrm{fid}}$ (\\%)"),
       ("worst", "Worst $\\Delta_{\\mathrm{fid}}$ (\\%)"), ("gt10", "Users with $\\Delta_{\\mathrm{fid}}<-10\\%$"),
       ("jac", "Jaccard overlap with no filter"), ("na", "Mean Na, filter/none (mg/100 g)"), ("div", "Diversity, filter/none")]
s = "\\begin{tabular}{@{}l" + "r" * 8 + "@{}}\n\\toprule\n"
s += " & \\multicolumn{4}{c}{SR Legacy ($n=7{,}793$)} & \\multicolumn{4}{c}{SR + FNDDS ($n=11{,}499$)} \\\\\n\\cmidrule(lr){2-5}\\cmidrule(lr){6-9}\n"
s += " & \\multicolumn{2}{c}{Regular} & \\multicolumn{2}{c}{Salty} & \\multicolumn{2}{c}{Regular} & \\multicolumn{2}{c}{Salty} \\\\\n"
s += "\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}\\cmidrule(lr){6-7}\\cmidrule(lr){8-9}\n"
s += "Tier $L$ (mg/day) & " + " & ".join(["1,500", "2,300"] * 4) + " \\\\\n\\midrule\n"
for k, l in lab: s += l + " & " + " & ".join(rows[k]) + " \\\\\n"
s += "\\bottomrule\n\\end{tabular}\n"
(OUT / "main.tex").write_text(fixminus(s))

# ---- Table: significance tests of hard vs unfiltered fidelity
rng = np.random.default_rng(0)
s = "\\begin{tabular}{@{}llrrcr@{}}\n\\toprule\nData & Workload, $L$ & Changed & Mean $\\Delta_{\\mathrm{fid}}$ (\\%) & 95\\% CI & $p$ \\\\\n\\midrule\n"
for ds in ("SR", "CB"):
    for wl in ("reg", "salty"):
        for t in T:
            r = per_profile(ds, wl); r = r[r.tier == t]
            diff = (r.fidelity_hard - r.fidelity_free).values; rel = r.rel.values
            nz = int((np.abs(diff) > 1e-9).sum())
            p = wilcoxon(diff[np.abs(diff) > 1e-9]).pvalue if nz > 0 else float("nan")
            ci = np.percentile([rng.choice(rel, len(rel)).mean() for _ in range(10000)], [2.5, 97.5])
            ps = "--" if np.isnan(p) else (f"{p:.2f}" if p >= .01 else f"{p:.1e}".replace("e-0", "\\!\\times\\!10^{-").replace("e-", "\\!\\times\\!10^{-") + "}")
            if ps != "--" and p < .01: ps = "$" + ps + "$"
            s += f"{'SR' if ds=='SR' else 'SR+FNDDS'} & {'Regular' if wl=='reg' else 'Salty'}, {t:,} & {nz} & {rel.mean():.2f} & [{ci[0]:.2f}, {ci[1]:.2f}] & {ps} \\\\\n"
    s += "\\midrule\n" if ds == "SR" else ""
s += "\\bottomrule\n\\end{tabular}\n"
(OUT / "signif.tex").write_text(fixminus(s))

# ---- soft vs hard paired test on salty users
soft_rows = []
for ds in ("SR", "CB"):
    d = rd(ds, "salty_soft_penalty_results.csv")
    for t in T:
        h = d[(d.tier == t) & (d.method == "hard")].set_index("profile")
        for lam in (0.1, 0.2, 0.5):
            sft = d[(d.tier == t) & (d.method == "soft") & (d.penalty == lam)].set_index("profile").reindex(h.index)
            diff = h.fidelity - sft.fidelity
            soft_rows.append(dict(ds=ds, tier=t, lam=lam, gap=diff.mean(), p=wilcoxon(diff).pvalue, viol=int(sft.violated.sum())))
nums["soft_vs_hard"] = soft_rows

# ---- Tables: baselines on salty-goal users and on regular users
def baseline_table(prefix):
    t_ = "\\begin{tabular}{@{}l" + "rr" * 4 + "@{}}\n\\toprule\n"
    t_ += " & \\multicolumn{4}{c}{SR Legacy} & \\multicolumn{4}{c}{SR + FNDDS} \\\\\n\\cmidrule(lr){2-5}\\cmidrule(lr){6-9}\n"
    t_ += " & \\multicolumn{2}{c}{1,500} & \\multicolumn{2}{c}{2,300} & \\multicolumn{2}{c}{1,500} & \\multicolumn{2}{c}{2,300} \\\\\n"
    t_ += "\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}\\cmidrule(lr){6-7}\\cmidrule(lr){8-9}\nMethod & Users & Fid. & Users & Fid. & Users & Fid. & Users & Fid. \\\\\n\\midrule\n"
    def pick(ds, name):
        out = []
        low = rd(ds, prefix + "low_sodium_pref_summary.csv"); soft = rd(ds, prefix + "soft_penalty_summary.csv")
        for t in T:
            if name == "none": r = low[(low.tier == t) & (low.method == "none")].iloc[0]
            elif name == "low":
                c = low[(low.tier == t) & (low.method == "low_sodium_pref")].sort_values(["violating_profiles", "fidelity"], ascending=[True, False]); r = c.iloc[0]
            elif name == "hard": r = low[(low.tier == t) & (low.method == "hard")].iloc[0]
            else: r = soft[(soft.tier == t) & (soft.method == "soft") & (soft.penalty == name)].iloc[0]
            out += [f"{int(r.violating_profiles)}", f"{r.fidelity:.3f}"]
        return out
    lams = [0.05, 0.1, 0.5] if prefix == "" else [0.1, 0.2, 0.5]
    items = [("none", "No filter"), ("low", "Low-sodium pref. (best of 6)")] + [(l, f"Soft penalty, $\\lambda={l}$") for l in lams] + [("hard", "\\textbf{Hard filter}")]
    for name, label in items:
        v = pick("SR", name) + pick("CB", name)
        if name == "hard": v = [f"\\textbf{{{x}}}" for x in v]
        t_ += label + " & " + " & ".join(v) + " \\\\\n"
        if name == "low": t_ += "\\midrule\n"
    return t_ + "\\bottomrule\n\\end{tabular}\n"
(OUT / "baselines.tex").write_text(fixminus(baseline_table("salty_")))
(OUT / "baselines_reg.tex").write_text(fixminus(baseline_table("")))

# ---- Table: the users who lose the most fidelity (SR Legacy, salty, 1,500 mg/day)
w = per_profile("SR", "salty").sort_values("rel").head(4)
t_ = "\\begin{tabular}{@{}lrrrrrr@{}}\n\\toprule\nUser & VR free & Na free & Fid. free & Fid. hard & Jaccard & $\\Delta_{\\mathrm{fid}}$ (\\%) \\\\\n\\midrule\n"
for _, r in w.iterrows():
    t_ += f"{r.profile.replace('_', ', ').replace('salty', 'salty ')} & {r.vr_free:.1f} & {r.sodium_free:.0f} & {r.fidelity_free:.3f} & {r.fidelity_hard:.3f} & {r.jaccard:.2f} & {r.rel:.1f} \\\\\n"
t_ += "\\bottomrule\n\\end{tabular}\n"
(OUT / "worst.tex").write_text(fixminus(t_))

# ---- Table: k sensitivity (salty users)
s = "\\begin{tabular}{@{}llrrrrrr@{}}\n\\toprule\n & & \\multicolumn{3}{c}{1,500 mg/day} & \\multicolumn{3}{c}{2,300 mg/day} \\\\\n\\cmidrule(lr){3-5}\\cmidrule(lr){6-8}\nData & $k$ & Users & Mean & Worst & Users & Mean & Worst \\\\\n\\midrule\n"
for ds in ("SR", "CB"):
    e = rd(ds, "salty_evaluation_by_k.csv")
    for k in (8, 4):
        v = []
        for t in T:
            r = e[(e.k == k) & (e.tier == t)].iloc[0]
            v += [f"{int(r.free_violating_profiles)}", f"{r.fidelity_change_pct:.2f}", f"{r.worst_fidelity_change_pct:.1f}"]
        s += f"{'SR' if ds=='SR' else 'SR+FNDDS'} & {k} & " + " & ".join(v) + " \\\\\n"
    s += "\\midrule\n" if ds == "SR" else ""
s += "\\bottomrule\n\\end{tabular}\n"
(OUT / "ksens.tex").write_text(fixminus(s))

# ---- Table: per-serving filter (regular profiles)
s = "\\begin{tabular}{@{}l" + "r" * 4 + "@{}}\n\\toprule\n & \\multicolumn{2}{c}{SR Legacy} & \\multicolumn{2}{c}{SR + FNDDS} \\\\\n\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}\nTier $L$ (mg/day) & 1,500 & 2,300 & 1,500 & 2,300 \\\\\n\\midrule\n"
cells = {k: [] for k in ["usr", "v100", "vs", "f100", "fs", "jac"]}
for ds in ("SR", "CB"):
    r = rd(ds, "serving_comparison_results.csv")
    for t in T:
        x = r[r.tier == t]
        cells["usr"].append(f"{int((x.vr_100g_per_serving > 0).sum())}")
        cells["v100"].append(f"{100*x.vr_100g_per_serving.mean():.1f}")
        cells["vs"].append(f"{100*x.vr_serving_per_serving.mean():.0f}")
        cells["f100"].append(f"{x.fidelity_100g.mean():.4f}")
        cells["fs"].append(f"{x.fidelity_serving.mean():.4f}")
        cells["jac"].append(f"{x.jaccard.mean():.2f}")
for k, l in [("usr", "Users broken by per-100 g filter"), ("v100", "Violation rate, per-100 g filter (\\%)"),
             ("vs", "Violation rate, per-serving filter (\\%)"), ("f100", "Fidelity, per-100 g filter"),
             ("fs", "Fidelity, per-serving filter"), ("jac", "Jaccard between the two lists")]:
    s += l + " & " + " & ".join(cells[k]) + " \\\\\n"
s += "\\bottomrule\n\\end{tabular}\n"
(OUT / "serving.tex").write_text(fixminus(s))

# ---- Table: other conditions (kidney, diabetes), sodium-only list vs list with the added caps.
# "Over" = users whose sodium-only list has a food over an added cap. "Unk." = users whose list has no food
# over a cap but at least one food with no USDA value for a capped nutrient (the filter treats it as unsafe).
s = "\\begin{tabular}{@{}llrrrrrrrr@{}}\n\\toprule\n & & \\multicolumn{4}{c}{1,500 mg/day} & \\multicolumn{4}{c}{2,300 mg/day} \\\\\n"
s += "\\cmidrule(lr){3-6}\\cmidrule(lr){7-10}\nCondition, data & Workload & Over & Unk. & Mean & Worst & Over & Unk. & Mean & Worst \\\\\n\\midrule\n"
for cond, rf, sf, key in [("CKD", "kidney_comparison_summary.csv", "salty_kidney_comparison_summary.csv", "kidney"),
                          ("Diabetes", "diabetes_comparison_summary.csv", "salty_diabetes_comparison_summary.csv", "diabetes")]:
    for ds in ("SR", "CB"):
        for wl, f in [("Regular", rf), ("Salty", sf)]:
            r = rd(ds, f).set_index("tier"); v = []
            for t in T:
                total, over = int(r.loc[t, f"dash_violating_{key}"]), int(r.loc[t, f"dash_over_{key}"])
                v += [f"{over}", f"{total - over}", f"{r.loc[t, 'fidelity_change_pct']:.2f}",
                      f"{r.loc[t, 'worst_fidelity_change_pct']:.1f}"]
            s += f"{cond}, {'SR' if ds=='SR' else 'SR+FNDDS'} & {wl} & " + " & ".join(v) + " \\\\\n"
    s += "\\midrule\n" if cond == "CKD" else ""
s += "\\bottomrule\n\\end{tabular}\n"
(OUT / "conditions.tex").write_text(fixminus(s))


# ---- Table: full soft-penalty sweep, SR Legacy salty users, 1,500 mg/day
sw = rd("SR", "salty_soft_penalty_summary.csv"); sw = sw[sw.tier == 1500]
t_ = "\\begin{tabular}{@{}lrrrrrr@{}}\n\\toprule\nMethod & Users & VR (\\%) & Na (mg) & Fid. & Div. & Jacc. \\\\\n\\midrule\n"
for _, r in sw.iterrows():
    name = "\\textbf{Hard filter}" if r.method == "hard" else f"Soft, $\\lambda={r.penalty:g}$"
    t_ += f"{name} & {int(r.violating_profiles)} & {100*r.vr:.1f} & {r.sodium:.0f} & {r.fidelity:.3f} & {r.diversity:.2f} & {r.jaccard_vs_hard:.2f} \\\\\n"
    if r.method == "soft" and r.penalty == 1.0: pass
t_ += "\\bottomrule\n\\end{tabular}\n"
(OUT / "sweep.tex").write_text(fixminus(t_))

# ---- extra numbers quoted in the text
low = rd("SR", "low_sodium_pref_summary.csv")
nums["runtime_ms"] = {ds: float(rd(ds, "evaluation_results.csv").seconds.mean() * 1000) for ds in D}
for ds in D:
    sm = rd(ds, "soft_penalty_summary.csv"); sm = sm[sm.method == "soft"]
    nums[f"zero_lambda_regular_{ds}"] = {int(t): float(g[g.violating_profiles == 0].penalty.min()) if (g.violating_profiles == 0).any() else None for t, g in sm.groupby("tier")}
    ss = rd(ds, "salty_soft_penalty_summary.csv"); ss = ss[ss.method == "soft"]
    nums[f"zero_lambda_salty_{ds}"] = {int(t): float(g[g.violating_profiles == 0].penalty.min()) for t, g in ss.groupby("tier")}
json.dump(nums, open(OUT / "numbers.json", "w"), indent=1, default=float)
print(json.dumps(nums, indent=1, default=float))
