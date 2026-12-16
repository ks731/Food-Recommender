import numpy as np
import time
import pandas as pd
from ranking import recommend, rank_by_similarity, scaled_table, make_profile, PRESETS
from user_profiles import add_low_sodium, add_kidney, add_diabetes
from scipy.spatial.distance import pdist
from ranking import SODIUM_COLUMN
from constraints import (selected_table, sodium_cap_per_100g, portion_grams, load_serving_grams,
                         kidney_table, KIDNEY_CAPS, diabetes_table, DIABETES_CAPS)
from pathlib import Path

from dataset import PROJECT_ROOT, RESULTS_DIR   # results/ or results/combined/ (see dataset.py)

TIERS = [1500, 2300]

def make_profiles(n_random=95, seed=42):
    """Returns a list of (name, profile): every preset at both tiers, plus random profiles at both tiers"""
    rng = np.random.default_rng(seed)
    nutrients = [n for n in scaled_table.columns if n != "Sodium, Na"]
    profiles = []
    for name, targets in PRESETS.items():
        for tier in TIERS:
            profiles.append((f"{name}_{tier}", make_profile(scaled_table, targets, tier)))
    for i in range(n_random):
        k = rng.integers(1, 3)
        chosen = rng.choice(nutrients, size=k, replace=False)
        targets = {n: float(rng.uniform(0.05, 0.95)) for n in chosen}
        for tier in TIERS:
            profiles.append((f"random{i}_{tier}", make_profile(scaled_table, targets, tier)))
    return profiles

def make_salty_profiles(n=100, seed=42):
    """Returns a stress-test list of (name, profile): users whose goals lead to salty foods.
    Each profile copies a real food over the cap: its 2 most distinctive nutrients (not sodium)
    at that food's percentiles, clamped to 5-95%. Report separately from make_profiles."""
    rng = np.random.default_rng(seed)
    nutrients = scaled_table.columns.drop(SODIUM_COLUMN)
    pct = scaled_table[nutrients].rank(pct=True)
    sodium = selected_table[SODIUM_COLUMN]
    profiles = []
    for tier in TIERS:
        salty = sodium[sodium > tier / 3].index
        anchors = rng.choice(salty, size=n, replace=False)
        for i, anchor in enumerate(anchors):
            top2 = scaled_table.loc[anchor, nutrients].abs().sort_values(ascending=False).index[:2]
            targets = {nut: float(min(max(pct.loc[anchor, nut], 0.05), 0.95)) for nut in top2}
            profiles.append((f"salty{i}_{tier}", make_profile(scaled_table, targets, tier)))
    return profiles

def violation_rate(result, daily_limit, beta=1/3, grams=100):
    """Returns the fraction of recommended foods whose sodium in a `grams` portion is over the cap"""
    if len(result) == 0:
        return np.nan
    cap = sodium_cap_per_100g(daily_limit, beta, portion_grams(result.index, grams))
    return (result[SODIUM_COLUMN] > cap).mean()

def fidelity(result):
    """Returns the mean cosine similarity between the profile and the recommended foods"""
    if len(result) == 0:
        return np.nan
    return result["scores"].mean()

def diversity(result):
    """Returns the mean pairwise nutrient distance between the recommended foods"""
    if len(result) < 2:
        return np.nan
    vectors = scaled_table.loc[result.index]
    return pdist(vectors).mean()

def jaccard(result_a, result_b):
    """Returns how much two lists overlap: shared foods / all foods"""
    a, b = set(result_a.index), set(result_b.index)
    if not a | b:
        return np.nan
    return len(a & b) / len(a | b)

def evaluate_profile(name, profile, top_n=10,labels=None):
    """Runs one profile with and without the sodium filter and returns its metrics"""
    limit = profile["sodium_limit"]
    start = time.perf_counter()
    hard = recommend(profile, top_n, labels=labels)
    seconds = time.perf_counter() - start
    free = recommend(dict(profile, sodium_limit=float("inf")), top_n, labels=labels)
    return {
        "profile": name,
        "tier": limit,
        "n_hard": len(hard),
        "clusters_used": hard["cluster"].nunique(),
        "vr_hard": violation_rate(hard, limit, grams=profile.get("grams", 100)),
        "vr_free": violation_rate(free, limit, grams=profile.get("grams", 100)),
        "sodium_hard": hard[SODIUM_COLUMN].mean(),
        "sodium_free": free[SODIUM_COLUMN].mean(),
        "fidelity_hard": fidelity(hard),
        "fidelity_free": fidelity(free),
        "diversity_hard": diversity(hard),
        "diversity_free": diversity(free),
        "jaccard": jaccard(hard, free),
        "seconds": seconds,
    }

def run_evaluation(profiles, top_n=10,labels=None):
    """Evaluates every profile and returns one row per profile"""
    rows = [evaluate_profile(name, p, top_n,labels) for name, p in profiles]
    return pd.DataFrame(rows).set_index("profile")

PENALTIES = [0, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0]

def metrics_row(name, limit, result, hard, **setting):
    """Returns one result row: the run's setting plus its metrics compared to the hard filter"""
    return {
        "profile": name,
        "tier": limit,
        **setting,
        "vr": violation_rate(result, limit),
        "violated": violation_rate(result, limit) > 0,
        "sodium": result[SODIUM_COLUMN].mean(),
        "fidelity": fidelity(result),
        "diversity": diversity(result),
        "jaccard_vs_hard": jaccard(result, hard),
    }

def evaluate_soft(profiles, penalties=PENALTIES, top_n=10):
    """Runs every profile with the hard filter and with the soft penalty at each strength.
    Returns one row per (profile, method); the hard filter's rows have penalty NaN."""
    rows = []
    for name, profile in profiles:
        limit = profile["sodium_limit"]
        hard = recommend(profile, top_n)
        rows.append(metrics_row(name, limit, hard, hard, method="hard", penalty=np.nan))
        for lam in penalties:
            soft = recommend(profile, top_n, hard=False, sodium_penalty=lam)
            rows.append(metrics_row(name, limit, soft, hard, method="soft", penalty=lam))
    return pd.DataFrame(rows)

# Sarker & Tanjim's low-sodium preset: sodium as one more target (percentile, weight)
LOW_SODIUM_SETTINGS = [(0.05, 1.0), (0.05, 3.0), (0.10, 1.0), (0.10, 3.0), (0.25, 1.0), (0.25, 3.0)]

def evaluate_low_sodium(profiles, settings=LOW_SODIUM_SETTINGS, top_n=10):
    """Runs every profile three ways: no sodium handling, Sarker & Tanjim's low-sodium
    preference at each (percentile, weight), and the hard filter"""
    rows = []
    for name, profile in profiles:
        limit = profile["sodium_limit"]
        hard = recommend(profile, top_n)
        free = recommend(profile, top_n, hard=False)
        rows.append(metrics_row(name, limit, free, hard, method="none", sodium_pct=np.nan, sodium_weight=np.nan))
        for pct, weight in settings:
            pref = recommend(add_low_sodium(scaled_table, profile, pct, weight), top_n, hard=False)
            # Score against the user's original goal, not the sodium-adjusted one, so fidelity is comparable
            pref["scores"] = rank_by_similarity(scaled_table.loc[pref.index], profile["u"], len(pref))
            rows.append(metrics_row(name, limit, pref, hard, method="low_sodium_pref", sodium_pct=pct, sodium_weight=weight))
        rows.append(metrics_row(name, limit, hard, hard, method="hard", sodium_pct=np.nan, sodium_weight=np.nan))
    return pd.DataFrame(rows)

def summarize_low_sodium(results):
    """Averages the low-sodium comparison per tier, method and setting"""
    keys = ["tier", "method", "sodium_pct", "sodium_weight"]
    grouped = results.groupby(keys, dropna=False, sort=False)
    summary = grouped[["vr", "sodium", "fidelity", "diversity", "jaccard_vs_hard"]].mean()
    summary["violating_profiles"] = grouped["violated"].sum()
    summary["profiles"] = grouped.size()
    return summary

def summarize_soft(results):
    """Averages the soft sweep per tier, method and penalty"""
    keys = ["tier", "method", "penalty"]
    grouped = results.groupby(keys, dropna=False)
    summary = grouped[["vr", "sodium", "fidelity", "diversity", "jaccard_vs_hard"]].mean()
    summary["violating_profiles"] = grouped["violated"].sum()
    summary["profiles"] = grouped.size()
    return summary

def summarize(results):
    """Averages every metric per tier and counts the cases that matter"""
    results = results.copy()
    results["fidelity_change_pct"] = 100 * (results["fidelity_hard"] - results["fidelity_free"]) / results["fidelity_free"]
    by_tier = results.groupby("tier")
    summary = by_tier.mean(numeric_only=True)
    summary["profiles"] = by_tier.size()
    summary["free_violating_profiles"] = by_tier["vr_free"].apply(lambda s: (s > 0).sum())
    summary["filled_profiles"] = by_tier["clusters_used"].apply(lambda s: (s > 1).sum())
    summary["worst_fidelity_change_pct"] = by_tier["fidelity_change_pct"].min()
    return summary

def compare_serving(profiles, serving_grams, top_n=10):
    """Runs every profile twice: filtered per 100 g (the old way) and per typical serving.
    Both lists are checked against the cap per serving, so we see what the old filter let through"""
    rows = []
    for name, profile in profiles:
        limit = profile["sodium_limit"]
        per_100g = recommend(dict(profile, grams=100), top_n)
        per_serving = recommend(dict(profile, grams=serving_grams), top_n)
        rows.append({
            "profile": name,
            "tier": limit,
            "n_per_serving": len(per_serving),
            "vr_100g_per_serving": violation_rate(per_100g, limit, grams=serving_grams),
            "vr_serving_per_serving": violation_rate(per_serving, limit, grams=serving_grams),
            "fidelity_100g": fidelity(per_100g),
            "fidelity_serving": fidelity(per_serving),
            "jaccard": jaccard(per_100g, per_serving),
            "clusters_used": per_serving["cluster"].nunique(),
        })
    return pd.DataFrame(rows).set_index("profile")

def summarize_serving(results):
    """Averages the per-serving comparison per tier and counts the profiles that changed"""
    by_tier = results.groupby("tier")
    summary = by_tier.mean(numeric_only=True)
    summary["profiles"] = by_tier.size()
    summary["profiles_100g_violating"] = by_tier["vr_100g_per_serving"].apply(lambda s: (s > 0).sum())
    summary["profiles_changed"] = by_tier["jaccard"].apply(lambda s: (s < 1).sum())
    return summary

def kidney_violation_rate(result, caps=KIDNEY_CAPS, grams=100):
    """Returns the fraction of recommended foods over at least one kidney cap in a `grams` portion.
    A food with no value for a capped nutrient counts as over"""
    if len(result) == 0:
        return np.nan
    g = portion_grams(result.index, grams)
    amounts = kidney_table.loc[result.index, list(caps)].mul(g / 100, axis=0)
    return (~amounts.le(pd.Series(caps)).all(axis=1)).mean()

def kidney_violation_split(result, caps=KIDNEY_CAPS, grams=100):
    """Splits kidney_violation_rate in two: (share over a cap, share with an unknown value, e.g. no phosphorus
    in USDA). A missing value never counts as over. The two add up to kidney_violation_rate"""
    if len(result) == 0:
        return np.nan, np.nan
    g = portion_grams(result.index, grams)
    amounts = kidney_table.loc[result.index, list(caps)].mul(g / 100, axis=0)
    over = amounts.gt(pd.Series(caps)).any(axis=1)
    unknown = amounts.isna().any(axis=1) & ~over
    return over.mean(), unknown.mean()

def compare_kidney(profiles, top_n=10):
    """Runs every profile twice: hypertension only (DASH sodium) and with the kidney caps on.
    Both lists are checked against the kidney caps, so we see what the DASH-only list would let through"""
    rows = []
    for name, profile in profiles:
        dash = recommend(profile, top_n)
        ckd = recommend(add_kidney(profile), top_n)
        over_dash, unknown_dash = kidney_violation_split(dash)
        rows.append({
            "profile": name,
            "tier": profile["sodium_limit"],
            "n_ckd": len(ckd),
            "kidney_vr_dash": kidney_violation_rate(dash),
            "kidney_over_dash": over_dash,
            "kidney_unknown_dash": unknown_dash,
            "kidney_vr_ckd": kidney_violation_rate(ckd),
            "fidelity_dash": fidelity(dash),
            "fidelity_ckd": fidelity(ckd),
            "jaccard": jaccard(dash, ckd),
            "clusters_used_dash": dash["cluster"].nunique(),
            "clusters_used_ckd": ckd["cluster"].nunique(),
        })
    return pd.DataFrame(rows).set_index("profile")

def summarize_kidney(results):
    """Averages the kidney comparison per tier and counts the profiles that matter"""
    results = results.copy()
    results["fidelity_change_pct"] = 100 * (results["fidelity_ckd"] - results["fidelity_dash"]) / results["fidelity_dash"]
    by_tier = results.groupby("tier")
    summary = by_tier.mean(numeric_only=True)
    summary["profiles"] = by_tier.size()
    summary["dash_violating_kidney"] = by_tier["kidney_vr_dash"].apply(lambda s: (s > 0).sum())
    summary["dash_over_kidney"] = by_tier["kidney_over_dash"].apply(lambda s: (s > 0).sum())
    summary["dash_unknown_kidney"] = by_tier["kidney_unknown_dash"].apply(lambda s: (s > 0).sum())
    summary["ckd_short_lists"] = by_tier["n_ckd"].apply(lambda s: (s < 10).sum())
    summary["ckd_filled"] = by_tier["clusters_used_ckd"].apply(lambda s: (s > 1).sum())
    summary["worst_fidelity_change_pct"] = by_tier["fidelity_change_pct"].min()
    return summary

def diabetes_violation_rate(result, caps=DIABETES_CAPS, grams=100):
    """Returns the fraction of recommended foods over the carb or sugar cap in a `grams` portion.
    A food with no sugar value counts as over"""
    if len(result) == 0:
        return np.nan
    g = portion_grams(result.index, grams)
    amounts = diabetes_table.loc[result.index, list(caps)].mul(g / 100, axis=0)
    return (~amounts.le(pd.Series(caps)).all(axis=1)).mean()

def diabetes_violation_split(result, caps=DIABETES_CAPS, grams=100):
    """Splits diabetes_violation_rate in two: (share over a cap, share with unknown sugar).
    A missing value never counts as over. The two add up to diabetes_violation_rate"""
    if len(result) == 0:
        return np.nan, np.nan
    g = portion_grams(result.index, grams)
    amounts = diabetes_table.loc[result.index, list(caps)].mul(g / 100, axis=0)
    over = amounts.gt(pd.Series(caps)).any(axis=1)
    unknown = amounts.isna().any(axis=1) & ~over
    return over.mean(), unknown.mean()

def compare_diabetes(profiles, top_n=10):
    """Runs every profile twice: hypertension only (DASH sodium) and with the diabetes caps on.
    Both lists are checked against the diabetes caps, so we see what the DASH-only list would let through"""
    rows = []
    for name, profile in profiles:
        dash = recommend(profile, top_n)
        diab = recommend(add_diabetes(profile), top_n)
        over_dash, unknown_dash = diabetes_violation_split(dash)
        rows.append({
            "profile": name,
            "tier": profile["sodium_limit"],
            "n_diab": len(diab),
            "diabetes_vr_dash": diabetes_violation_rate(dash),
            "diabetes_over_dash": over_dash,
            "diabetes_unknown_dash": unknown_dash,
            "diabetes_vr_diab": diabetes_violation_rate(diab),
            "fidelity_dash": fidelity(dash),
            "fidelity_diab": fidelity(diab),
            "jaccard": jaccard(dash, diab),
            "clusters_used_dash": dash["cluster"].nunique(),
            "clusters_used_diab": diab["cluster"].nunique(),
        })
    return pd.DataFrame(rows).set_index("profile")

def summarize_diabetes(results):
    """Averages the diabetes comparison per tier and counts the profiles that matter"""
    results = results.copy()
    results["fidelity_change_pct"] = 100 * (results["fidelity_diab"] - results["fidelity_dash"]) / results["fidelity_dash"]
    by_tier = results.groupby("tier")
    summary = by_tier.mean(numeric_only=True)
    summary["profiles"] = by_tier.size()
    summary["dash_violating_diabetes"] = by_tier["diabetes_vr_dash"].apply(lambda s: (s > 0).sum())
    summary["dash_over_diabetes"] = by_tier["diabetes_over_dash"].apply(lambda s: (s > 0).sum())
    summary["dash_unknown_diabetes"] = by_tier["diabetes_unknown_dash"].apply(lambda s: (s > 0).sum())
    summary["diab_short_lists"] = by_tier["n_diab"].apply(lambda s: (s < 10).sum())
    summary["diab_filled"] = by_tier["clusters_used_diab"].apply(lambda s: (s > 1).sum())
    summary["worst_fidelity_change_pct"] = by_tier["fidelity_change_pct"].min()
    return summary

if __name__ == "__main__":
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    results = run_evaluation(make_profiles())
    results.to_csv(RESULTS_DIR / "evaluation_results.csv")
    summary = summarize(results)
    summary.to_csv(RESULTS_DIR / "evaluation_summary.csv")
    print(summary.round(4).T)

    soft = evaluate_soft(make_profiles())
    soft.to_csv(RESULTS_DIR / "soft_penalty_results.csv", index=False)
    soft_summary = summarize_soft(soft)
    soft_summary.to_csv(RESULTS_DIR / "soft_penalty_summary.csv")
    print(soft_summary.round(4))

    low = evaluate_low_sodium(make_profiles())
    low.to_csv(RESULTS_DIR / "low_sodium_pref_results.csv", index=False)
    low_summary = summarize_low_sodium(low)
    low_summary.to_csv(RESULTS_DIR / "low_sodium_pref_summary.csv")
    print(low_summary.round(4))

    # Stress test: users modeled on salty foods (reported separately)
    salty = make_salty_profiles()

    salty_results = run_evaluation(salty)
    salty_results.to_csv(RESULTS_DIR / "salty_evaluation_results.csv")
    salty_summary = summarize(salty_results)
    salty_summary.to_csv(RESULTS_DIR / "salty_evaluation_summary.csv")
    print(salty_summary.round(4).T)

    salty_soft = evaluate_soft(salty)
    salty_soft.to_csv(RESULTS_DIR / "salty_soft_penalty_results.csv", index=False)
    salty_soft_summary = summarize_soft(salty_soft)
    salty_soft_summary.to_csv(RESULTS_DIR / "salty_soft_penalty_summary.csv")
    print(salty_soft_summary.round(4))

    salty_low = evaluate_low_sodium(salty)
    salty_low.to_csv(RESULTS_DIR / "salty_low_sodium_pref_results.csv", index=False)
    salty_low_summary = summarize_low_sodium(salty_low)
    salty_low_summary.to_csv(RESULTS_DIR / "salty_low_sodium_pref_summary.csv")
    print(salty_low_summary.round(4))

    # Per-serving filter: compare against the per-100 g filter on the same 200 profiles
    serving = load_serving_grams()
    serving_results = compare_serving(make_profiles(), serving)
    serving_results.to_csv(RESULTS_DIR / "serving_comparison_results.csv")
    serving_summary = summarize_serving(serving_results)
    serving_summary.to_csv(RESULTS_DIR / "serving_comparison_summary.csv")
    print(serving_summary.round(4).T)

    # Kidney (CKD stages 3-4) caps: same users, hypertension only vs. with the kidney caps on
    kidney_results = compare_kidney(make_profiles())
    kidney_results.to_csv(RESULTS_DIR / "kidney_comparison_results.csv")
    kidney_summary = summarize_kidney(kidney_results)
    kidney_summary.to_csv(RESULTS_DIR / "kidney_comparison_summary.csv")
    print(kidney_summary.round(4).T)

    salty_kidney = compare_kidney(salty)
    salty_kidney.to_csv(RESULTS_DIR / "salty_kidney_comparison_results.csv")
    salty_kidney_summary = summarize_kidney(salty_kidney)
    salty_kidney_summary.to_csv(RESULTS_DIR / "salty_kidney_comparison_summary.csv")
    print(salty_kidney_summary.round(4).T)

    # Diabetes caps (45 g carbs, 10 g sugar per meal): same users, hypertension only vs. with the caps on
    diabetes_results = compare_diabetes(make_profiles())
    diabetes_results.to_csv(RESULTS_DIR / "diabetes_comparison_results.csv")
    diabetes_summary = summarize_diabetes(diabetes_results)
    diabetes_summary.to_csv(RESULTS_DIR / "diabetes_comparison_summary.csv")
    print(diabetes_summary.round(4).T)

    salty_diabetes = compare_diabetes(salty)
    salty_diabetes.to_csv(RESULTS_DIR / "salty_diabetes_comparison_results.csv")
    salty_diabetes_summary = summarize_diabetes(salty_diabetes)
    salty_diabetes_summary.to_csv(RESULTS_DIR / "salty_diabetes_comparison_summary.csv")
    print(salty_diabetes_summary.round(4).T)
