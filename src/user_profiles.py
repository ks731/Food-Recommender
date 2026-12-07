import pandas as pd
import dataset

scaled_table = dataset.load_scaled()

def baseline_profile(df):
    """Returns a series of 23 nutrient columns' medians"""
    medians = df.median()
    return medians

def build_profile(df,targets):
    """Returns 23 target numbers"""
    profile = baseline_profile(df)
    for nutrient, pct in targets.items():
        profile[nutrient] = df[nutrient].quantile(pct)
    return profile

def build_weights(df,targets):
    """returns weights for profile"""
    weights = pd.Series(1.0,index=df.columns)
    nutrients = list(targets)
    weights[nutrients] = 3.0
    return weights

def make_profile(df, targets, sodium_limit, grams=100):
    """Returns profile with target vector, weights, sodium limit, and portion size in grams"""
    profile = {
        "u": build_profile(df,targets),
        "weights": build_weights(df,targets),
        "sodium_limit": sodium_limit,
        "grams": grams,
    }
    return profile

def add_low_sodium(df, profile, pct=0.10, weight=3.0):
    """Returns a copy of profile that also prefers low sodium: Sarker & Tanjim's soft
    approach, where sodium is just one more target (pct percentile, weight x)"""
    u = profile["u"].copy()
    weights = profile["weights"].copy()
    u["Sodium, Na"] = df["Sodium, Na"].quantile(pct)
    weights["Sodium, Na"] = weight
    return dict(profile, u=u, weights=weights)

def add_kidney(profile, nutrients=None):
    """Returns a copy of profile with the kidney (CKD stages 3-4) caps turned on.
    nutrients: which caps to use, e.g. ["Sodium, Na", "Phosphorus, P"]; None uses all of them.
    Profiles without this keep the hypertension-only (DASH sodium) behavior"""
    from constraints import KIDNEY_CAPS
    chosen = list(KIDNEY_CAPS) if nutrients is None else nutrients
    return dict(profile, condition="ckd", kidney_caps={n: KIDNEY_CAPS[n] for n in chosen})

def add_diabetes(profile, nutrients=None):
    """Returns a copy of profile with the diabetes caps (carbs, sugar per meal) turned on.
    nutrients: which caps to use; None uses all of them"""
    from constraints import DIABETES_CAPS
    chosen = list(DIABETES_CAPS) if nutrients is None else nutrients
    return dict(profile, diabetes_caps={n: DIABETES_CAPS[n] for n in chosen})

PRESETS = {
    "high_protein": {"Protein": 0.80, "Carbohydrate, by difference": 0.10},
    "low_carb": {"Carbohydrate, by difference": 0.10},
    "high_fiber": {"Fiber, total dietary": 0.80},
    "high_calcium": {"Calcium, Ca": 0.80},
    "low_calorie": {"Energy (KCAL)": 0.20},
}
