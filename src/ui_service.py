"""Logic behind the web UI (ui/server.py). Turns a profile choice (goal or custom slider targets,
sodium plan, portion size, list size) into plain dictionaries that the page can draw. It reuses the existing pipeline
(make_profile, recommend, ...) and has no web code, so it can be tested on its own.
"""
import pandas as pd
from pathlib import Path
import dataset
from ranking import (recommend, rank_by_similarity, pick_with_variety, clusters_by_distance, cluster_centroids,
                     cluster_labels, scaled_table, make_profile, food_descriptions, PRESETS)
from constraints import (selected_table, SODIUM_COLUMN, filter_by_sodium, load_serving_grams,
                         kidney_table, KIDNEY_CAPS, PHOSPHORUS_COLUMN,
                         diabetes_table, DIABETES_CAPS, CARB_COLUMN, SUGAR_COLUMN)

here = Path(__file__).resolve()
PROJECT_ROOT = here.parent.parent
DATA_RAW = PROJECT_ROOT / "data" / "raw"

BETA = 1 / 3                       # share of the daily limit one food may use (as in constraints.py)
PLANS = [                          # DASH sodium plans, in the order the page shows them
    {"limit": 2300, "name": "Standard"},
    {"limit": 1500, "name": "Lower sodium"},
]
TOP_N_CHOICES = (5, 10)
DEFAULT_GOAL, DEFAULT_LIMIT, DEFAULT_TOP_N = "high_protein", 1500, 5

# column in the nutrient table -> (short label, unit) for the target vector and the chips
NUTRIENT_DISPLAY = {
    "Energy (KCAL)": ("Calories", "kcal"),
    "Protein": ("Protein", "g"),
    "Carbohydrate, by difference": ("Carbs", "g"),
    "Fiber, total dietary": ("Fiber", "g"),
    "Calcium, Ca": ("Calcium", "mg"),
    SODIUM_COLUMN: ("Sodium", "mg"),
}
CHIP_COLUMNS = ["Energy (KCAL)", "Protein", "Carbohydrate, by difference", "Fiber, total dietary", "Calcium, Ca"]

# Nutrients a user can target with a slider: short id (safe in a URL) -> (column, label, unit).
# Sodium is left out on purpose: it is handled by the hard filter, not by preference
NUTRIENT_OPTIONS = {
    "kcal": ("Energy (KCAL)", "Calories", "kcal"),
    "protein": ("Protein", "Protein", "g"),
    "carbs": ("Carbohydrate, by difference", "Carbs", "g"),
    "fiber": ("Fiber, total dietary", "Fiber", "g"),
    "sugar": ("Sugars, Total", "Sugar", "g"),
    "fat": ("Total lipid (fat)", "Fat", "g"),
    "satfat": ("Fatty acids, total saturated", "Saturated fat", "g"),
    "calcium": ("Calcium, Ca", "Calcium", "mg"),
    "iron": ("Iron, Fe", "Iron", "mg"),
    "potassium": ("Potassium, K", "Potassium", "mg"),
    "magnesium": ("Magnesium, Mg", "Magnesium", "mg"),
    "vitc": ("Vitamin C, total ascorbic acid", "Vitamin C", "mg"),
    "vitd": ("Vitamin D (D2 + D3)", "Vitamin D", "\u00b5g"),
}
COLUMN_TO_ID = {column: key for key, (column, _, _) in NUTRIENT_OPTIONS.items()}
PCT_STEPS = list(range(5, 100, 5))         # slider stops: 5th ... 95th percentile
MAX_TARGETS = 5
PORTIONS = ("100g", "serving", "custom")   # per 100 g, each food's USDA serving, or one gram amount
MIN_GRAMS, MAX_GRAMS = 10, 1000

# Kidney (CKD stages 3-4) limits per meal the user can edit: id -> (column, label, unit, min, max).
# Defaults are the National Kidney Foundation values in constraints.KIDNEY_CAPS. Sodium is not here:
# the DASH sodium plan already sets it (the 1,500 mg plan gives the same 500 mg per meal as NKF)
KIDNEY_LIMITS = {
    "potassium": ("Potassium, K", "Potassium", "mg", 100, 2000),
    "phosphorus": (PHOSPHORUS_COLUMN, "Phosphorus", "mg", 50, 1000),
    "protein": ("Protein", "Protein", "g", 5, 60),
}

# Diabetes limits per meal the user can edit, same form as KIDNEY_LIMITS. Defaults are constraints.DIABETES_CAPS
# (45 g carbohydrate, the low end of the carb-counting range; 10 g total sugars, standing in for an added-sugar
# limit because USDA has no added-sugar value). A food with no sugar value is treated as unsafe, like the filter
DIABETES_LIMITS = {
    "carbs": (CARB_COLUMN, "Carbs", "g", 5, 150),
    "sugar": (SUGAR_COLUMN, "Sugar", "g", 1, 60),
}
CONDITIONS = {   # name -> (editable limits, defaults, per-100 g table the filter reads)
    "kidney": (KIDNEY_LIMITS, KIDNEY_CAPS, kidney_table),
    "diabetes": (DIABETES_LIMITS, DIABETES_CAPS, diabetes_table),
}


def load_food_groups():
    """Returns a food group name per fdc_id (e.g. 'Poultry Products') from the raw USDA tables.
    Returns an empty series when food_category.csv or the category column is not in data/raw/"""
    if dataset.COMBINED:     # combine_data.py already joined both datasets' food groups
        return pd.read_csv(dataset.DATA_PROCESSED / "combined_foods.csv", index_col="fdc_id")["category"]
    try:
        food = pd.read_csv(DATA_RAW / "food.csv", usecols=["fdc_id", "food_category_id"], index_col="fdc_id")
        categories = pd.read_csv(DATA_RAW / "food_category.csv")
    except (FileNotFoundError, ValueError):
        return pd.Series(dtype=object)
    category_ids = pd.to_numeric(food["food_category_id"], errors="coerce")
    for key in ("id", "code"):                     # the id column is standard; code is a fallback
        if key in categories.columns and "description" in categories.columns:
            names = categories.set_index(key)["description"]
            groups = category_ids.map(names)
            if groups.notna().mean() > 0.5:
                return groups
    return pd.Series(dtype=object)

food_groups = load_food_groups()


def load_serving_labels():
    """Returns a readable serving per food (e.g. '1 cup', '1 medium'), from the same portion row
    that load_serving_grams() uses: the first listed portion with a gram weight"""
    units_path = DATA_RAW / "measure_unit.csv"
    units = pd.read_csv(units_path, index_col="id")["name"] if units_path.exists() else pd.Series(dtype=object)
    labels = []
    for path in dataset.portion_files():
        try:
            rows = pd.read_csv(path)
        except FileNotFoundError:
            continue
        rows = rows[rows["gram_weight"] > 0].sort_values(["fdc_id", "seq_num"]).drop_duplicates("fdc_id")
        for fdc_id, amount, unit, modifier, description in zip(
                rows["fdc_id"], rows["amount"], rows["measure_unit_id"], rows["modifier"], rows["portion_description"]):
            if isinstance(description, str) and description.strip():      # FNDDS: "1 cup"
                text = description.strip()
            else:                                                          # SR Legacy: amount + unit + modifier
                unit_name = units.get(unit, "")
                unit_name = "" if unit_name in ("undetermined", "") else unit_name
                parts = [("%g" % amount) if pd.notna(amount) else "1", unit_name,
                         modifier if isinstance(modifier, str) else ""]
                text = " ".join(p for p in parts if p)
            labels.append((fdc_id, text))
    return pd.Series(dict(labels), dtype=object)

ALCOHOL_CATEGORIES = ("Beer", "Wine", "Liquor and cocktails")   # FNDDS (WWEIA) drink groups
N_DRINKS = 3


def load_alcoholic_drinks():
    """Returns the ids of alcoholic drinks: SR Legacy names starting "Alcoholic beverage" (plus malt liquor and
    hard cider, which SR files under "Beverages"), and FNDDS foods in
    USDA's Beer / Wine / Liquor and cocktails groups. (Matching words like "wine" would also catch red wine
    vinegar and fruit cocktail.) The UI lists these on the side instead of as food"""
    names = food_descriptions["description"].str.lower()
    alcoholic = names.str.startswith("alcoholic beverage") | names.str.contains("malt liquor|hard cider|hard seltzer")
    if len(food_groups):
        alcoholic |= food_groups.reindex(names.index).isin(ALCOHOL_CATEGORIES)
    return names.index[alcoholic].intersection(selected_table.index)

alcoholic_drinks = load_alcoholic_drinks()

# ---- foods that aren't an everyday adult meal as listed (web UI only; the evaluation uses every food) ----
RAW_ANIMAL_GROUPS = ("Beef Products", "Lamb, Veal, and Game Products", "Poultry Products", "Pork Products",
                     "Finfish and Shellfish Products", "Sausages and Luncheon Meats", "Chicken, whole pieces",
                     "Fish", "Shellfish", "Ground beef", "Eggs and omelets")
UNCOOKED_GRAIN_GROUPS = ("Cereal Grains and Pasta", "Legumes and Legume Products", "Breakfast Cereals")
HIDDEN_GROUPS = ("Spices and Herbs", "Fats and Oils", "Butter and animal fats", "Margarine",
                 "Salad dressings and vegetable oils", "Sugars and honey", "Sugar substitutes")


def load_food_kinds():
    """Sorts the foods the UI treats specially. Returns {kind: ids}:
      later   raw meat/fish/poultry/eggs, uncooked grains and dry beans, and unprepared mixes, condensed soups and
              juice concentrates. Cooking or preparing changes the values per 100 g (cooked chicken has ~31 g
              protein per 100 g, raw ~22 g), and USDA usually lists the cooked/prepared food too, so these go to
              the back of the list and only show when nothing else fits
      baby    baby foods and infant/toddler formula: shown on the side, as an option
      hidden  spices, herbs, oils, fats, sugars, flours, starches and leavening: ingredients, not food"""
    names = food_descriptions["description"].reindex(selected_table.index).str.lower()
    groups = food_groups.reindex(selected_table.index).fillna("") if len(food_groups) else \
        pd.Series("", index=selected_table.index)
    raw = names.str.contains(r"\braw\b")
    egg = names.str.startswith("egg")
    raw_animal = raw & (groups.isin(RAW_ANIMAL_GROUPS) | (groups.eq("Dairy and Egg Products") & egg))
    uncooked_grain = (raw | names.str.contains(r", dry\b")) & groups.isin(UNCOOKED_GRAIN_GROUPS) & \
        ~names.str.contains("peanut|cooked|prepared")
    # "prepared", "made with milk", "made from dry mix", "diluted with water" all mean ready to eat
    # (\bdiluted does not match "undiluted")
    ready = names.str.contains(r"prepared|made with|made from|from dry mix|\bdiluted|reconstituted") & \
        ~names.str.contains("unprepared")
    unprepared = (names.str.contains("dry mix|unprepared|frozen concentrate") |
                  (names.str.contains("condensed") & names.str.contains("soup"))) & ~ready
    baby = groups.str.contains("baby|formula", case=False) | \
        names.str.contains("babyfood|baby food|infant formula|toddler formula|toddler drink")
    first_part = names.str.split(",").str[0].str.strip()
    hidden = groups.isin(HIDDEN_GROUPS) | first_part.str.contains(r"flour$|^cornstarch$|starch$") | \
        names.str.startswith("leavening agents")
    later = (raw_animal | uncooked_grain | unprepared) & ~baby & ~hidden
    index = selected_table.index
    return {"later": index[later.to_numpy()], "baby": index[(baby & ~hidden).to_numpy()],
            "hidden": index[hidden.to_numpy()]}

food_kinds = load_food_kinds()
# never in the main list: drinks and baby foods go on the side, ingredients are hidden
not_in_main = alcoholic_drinks.union(food_kinds["baby"]).union(food_kinds["hidden"])
N_BABY = 3

# How much the list trades goal match for foods that differ from each other (see ranking.pick_with_variety).
# Tuned on the presets: medium keeps ~99% of the match while replacing near-copies (e.g. 10 versions of
# chicken breast become chicken, turkey, venison, cod, veal ...); above 0.5 the match drops quickly
VARIETY = {"low": 0.0, "medium": 0.4, "high": 0.5}
DEFAULT_VARIETY = "medium"


def merge_preferred(preferred, fallback, n):
    """Returns up to n ids: every preferred id first, then fallback ids (not already used) to fill the list"""
    picked = list(preferred)[:n]
    for fdc_id in fallback:
        if len(picked) >= n:
            break
        if fdc_id not in picked:
            picked.append(fdc_id)
    return picked
serving_grams = load_serving_grams()
serving_labels = load_serving_labels()


def display_name(column):
    """Returns (label, unit) for a nutrient column"""
    if column in NUTRIENT_DISPLAY:
        return NUTRIENT_DISPLAY[column]
    return column.split(",")[0], ""


def goal_label(goal):
    """'high_protein' -> 'High protein'"""
    return goal.replace("_", " ").capitalize()


def sodium_cap(limit):
    """Returns the per-food sodium cap in mg per 100 g"""
    return limit * BETA


def goal_targets(goal):
    """Returns the targeted nutrients of a preset in real units, as the target-vector panel shows them.
    Percentiles are the same on the raw and scaled tables, so the raw quantile is the target value"""
    rows = []
    for nutrient, pct in PRESETS[goal].items():
        label, unit = display_name(nutrient)
        rows.append({"nutrient": nutrient, "label": label, "unit": unit,
                     "pct": int(round(pct * 100)), "weight": 3,
                     "value": float(selected_table[nutrient].quantile(pct))})
    return rows


def preset_sliders(goal):
    """Returns a preset as slider settings: {nutrient id: percentile 5-95}"""
    return {COLUMN_TO_ID[column]: int(round(pct * 100)) for column, pct in PRESETS[goal].items()}


def nutrient_options():
    """Returns every slider nutrient with its real value (per 100 g) at each slider stop,
    so the page can show '30 g protein' while the slider moves without asking the server"""
    rows = []
    for key, (column, label, unit) in NUTRIENT_OPTIONS.items():
        values = selected_table[column].quantile([p / 100 for p in PCT_STEPS])
        rows.append({"id": key, "label": label, "unit": unit,
                     "values": {str(p): float(v) for p, v in zip(PCT_STEPS, values)}})
    return rows


def limit_options(condition):
    """Returns a condition's editable limits with their defaults and allowed range"""
    limits, defaults, _ = CONDITIONS[condition]
    return [{"id": key, "label": label, "unit": unit, "default": defaults[column], "min": lo, "max": hi}
            for key, (column, label, unit, lo, hi) in limits.items()]


def kidney_options():
    """Returns the editable kidney limits with their NKF defaults and allowed range"""
    return limit_options("kidney")


def meta():
    """Returns what the page needs before any recommendation: data size, goals, plans, defaults"""
    n_nutrients = int(scaled_table.shape[1])
    goals = []
    for goal in PRESETS:
        goals.append({"id": goal, "label": goal_label(goal), "targets": goal_targets(goal),
                      "sliders": preset_sliders(goal), "other_nutrients": n_nutrients - len(PRESETS[goal])})
    source = "USDA SR Legacy + FNDDS" if dataset.COMBINED else "USDA SR Legacy"
    return {"title": "DASH Food Recommender", "source": source,
            "nutrient_options": nutrient_options(), "pct_steps": PCT_STEPS, "max_targets": MAX_TARGETS,
            "portions": list(PORTIONS), "grams_range": [MIN_GRAMS, MAX_GRAMS],
            "kidney_options": kidney_options(), "diabetes_options": limit_options("diabetes"), "variety_choices": list(VARIETY), "default_variety": DEFAULT_VARIETY,
            "foods": int(len(selected_table)), "nutrients": n_nutrients,
            "goals": goals, "plans": PLANS, "top_n_choices": list(TOP_N_CHOICES),
            "beta": BETA, "default": {"goal": DEFAULT_GOAL, "limit": DEFAULT_LIMIT, "top_n": DEFAULT_TOP_N}}


def validate(goal, limit, top_n):
    """Raises ValueError for choices the recommender does not offer"""
    if goal not in PRESETS:
        raise ValueError("Unknown goal: %s" % goal)
    if limit not in [plan["limit"] for plan in PLANS]:
        raise ValueError("Sodium limit must be one of %s" % [plan["limit"] for plan in PLANS])
    if top_n not in TOP_N_CHOICES:
        raise ValueError("top_n must be one of %s" % list(TOP_N_CHOICES))


def parse_targets(targets):
    """Checks custom slider targets {nutrient id: percentile} and returns {column: fraction}.
    Raises ValueError for unknown nutrients, percentiles off the slider, or too many/few targets"""
    if not targets:
        raise ValueError("Pick at least one nutrient target")
    if len(targets) > MAX_TARGETS:
        raise ValueError("Pick at most %d nutrient targets" % MAX_TARGETS)
    parsed = {}
    for key, pct in targets.items():
        if key not in NUTRIENT_OPTIONS:
            raise ValueError("Unknown nutrient: %s" % key)
        if pct not in PCT_STEPS:
            raise ValueError("Targets must be between 5 and 95 in steps of 5")
        parsed[NUTRIENT_OPTIONS[key][0]] = pct / 100
    return parsed


def parse_kidney(kidney):
    """Checks kidney limits {limit id: amount per meal} and returns {column: amount}, or None when off"""
    return parse_limits("kidney", kidney)


def parse_limits(condition, given):
    """Checks a condition's limits {limit id: amount per meal} and returns {column: amount}, or None when off"""
    if not given:
        return None
    limits = CONDITIONS[condition][0]
    caps = {}
    for key, value in given.items():
        if key not in limits:
            raise ValueError("Unknown %s limit: %s" % (condition, key))
        column, label, unit, lo, hi = limits[key]
        if not lo <= value <= hi:
            raise ValueError("%s limit must be between %g and %g %s" % (label, lo, hi, unit))
        caps[column] = float(value)
    return caps


def kidney_check(fdc_id, g, caps):
    """Returns each kidney limit for one food: amount in the portion (None if USDA has no value) and
    whether it is over. A missing value counts as over, like the filter"""
    return limit_check("kidney", fdc_id, g, caps)


def limit_check(condition, fdc_id, g, caps):
    """Returns each of a condition's limits for one food: amount in the portion (None if USDA has no value)
    and whether it is over. A missing value counts as over, like the filter"""
    limits, _, table = CONDITIONS[condition]
    rows = []
    for column, cap in caps.items():
        key = next(k for k, v in limits.items() if v[0] == column)
        per100 = table.loc[fdc_id, column]
        value = None if pd.isna(per100) else float(per100) * g / 100
        rows.append({"id": key, "label": limits[key][1], "unit": limits[key][2],
                     "value": value, "limit": cap, "over": value is None or value > cap})
    return rows


def passes(ids, caps, table, grams_each):
    """True for foods whose amount of every capped nutrient in their portion is at most its cap
    (a missing value fails, like the filters in constraints.py)"""
    if not caps:
        return pd.Series(True, index=ids)
    amounts = table.loc[ids, list(caps)].mul(grams_each / 100, axis=0)
    return amounts.le(pd.Series(caps)).all(axis=1)


def portion_setting(portion, grams):
    """Returns what recommend() gets as "grams": a number for every food, or each food's USDA serving"""
    if portion not in PORTIONS:
        raise ValueError("portion must be one of %s" % list(PORTIONS))
    if portion == "100g":
        return 100
    if portion == "serving":
        return serving_grams
    if not MIN_GRAMS <= grams <= MAX_GRAMS:
        raise ValueError("grams must be between %d and %d" % (MIN_GRAMS, MAX_GRAMS))
    return grams


def portion_of(fdc_id, grams):
    """Returns (grams, label) of the portion checked for one food"""
    if isinstance(grams, pd.Series):
        if fdc_id in grams.index:
            g = float(grams[fdc_id])
            return g, "%s (%s g)" % (serving_labels.get(fdc_id, "1 serving"), "%g" % round(g))
        return 100.0, "100 g (no USDA serving)"
    return float(grams), "%g g" % grams


def describe_foods(ids, scores, clusters, targeted, limit, grams=100, kidney_caps=None, diabetes_caps=None):
    later_set = set(food_kinds["later"])
    """Returns one dictionary per food (in the order given) with the numbers the page shows.
    Sodium and the nutrient chips are for the portion checked, not per 100 g"""
    cap = sodium_cap(limit)
    chip_columns = [c for c in targeted if c in selected_table.columns] + \
                   [c for c in CHIP_COLUMNS if c not in targeted]
    foods = []
    for rank, fdc_id in enumerate(ids, start=1):
        row = selected_table.loc[fdc_id]
        g, label = portion_of(fdc_id, grams)
        sodium = float(row[SODIUM_COLUMN]) * g / 100
        group = food_groups.get(fdc_id) if len(food_groups) else None
        kidney = kidney_check(fdc_id, g, kidney_caps) if kidney_caps else []
        diabetes = limit_check("diabetes", fdc_id, g, diabetes_caps) if diabetes_caps else []
        reasons = (["sodium"] if sodium > cap else []) + [k["label"].lower() for k in kidney + diabetes if k["over"]]
        foods.append({
            "rank": rank,
            "fdc_id": int(fdc_id),
            "name": str(food_descriptions.loc[fdc_id, "description"]),
            "group": None if group is None or pd.isna(group) else str(group),
            "cluster": int(clusters[fdc_id]),
            "match": float(scores[fdc_id]),
            "portion": label,
            "grams": g,
            "sodium": sodium,
            "over_cap": bool(sodium > cap),
            "kidney": kidney,
            "diabetes": diabetes,
            "reasons": reasons,
            "needs_prep": bool(fdc_id in later_set),
            "chips": [{"label": display_name(c)[0] if c in NUTRIENT_DISPLAY else NUTRIENT_OPTIONS[COLUMN_TO_ID[c]][1],
                       "unit": display_name(c)[1] if c in NUTRIENT_DISPLAY else NUTRIENT_OPTIONS[COLUMN_TO_ID[c]][2],
                       "value": float(row[c]) * g / 100, "targeted": c in targeted}
                      for c in chip_columns[:6]],
        })
    return foods


def run(goal=DEFAULT_GOAL, limit=DEFAULT_LIMIT, top_n=DEFAULT_TOP_N, targets=None, portion="100g", grams=100,
        kidney=None, variety=DEFAULT_VARIETY, diabetes=None):
    """Runs the recommender for one profile and returns everything the page shows:
    the profile, the four pipeline steps, the recommended foods, and the best foods the filter blocked.
    targets: custom slider settings {nutrient id: percentile}; None uses the preset `goal`.
    portion: "100g", "serving" (each food's USDA serving) or "custom" (`grams` for every food).
    kidney: kidney limits per meal {limit id: amount}, e.g. {"protein": 15}; None turns kidney mode off.
    diabetes: diabetes limits per meal, e.g. {"carbs": 45, "sugar": 10}; None turns diabetes mode off.
    variety: "low" (closest matches only), "medium" or "high" (fewer near-copies of the same food)"""
    if variety not in VARIETY:
        raise ValueError("variety must be one of %s" % list(VARIETY))
    diversity = VARIETY[variety]
    if targets is None:
        validate(goal, limit, top_n)
        target_columns, label = PRESETS[goal], goal_label(goal)
    else:
        validate(DEFAULT_GOAL, limit, top_n)
        target_columns, goal, label = parse_targets(targets), "custom", "Custom targets"
    portion_grams = portion_setting(portion, grams)
    kidney_caps = parse_kidney(kidney)
    diabetes_caps = parse_limits("diabetes", diabetes)
    targeted = set(target_columns)
    profile = make_profile(scaled_table, target_columns, limit, grams=portion_grams)
    if kidney_caps:
        profile["kidney_caps"] = kidney_caps
    if diabetes_caps:
        profile["diabetes_caps"] = diabetes_caps
    cap = sodium_cap(limit)

    # everyday foods first; raw / unprepared foods only fill in when there aren't enough others
    preferred = recommend(profile, top_n, exclude=not_in_main.union(food_kinds["later"]), diversity=diversity)
    if len(preferred) < top_n:
        fallback = recommend(profile, top_n, exclude=not_in_main, diversity=diversity)
        order = merge_preferred(preferred.index, fallback.index, top_n)
        result = pd.concat([preferred, fallback]).loc[lambda t: ~t.index.duplicated()].loc[order]
    else:
        result = preferred
    nearest = int(clusters_by_distance(cluster_centroids, profile)[0])
    members = cluster_labels[cluster_labels == nearest].index.difference(not_in_main).difference(food_kinds["later"])
    member_grams = pd.Series([portion_of(i, portion_grams)[0] for i in members], index=members)
    over = members[selected_table.loc[members, SODIUM_COLUMN] * member_grams / 100 > cap]
    # each filter is counted on the foods the earlier ones kept: sodium, then kidney, then diabetes
    passed = members.difference(over)
    ok = passes(passed, kidney_caps, kidney_table, member_grams[passed])
    over_kidney = passed[~ok.to_numpy()]
    passed = passed[ok.to_numpy()]
    ok = passes(passed, diabetes_caps, diabetes_table, member_grams[passed])
    over_diabetes = passed[~ok.to_numpy()]
    removed = over.union(over_kidney).union(over_diabetes)

    recommended = describe_foods(result.index, result["scores"], result["cluster"], targeted, limit,
                                 portion_grams, kidney_caps, diabetes_caps)

    blocked = []
    if len(removed):
        blocked_scores = rank_by_similarity(scaled_table.loc[removed], profile["u"], top_n)
        blocked = describe_foods(blocked_scores.index, blocked_scores, pd.Series(nearest, index=blocked_scores.index),
                                 targeted, limit, portion_grams, kidney_caps, diabetes_caps)

    def side_picks(ids, n):
        """The n foods among ids that best fit the goal and pass every limit (for the side sections)"""
        ids = ids.intersection(scaled_table.index)
        grams_each = pd.Series([portion_of(i, portion_grams)[0] for i in ids], index=ids)
        ok = selected_table.loc[ids, SODIUM_COLUMN] * grams_each / 100 <= cap
        ok &= passes(ids, kidney_caps, kidney_table, grams_each)
        ok &= passes(ids, diabetes_caps, diabetes_table, grams_each)
        safe = ids[ok.to_numpy()]
        if not len(safe):
            return []
        all_scores = rank_by_similarity(scaled_table.loc[safe], profile["u"], len(safe))
        order = pick_with_variety(scaled_table.loc[safe], all_scores, n, diversity)
        scores = all_scores.loc[order]
        return describe_foods(scores.index, scores, cluster_labels.loc[scores.index],
                              targeted, limit, portion_grams, kidney_caps, diabetes_caps)

    drinks = side_picks(alcoholic_drinks, N_DRINKS)        # alcoholic drinks: not food, shown on the side
    baby_foods = side_picks(food_kinds["baby"], N_BABY)     # an option some adults may use

    warnings = []
    protein_target = target_columns.get("Protein", 0.5)
    if kidney_caps and "Protein" in kidney_caps and protein_target >= 0.6:
        warnings.append("A high-protein goal conflicts with the kidney protein limit of %g g per meal, "
                        "so these foods match your goal less closely." % kidney_caps["Protein"])
    for column, word in [(CARB_COLUMN, "carb"), (SUGAR_COLUMN, "sugar")]:
        if diabetes_caps and column in diabetes_caps and target_columns.get(column, 0.5) >= 0.6:
            warnings.append("A high-%s goal conflicts with the diabetes %s limit of %g g per meal, "
                            "so these foods match your goal less closely." % (word, word, diabetes_caps[column]))

    target_rows = []
    for column, pct in target_columns.items():
        key = COLUMN_TO_ID.get(column)
        name, unit = (NUTRIENT_OPTIONS[key][1], NUTRIENT_OPTIONS[key][2]) if key else display_name(column)
        target_rows.append({"nutrient": column, "label": name, "unit": unit, "pct": int(round(pct * 100)),
                            "weight": 3, "value": float(selected_table[column].quantile(pct))})
    return {
        "profile": {"goal": goal, "label": label, "limit": limit, "cap": cap,
                    "portion": portion, "grams": grams if portion == "custom" else None,
                    "kidney": [{"id": next(k for k, v in KIDNEY_LIMITS.items() if v[0] == c), "limit": v}
                               for c, v in kidney_caps.items()] if kidney_caps else [],
                    "diabetes": [{"id": next(k for k, v in DIABETES_LIMITS.items() if v[0] == c), "limit": v}
                                 for c, v in diabetes_caps.items()] if diabetes_caps else [],
                    "warnings": warnings, "variety": variety,
                    "targets": target_rows, "other_nutrients": int(scaled_table.shape[1]) - len(target_columns)},
        "steps": {"nearest_cluster": nearest, "cluster_size": int(len(members)),
                  "removed": int(len(over)), "removed_kidney": int(len(over_kidney)),
                  "removed_diabetes": int(len(over_diabetes)), "top_n": top_n,
                  "clusters_used": int(result["cluster"].nunique()) if len(result) else 0},
        "foods": recommended,
        "blocked": blocked,
        "drinks": drinks,
        "baby_foods": baby_foods,
    }


def kept_count(limit):
    """Returns how many foods pass the sodium filter at this limit (used by tests and the page)"""
    return int(len(filter_by_sodium(selected_table, limit)))
