import json
import pytest
import pandas as pd
from ui_service import (meta, run, validate, goal_targets, kept_count, sodium_cap, PLANS, TOP_N_CHOICES, food_groups,
                        alcoholic_drinks, not_in_main, food_kinds, merge_preferred, VARIETY)
from ranking import recommend, cluster_labels, scaled_table, make_profile, food_descriptions, PRESETS
from constraints import selected_table, SODIUM_COLUMN

GOALS = list(PRESETS)
LIMITS = [plan["limit"] for plan in PLANS]


def test_meta_lists_every_preset_and_both_plans():
    info = meta()
    assert [g["id"] for g in info["goals"]] == GOALS
    assert [p["limit"] for p in info["plans"]] == [2300, 1500]
    assert info["foods"] == len(selected_table)
    assert info["nutrients"] == scaled_table.shape[1]


def test_meta_default_choice_is_valid():
    d = meta()["default"]
    validate(d["goal"], d["limit"], d["top_n"])


@pytest.mark.parametrize("goal", GOALS)
@pytest.mark.parametrize("limit", LIMITS)
@pytest.mark.parametrize("top_n", TOP_N_CHOICES)
def test_run_returns_full_lists_under_the_cap(goal, limit, top_n):
    data = run(goal, limit, top_n)
    assert len(data["foods"]) == top_n
    assert all(food["sodium"] <= sodium_cap(limit) for food in data["foods"])
    assert not any(food["over_cap"] for food in data["foods"])
    assert [food["rank"] for food in data["foods"]] == list(range(1, top_n + 1))


@pytest.mark.parametrize("goal", GOALS)
def test_run_matches_the_recommender(goal):
    data = run(goal, 1500, 10)
    expected = recommend(make_profile(scaled_table, PRESETS[goal], 1500), 10,
                         exclude=not_in_main.union(food_kinds["later"]), diversity=VARIETY["medium"])
    assert [food["fdc_id"] for food in data["foods"]] == list(expected.index)


@pytest.mark.parametrize("goal", GOALS)
@pytest.mark.parametrize("limit", LIMITS)
def test_step_numbers_add_up(goal, limit):
    data = run(goal, limit, 5)
    steps = data["steps"]
    # alcoholic drinks are listed on the side, so they don't count as candidate foods
    members = cluster_labels[cluster_labels == steps["nearest_cluster"]].index.difference(not_in_main) \
        .difference(food_kinds["later"])
    over = (selected_table.loc[members, SODIUM_COLUMN] > sodium_cap(limit)).sum()
    assert steps["cluster_size"] == len(members)
    assert steps["removed"] == over
    assert steps["removed"] == len(members) - len(members.intersection(selected_table[selected_table[SODIUM_COLUMN] <= sodium_cap(limit)].index))


@pytest.mark.parametrize("limit", LIMITS)
def test_kept_count_agrees_with_the_cap(limit):
    assert kept_count(limit) == int((selected_table[SODIUM_COLUMN] <= sodium_cap(limit)).sum())


@pytest.mark.parametrize("goal", GOALS)
def test_blocked_foods_are_over_the_cap_in_the_nearest_cluster_best_first(goal):
    data = run(goal, 1500, 5)
    cap = sodium_cap(1500)
    assert len(data["blocked"]) == min(5, data["steps"]["removed"])
    assert all(food["over_cap"] and food["sodium"] > cap for food in data["blocked"])
    assert all(food["cluster"] == data["steps"]["nearest_cluster"] for food in data["blocked"])
    matches = [food["match"] for food in data["blocked"]]
    assert matches == sorted(matches, reverse=True)


def test_blocked_and_recommended_foods_do_not_overlap():
    data = run("high_protein", 1500, 10)
    shown = {food["fdc_id"] for food in data["foods"]}
    assert not shown & {food["fdc_id"] for food in data["blocked"]}


@pytest.mark.parametrize("goal", GOALS)
def test_target_values_are_real_units_of_the_same_percentile(goal):
    for target in goal_targets(goal):
        column = target["nutrient"]
        scaled_value = scaled_table[column].quantile(target["pct"] / 100)
        mean, std = selected_table[column].mean(), selected_table[column].std(ddof=0)
        assert target["value"] == pytest.approx(scaled_value * std + mean, rel=1e-6, abs=1e-6)


def test_targeted_nutrients_are_flagged_on_the_chips():
    data = run("high_protein", 1500, 5)
    flagged = {chip["label"] for chip in data["foods"][0]["chips"] if chip["targeted"]}
    assert flagged == {"Protein", "Carbs"}


def test_result_can_be_sent_as_json():
    assert json.loads(json.dumps(run("low_carb", 2300, 10)))["profile"]["limit"] == 2300


def test_food_groups_are_a_series_even_when_the_category_file_is_missing():
    assert isinstance(food_groups, pd.Series)


@pytest.mark.parametrize("goal, limit, top_n", [("nope", 1500, 5), ("low_carb", 999, 5), ("low_carb", 1500, 7)])
def test_bad_choices_are_rejected(goal, limit, top_n):
    with pytest.raises(ValueError):
        run(goal, limit, top_n)


# ---- custom slider targets and portion sizes ----
from ui_service import NUTRIENT_OPTIONS, serving_grams, preset_sliders


def test_meta_offers_sliders_with_real_values():
    info = meta()
    ids = [o["id"] for o in info["nutrient_options"]]
    assert set(ids) == set(NUTRIENT_OPTIONS) and "sodium" not in ids
    protein = next(o for o in info["nutrient_options"] if o["id"] == "protein")
    values = [protein["values"][str(p)] for p in info["pct_steps"]]
    assert values == sorted(values)          # higher slider = more protein


@pytest.mark.parametrize("goal", GOALS)
def test_preset_sliders_give_the_same_list_as_the_preset(goal):
    assert run(goal, 1500, 10)["foods"] == run(limit=1500, top_n=10, targets=preset_sliders(goal))["foods"]


def test_custom_targets_are_used_and_flagged():
    data = run(limit=1500, top_n=5, targets={"protein": 80, "fiber": 70})
    assert data["profile"]["label"] == "Custom targets"
    assert {t["label"] for t in data["profile"]["targets"]} == {"Protein", "Fiber"}
    flagged = {c["label"] for c in data["foods"][0]["chips"] if c["targeted"]}
    assert flagged == {"Protein", "Fiber"}


@pytest.mark.parametrize("targets", [{}, {"sodium": 50}, {"protein": 83}, {"protein": 100},
                                     {k: 50 for k in list(NUTRIENT_OPTIONS)[:6]}])
def test_bad_targets_are_rejected(targets):
    with pytest.raises(ValueError):
        run(limit=1500, top_n=5, targets=targets)


@pytest.mark.parametrize("limit", LIMITS)
def test_per_serving_check_keeps_every_serving_under_the_cap(limit):
    data = run("high_protein", limit, 10, portion="serving")
    for food in data["foods"]:
        expected = serving_grams.get(food["fdc_id"], 100)
        assert food["grams"] == pytest.approx(expected)
        assert food["sodium"] <= sodium_cap(limit)
        assert food["sodium"] == pytest.approx(selected_table.loc[food["fdc_id"], SODIUM_COLUMN] * expected / 100)
    assert all(food["over_cap"] for food in data["blocked"])


def test_custom_grams_scale_sodium_and_chips():
    data = run("low_carb", 1500, 5, portion="custom", grams=250)
    food = data["foods"][0]
    assert food["portion"] == "250 g" and food["sodium"] <= sodium_cap(1500)
    protein = next(c for c in food["chips"] if c["label"] == "Protein")
    assert protein["value"] == pytest.approx(selected_table.loc[food["fdc_id"], "Protein"] * 2.5)


def test_bigger_portion_removes_more_foods():
    assert run("high_fiber", 1500, 5, portion="custom", grams=300)["steps"]["removed"] > \
           run("high_fiber", 1500, 5)["steps"]["removed"]


@pytest.mark.parametrize("portion, grams", [("cup", 100), ("custom", 5), ("custom", 5000)])
def test_bad_portions_are_rejected(portion, grams):
    with pytest.raises(ValueError):
        run("low_carb", 1500, 5, portion=portion, grams=grams)


# ---- kidney limits ----
from ui_service import KIDNEY_LIMITS
from constraints import kidney_table, KIDNEY_CAPS

NKF = {"potassium": 450, "phosphorus": 250, "protein": 15}


def portion_amount(food, column):
    return kidney_table.loc[food["fdc_id"], column] * food["grams"] / 100


def test_meta_offers_kidney_limits_with_nkf_defaults():
    options = {o["id"]: o for o in meta()["kidney_options"]}
    assert set(options) == set(KIDNEY_LIMITS)
    for key, (column, *_rest) in KIDNEY_LIMITS.items():
        assert options[key]["default"] == KIDNEY_CAPS[column]


@pytest.mark.parametrize("portion", ["100g", "serving", "custom"])
@pytest.mark.parametrize("goal", GOALS)
def test_kidney_foods_stay_under_every_limit(goal, portion):
    data = run(goal, 1500, 10, portion=portion, grams=200, kidney=NKF)
    assert len(data["foods"]) == 10
    for food in data["foods"]:
        assert food["sodium"] <= sodium_cap(1500) and not food["reasons"]
        for key, limit in NKF.items():
            assert portion_amount(food, KIDNEY_LIMITS[key][0]) <= limit
        assert {k["id"] for k in food["kidney"]} == set(NKF)


def test_kidney_off_gives_the_old_results():
    assert run("high_fiber", 1500, 10) == run("high_fiber", 1500, 10, kidney=None) == run("high_fiber", 1500, 10, kidney={})
    assert run("high_fiber", 1500, 10)["steps"]["removed_kidney"] == 0


def test_custom_kidney_limits_are_used():
    loose = run("low_calorie", 1500, 10, kidney={"protein": 40})
    strict = run("low_calorie", 1500, 10, kidney={"protein": 5})
    assert strict["steps"]["removed_kidney"] > loose["steps"]["removed_kidney"]
    assert all(portion_amount(f, "Protein") <= 5 for f in strict["foods"])
    assert [k["id"] for k in strict["foods"][0]["kidney"]] == ["protein"]


def test_blocked_foods_say_which_limit_they_broke():
    data = run("high_protein", 1500, 10, kidney=NKF)
    assert data["blocked"]
    for food in data["blocked"]:
        assert food["reasons"]
        for k in food["kidney"]:
            assert (k["label"].lower() in food["reasons"]) == k["over"]


def test_high_protein_with_kidney_protein_limit_warns():
    assert run("high_protein", 1500, 5, kidney=NKF)["profile"]["warnings"]
    assert not run("high_protein", 1500, 5)["profile"]["warnings"]
    assert not run("high_fiber", 1500, 5, kidney=NKF)["profile"]["warnings"]


@pytest.mark.parametrize("kidney", [{"salt": 100}, {"protein": 1}, {"potassium": 99999}])
def test_bad_kidney_limits_are_rejected(kidney):
    with pytest.raises(ValueError):
        run("low_carb", 1500, 5, kidney=kidney)


# ---- alcoholic drinks: on the side, never in the food lists ----
def test_alcoholic_drinks_are_found_without_false_matches():
    names = food_descriptions.loc[alcoholic_drinks, "description"].str.lower()
    assert len(alcoholic_drinks) >= 60
    assert not names.str.contains("vinegar|fruit cocktail|non-alcoholic|nonalcoholic|shrimp").any()
    assert names.str.contains("malt liquor").any() and names.str.contains("hard cider").any()


@pytest.mark.parametrize("kidney", [None, NKF])
@pytest.mark.parametrize("goal", GOALS)
def test_drinks_are_never_in_the_food_lists(goal, kidney):
    data = run(goal, 1500, 10, portion="serving", kidney=kidney)
    shown = {f["fdc_id"] for f in data["foods"] + data["blocked"]}
    assert not shown & set(alcoholic_drinks)


@pytest.mark.parametrize("kidney", [None, NKF])
def test_side_drinks_are_alcoholic_and_within_every_limit(kidney):
    data = run("low_carb", 1500, 5, portion="serving", kidney=kidney, variety="low")
    assert 0 < len(data["drinks"]) <= 3
    for drink in data["drinks"]:
        assert drink["fdc_id"] in set(alcoholic_drinks)
        assert drink["sodium"] <= sodium_cap(1500) and not drink["reasons"]
    matches = [d["match"] for d in data["drinks"]]
    assert matches == sorted(matches, reverse=True)


def test_recommend_without_exclude_is_unchanged():
    profile = make_profile(scaled_table, PRESETS["low_carb"], 1500)
    assert recommend(profile, 10).equals(recommend(profile, 10, exclude=None))


# ---- everyday foods first: raw/unprepared to the back, baby foods on the side, ingredients hidden ----
def names_of(ids):
    return food_descriptions.loc[ids, "description"].str.lower()


def test_food_kind_rules_have_no_obvious_wrong_matches():
    later, baby, hidden = (names_of(food_kinds[k]) for k in ("later", "baby", "hidden"))
    # ready-to-eat foods never go to the back (unless the name also says raw or unprepared)
    ready = later.str.contains(r"made with|made from|\bprepared|\bdiluted") & ~later.str.contains(r"unprepared|\braw\b")
    assert not ready.any()
    assert not later.str.contains(r"^apples, raw|^peanuts").any()      # raw fruit and nuts stay normal
    assert later.str.contains("raw").any() and later.str.contains("dry mix").any()
    groups = food_groups.reindex(food_kinds["baby"]).fillna("")
    assert (baby.str.contains("baby|formula|toddler") | groups.str.contains("Baby|Formula")).all()
    assert not hidden.str.contains(r"^tortillas|^bread,").any()        # real foods named after flour stay
    assert hidden.str.contains("flour").any() and hidden.str.contains("oil").any()
    # the three kinds don't overlap
    assert not set(food_kinds["later"]) & set(food_kinds["baby"])
    assert not (set(food_kinds["later"]) | set(food_kinds["baby"])) & set(food_kinds["hidden"])


def test_merge_preferred_fills_from_fallback_in_order():
    assert merge_preferred([1, 2], [9, 1, 8, 7], 4) == [1, 2, 9, 8]
    assert merge_preferred([1, 2, 3], [9], 2) == [1, 2]
    assert merge_preferred([], [5, 6], 3) == [5, 6]


@pytest.mark.parametrize("kidney", [None, NKF])
@pytest.mark.parametrize("portion", ["100g", "serving"])
@pytest.mark.parametrize("goal", GOALS)
def test_main_list_has_no_baby_food_or_ingredients_and_raw_only_at_the_end(goal, portion, kidney):
    data = run(goal, 1500, 10, portion=portion, kidney=kidney)
    ids = [f["fdc_id"] for f in data["foods"]]
    blocked = [f["fdc_id"] for f in data["blocked"]]
    assert not set(ids + blocked) & set(not_in_main)
    later = set(food_kinds["later"])
    flags = [i in later for i in ids]
    assert flags == sorted(flags)                     # once a raw/unprepared food appears, only those follow
    assert [f["needs_prep"] for f in data["foods"]] == flags
    assert not set(blocked) & later


@pytest.mark.parametrize("kidney", [None, NKF])
def test_baby_foods_are_on_the_side_and_within_every_limit(kidney):
    data = run("high_protein", 1500, 5, kidney=kidney)
    assert 0 < len(data["baby_foods"]) <= 3
    for food in data["baby_foods"]:
        assert food["fdc_id"] in set(food_kinds["baby"])
        assert food["sodium"] <= sodium_cap(1500) and not food["reasons"]


def test_raw_foods_fill_in_at_the_end_when_nothing_else_fits(monkeypatch):
    # Real data always has enough cooked foods, so force a shortage: mark all but 3 candidate foods as "later"
    import ui_service
    normal = run("high_fiber", 1500, 10)
    keep = [f["fdc_id"] for f in normal["foods"][:3]]
    forced = selected_table.index.difference(keep).difference(not_in_main)
    monkeypatch.setitem(ui_service.food_kinds, "later", forced)
    data = run("high_fiber", 1500, 10)
    ids = [f["fdc_id"] for f in data["foods"]]
    assert len(ids) == 10 and ids[:3] == keep                      # everyday foods first, in order
    assert [f["needs_prep"] for f in data["foods"]] == [False] * 3 + [True] * 7
    assert all(f["sodium"] <= sodium_cap(1500) for f in data["foods"])   # fill-ins still pass the filter


# ---- variety ----
from scipy.spatial.distance import pdist
from ranking import pick_with_variety


def test_pick_with_variety_zero_is_plain_top_n():
    cand = scaled_table.iloc[:50]
    scores = pd.Series(range(50, 0, -1), index=cand.index, dtype=float)
    assert pick_with_variety(cand, scores, 10, 0) == list(cand.index[:10])


def test_pick_with_variety_skips_an_exact_copy():
    cand = scaled_table.iloc[:3].copy()
    cand.iloc[1] = cand.iloc[0]                       # food 1 is an exact copy of food 0
    scores = pd.Series([0.95, 0.94, 0.90], index=cand.index)
    assert pick_with_variety(cand, scores, 2, 0.5) == [cand.index[0], cand.index[2]]


def test_recommend_default_has_no_variety():
    profile = make_profile(scaled_table, PRESETS["high_protein"], 1500)
    assert recommend(profile, 10).equals(recommend(profile, 10, diversity=0.0))


@pytest.mark.parametrize("goal", GOALS)
def test_more_variety_means_more_different_foods_and_a_small_match_cost(goal):
    # "different foods" = distinct base names (first two words), e.g. "chicken, broilers" vs "fish, cod".
    # (The evaluation's distance-based diversity can disagree: variety compares nutrient balance, like the
    # ranking, while straight-line distance also rewards extreme amounts.)
    import re
    low, medium = run(goal, 1500, 10, variety="low"), run(goal, 1500, 10, variety="medium")
    bases = lambda d: len({" ".join(re.split(r"[ ,]+", f["name"].lower())[:2]) for f in d["foods"]})
    mean = lambda d: sum(f["match"] for f in d["foods"]) / len(d["foods"])
    assert bases(medium) >= bases(low)
    assert mean(medium) >= mean(low) * 0.95              # medium keeps at least 95% of the match
    assert all(f["sodium"] <= sodium_cap(1500) for f in medium["foods"])


def test_high_protein_is_no_longer_only_poultry():
    names = [f["name"].lower() for f in run("high_protein", 1500, 10, variety="medium")["foods"]]
    assert sum(not n.startswith(("chicken", "turkey")) for n in names) >= 2


def test_bad_variety_is_rejected():
    with pytest.raises(ValueError):
        run("low_carb", 1500, 5, variety="extreme")


# ---- diabetes limits ----
from ui_service import DIABETES_LIMITS
from constraints import diabetes_table, DIABETES_CAPS

DIAB = {"carbs": 45, "sugar": 10}


def test_meta_offers_diabetes_limits_with_project_defaults():
    options = {o["id"]: o for o in meta()["diabetes_options"]}
    assert set(options) == set(DIABETES_LIMITS)
    for key, (column, *_rest) in DIABETES_LIMITS.items():
        assert options[key]["default"] == DIABETES_CAPS[column]


@pytest.mark.parametrize("portion", ["100g", "serving", "custom"])
@pytest.mark.parametrize("goal", GOALS)
def test_diabetes_foods_stay_under_every_limit(goal, portion):
    data = run(goal, 1500, 10, portion=portion, grams=200, diabetes=DIAB)
    assert len(data["foods"]) == 10
    for food in data["foods"]:
        assert food["sodium"] <= sodium_cap(1500) and not food["reasons"]
        for key, limit in DIAB.items():
            amount = diabetes_table.loc[food["fdc_id"], DIABETES_LIMITS[key][0]] * food["grams"] / 100
            assert amount <= limit                     # NaN (unknown sugar) would fail this too
        assert {k["id"] for k in food["diabetes"]} == set(DIAB)


def test_diabetes_off_gives_the_old_results():
    assert run("high_fiber", 1500, 10) == run("high_fiber", 1500, 10, diabetes=None) == run("high_fiber", 1500, 10, diabetes={})
    assert run("high_fiber", 1500, 10)["steps"]["removed_diabetes"] == 0


def test_kidney_and_diabetes_together():
    data = run("low_calorie", 1500, 10, kidney=NKF, diabetes=DIAB, portion="serving")
    assert len(data["foods"]) == 10
    for food in data["foods"]:
        assert not food["reasons"] and food["kidney"] and food["diabetes"]
    for side in data["drinks"] + data["baby_foods"]:
        assert not side["reasons"]
    s = data["steps"]
    assert s["removed_kidney"] > 0 and s["removed_diabetes"] > 0


def test_unknown_sugar_counts_as_a_reason():
    data = run("high_calcium", 1500, 10, diabetes={"sugar": 10})
    unknown = [f for f in data["blocked"] if any(k["value"] is None for k in f["diabetes"])]
    for food in unknown:
        assert "sugar" in food["reasons"]


def test_high_carb_goal_with_diabetes_warns():
    assert run(limit=1500, top_n=5, targets={"carbs": 80}, diabetes=DIAB)["profile"]["warnings"]
    assert not run(limit=1500, top_n=5, targets={"carbs": 80})["profile"]["warnings"]
    assert not run("low_carb", 1500, 5, diabetes=DIAB)["profile"]["warnings"]


@pytest.mark.parametrize("diabetes", [{"salt": 10}, {"carbs": 1}, {"sugar": 999}])
def test_bad_diabetes_limits_are_rejected(diabetes):
    with pytest.raises(ValueError):
        run("low_carb", 1500, 5, diabetes=diabetes)
