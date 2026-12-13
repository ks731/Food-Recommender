import pandas as pd
import pytest
import dataset
from constraints import (filter_by_diabetes, diabetes_table, selected_table, load_serving_grams,
                         DIABETES_CAPS, CARB_COLUMN, SUGAR_COLUMN, SODIUM_COLUMN, KIDNEY_CAPS, kidney_table)
from ranking import recommend, scaled_table, make_profile, PRESETS
from user_profiles import add_diabetes, add_kidney


def portion_amounts(result, grams=100):
    """Carbs and sugar in the portion actually eaten, for the recommended foods"""
    return diabetes_table.loc[result.index].mul(grams / 100)


def test_caps_are_45_g_carbs_and_10_g_sugar():
    assert DIABETES_CAPS == {CARB_COLUMN: 45, SUGAR_COLUMN: 10}


def test_sugar_is_loaded_but_unknown_stays_unknown():
    assert SUGAR_COLUMN in diabetes_table.columns
    assert diabetes_table[CARB_COLUMN].notna().all()
    assert diabetes_table[SUGAR_COLUMN].isna().sum() > 0


def test_zero_carb_food_with_no_sugar_value_gets_zero():
    raw = dataset.load_sugar(selected_table.index)
    zero_carb = raw.isna() & (selected_table[CARB_COLUMN] == 0)
    assert zero_carb.sum() > 0
    assert (diabetes_table.loc[zero_carb, SUGAR_COLUMN] == 0).all()


def test_measured_sugar_is_not_changed():
    raw = dataset.load_sugar(selected_table.index)
    measured = raw.notna()
    assert diabetes_table.loc[measured, SUGAR_COLUMN].equals(raw[measured])


def test_diabetes_filter_keeps_only_foods_under_both_caps():
    kept = filter_by_diabetes(selected_table)
    amounts = diabetes_table.loc[kept.index]
    for nutrient, cap in DIABETES_CAPS.items():
        assert (amounts[nutrient] <= cap).all()


def test_food_with_no_sugar_value_is_dropped():
    missing = diabetes_table.index[diabetes_table[SUGAR_COLUMN].isna()]
    assert len(missing) > 0
    assert filter_by_diabetes(selected_table.loc[missing]).empty


def test_no_safe_food_is_dropped():
    safe = diabetes_table.le(pd.Series(DIABETES_CAPS)).all(axis=1)
    assert len(filter_by_diabetes(selected_table)) == safe.sum()


def test_bigger_portion_keeps_fewer_foods():
    assert len(filter_by_diabetes(selected_table, grams=200)) < len(filter_by_diabetes(selected_table))


def test_only_chosen_caps_are_used():
    carbs_only = filter_by_diabetes(selected_table, {CARB_COLUMN: 45})
    assert len(carbs_only) == (selected_table[CARB_COLUMN] <= 45).sum()


def test_add_diabetes_turns_on_caps_without_changing_the_goal():
    profile = make_profile(scaled_table, PRESETS["low_carb"], 1500)
    diab = add_diabetes(profile)
    assert diab["diabetes_caps"] == DIABETES_CAPS
    assert diab["u"].equals(profile["u"])
    assert diab["weights"].equals(profile["weights"])
    assert "diabetes_caps" not in profile


def test_add_diabetes_with_some_caps():
    profile = make_profile(scaled_table, PRESETS["low_carb"], 1500)
    assert add_diabetes(profile, [CARB_COLUMN])["diabetes_caps"] == {CARB_COLUMN: 45}


def test_profile_without_diabetes_matches_old_behavior():
    profile = make_profile(scaled_table, PRESETS["high_fiber"], 2300)
    off = dict(profile, diabetes_caps=None)
    assert recommend(profile, 10).equals(recommend(off, 10))


@pytest.mark.parametrize("preset", list(PRESETS))
@pytest.mark.parametrize("daily_limit", [1500, 2300])
def test_diabetes_recommendations_stay_under_every_cap(preset, daily_limit):
    profile = add_diabetes(make_profile(scaled_table, PRESETS[preset], daily_limit))
    result = recommend(profile, 10)
    assert len(result) == 10
    amounts = portion_amounts(result)
    for nutrient, cap in DIABETES_CAPS.items():
        assert (amounts[nutrient] <= cap).all()
    assert (result[SODIUM_COLUMN] <= daily_limit / 3).all()


@pytest.mark.parametrize("grams", [50, 200])
def test_diabetes_caps_scale_with_portion(grams):
    profile = add_diabetes(make_profile(scaled_table, PRESETS["high_fiber"], 1500, grams=grams))
    result = recommend(profile, 10)
    assert len(result) == 10
    amounts = portion_amounts(result, grams)
    for nutrient, cap in DIABETES_CAPS.items():
        assert (amounts[nutrient] <= cap).all()


def test_diabetes_caps_work_with_per_food_servings():
    servings = load_serving_grams()
    profile = add_diabetes(make_profile(scaled_table, PRESETS["high_fiber"], 1500, grams=servings))
    result = recommend(profile, 10)
    assert len(result) == 10
    g = servings.reindex(result.index).fillna(100).to_numpy()
    amounts = diabetes_table.loc[result.index].mul(g / 100, axis=0)
    for nutrient, cap in DIABETES_CAPS.items():
        assert (amounts[nutrient] <= cap).all()


def test_diabetes_and_kidney_together_stay_under_every_cap():
    profile = add_diabetes(add_kidney(make_profile(scaled_table, PRESETS["high_protein"], 1500)))
    result = recommend(profile, 10)
    assert len(result) == 10
    assert portion_amounts(result).le(pd.Series(DIABETES_CAPS)).all().all()
    assert kidney_table.loc[result.index].le(pd.Series(KIDNEY_CAPS)).all().all()


def test_soft_mode_ignores_diabetes_caps():
    profile = make_profile(scaled_table, PRESETS["low_carb"], 1500)
    assert recommend(add_diabetes(profile), 10, hard=False).equals(recommend(profile, 10, hard=False))


@pytest.mark.parametrize("preset", list(PRESETS))
@pytest.mark.parametrize("daily_limit", [1500, 2300])
def test_violation_split_adds_up(preset, daily_limit):
    from evaluate import diabetes_violation_rate, diabetes_violation_split
    profile = make_profile(scaled_table, PRESETS[preset], daily_limit)
    over, unknown = diabetes_violation_split(recommend(profile, 10))
    assert over + unknown == pytest.approx(diabetes_violation_rate(recommend(profile, 10)))
    assert diabetes_violation_split(recommend(add_diabetes(profile), 10)) == (0, 0)
