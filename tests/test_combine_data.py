import pandas as pd
import pytest
from combine_data import (DATA_FNDDS, DATA_PROCESSED, CLUSTER_FEATURES, FEATURES, PHOSPHORUS,
                          clean_and_combine, scale, fill_by_category)

pytestmark = pytest.mark.skipif(not DATA_FNDDS.exists(), reason="FNDDS not downloaded into data/raw")


@pytest.fixture(scope="module")
def combined():
    return clean_and_combine()


def test_both_sources_are_in_the_table(combined):
    selected, foods, report = combined
    assert set(selected["source"]) == {"sr_legacy", "fndds"}
    assert report["final foods"] == len(selected) == report["final sr_legacy"] + report["final fndds"]
    assert len(selected) > 11000


def test_fndds_codes_are_translated(combined):
    # FNDDS stores nutrient numbers (203 = protein); a wrong mapping would leave the columns empty
    selected, _, _ = combined
    fndds = selected[selected["source"] == "fndds"]
    assert (fndds["Protein"] > 0).mean() > 0.5
    assert fndds["Energy (KCAL)"].median() > 50


def test_no_missing_clustering_nutrients(combined):
    selected, _, _ = combined
    assert selected[CLUSTER_FEATURES].notna().all().all()


def test_no_food_is_all_zero(combined):
    selected, _, _ = combined
    assert not (selected[CLUSTER_FEATURES] == 0).all(axis=1).any()


def test_no_duplicate_names_or_profiles(combined):
    selected, foods, _ = combined
    assert not foods["description"].str.strip().str.lower().duplicated().any()
    assert not selected[FEATURES].round(4).fillna(-1).duplicated().any()


def test_sr_legacy_values_are_not_changed(combined):
    # Filling gaps must not touch values USDA measured
    selected, _, _ = combined
    old = pd.read_csv(DATA_PROCESSED / "nutrients_selected.csv", index_col="fdc_id")
    raw_missing = old == 0       # the old pipeline wrote gaps as 0
    shared = old.index.intersection(selected.index)
    new = selected.loc[shared, CLUSTER_FEATURES]
    measured = ~raw_missing.loc[shared, CLUSTER_FEATURES]
    assert (new[measured] - old.loc[shared, CLUSTER_FEATURES][measured]).abs().max().max() < 1e-9


def test_phosphorus_is_not_filled(combined):
    selected, _, _ = combined
    sr = selected[selected["source"] == "sr_legacy"]
    assert sr[PHOSPHORUS].isna().sum() > 0


def test_fill_uses_category_median():
    wide = pd.DataFrame({n: [1.0, 3.0, None, 7.0] for n in FEATURES}, index=[1, 2, 3, 4])
    cats = pd.Series(["a", "a", "a", "b"], index=[1, 2, 3, 4])
    filled = fill_by_category(wide, cats)
    assert filled.loc[3, "Protein"] == 2.0           # median of 1 and 3
    assert pd.isna(filled.loc[3, PHOSPHORUS])         # phosphorus stays missing


def test_filling_does_not_create_impossible_values(combined):
    # Only USDA's own measured values may break these (a handful of rounding cases)
    selected, _, _ = combined
    carbs, fat = selected["Carbohydrate, by difference"], selected["Total lipid (fat)"]
    assert (selected["Sugars, Total"] > carbs + 0.5).sum() <= 10
    assert (selected["Fiber, total dietary"] > carbs + 0.5).sum() <= 10
    fatty = selected[["Fatty acids, total saturated", "Fatty acids, total monounsaturated",
                      "Fatty acids, total polyunsaturated"]].sum(axis=1)
    assert (fatty > fat + 0.5).sum() <= 12


def test_filled_sugar_is_capped_at_carbs():
    # A steak (0 g carbs) in a category whose median sugar is 5 g must get 0 g sugar
    wide = pd.DataFrame({n: [10.0, 10.0, 10.0] for n in FEATURES}, index=[1, 2, 3])
    wide["Sugars, Total"] = [5.0, 5.0, None]
    wide["Carbohydrate, by difference"] = [8.0, 8.0, 0.0]
    filled = fill_by_category(wide, pd.Series(["a", "a", "a"], index=[1, 2, 3]))
    assert filled.loc[3, "Sugars, Total"] == 0


def test_scaled_table_is_standardized(combined):
    selected, _, _ = combined
    scaled = scale(selected)
    assert list(scaled.columns) == CLUSTER_FEATURES
    assert scaled.mean().abs().max() < 1e-9
