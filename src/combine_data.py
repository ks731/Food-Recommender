"""
Cleans and combines USDA SR Legacy with FNDDS (survey foods, 2021-2023) into one food table.
Writes new files and leaves the current pipeline (nutrients_selected.csv, ...) untouched:
  data/processed/combined_selected.csv   23 clustering nutrients + phosphorus, real units, + source
  data/processed/combined_scaled.csv     23 clustering nutrients, standardized
  data/processed/combined_foods.csv      description, source, category for every food
  data/processed/combined_cluster_labels.csv   k = 8 cluster per food (same K-means settings)
Then run anything with DATASET=combined to use these files (see dataset.py)
Run from the repo root:  python3 src/combine_data.py
"""
from pathlib import Path
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from scipy.optimize import linear_sum_assignment

here = Path(__file__).resolve()
PROJECT_ROOT = here.parent.parent
DATA_RAW = PROJECT_ROOT / "data" / "raw"
DATA_FNDDS = DATA_RAW / "FoodData_Central_survey_food_csv_2024-10-31"
DATA_PROCESSED = PROJECT_ROOT / "data" / "processed"

# Same 23 features as clustering.py, in the same order
CLUSTER_FEATURES = [
    "Protein", "Total lipid (fat)", "Carbohydrate, by difference", "Fiber, total dietary", "Sugars, Total",
    "Energy (KCAL)",
    "Fatty acids, total saturated", "Fatty acids, total monounsaturated", "Fatty acids, total polyunsaturated", "Cholesterol",
    "Calcium, Ca", "Iron, Fe", "Magnesium, Mg", "Potassium, K", "Sodium, Na", "Zinc, Zn",
    "Vitamin C, total ascorbic acid", "Vitamin A, RAE", "Vitamin D (D2 + D3)", "Vitamin E (alpha-tocopherol)",
    "Vitamin K (phylloquinone)", "Vitamin B-12", "Folate, total",
]
PHOSPHORUS = "Phosphorus, P"     # kidney filter only, never clustered
FEATURES = CLUSTER_FEATURES + [PHOSPHORUS]


def nutrient_codes(path=DATA_RAW / "nutrient.csv"):
    """Returns a table of our features with both USDA codes: id (SR Legacy files) and
    nutrient_nbr (FNDDS files). Duplicate names get their unit added, like preprocessing.py"""
    nutrients = pd.read_csv(path)
    dup = nutrients["name"].duplicated(keep=False)
    nutrients.loc[dup, "name"] = nutrients["name"] + " (" + nutrients["unit_name"] + ")"
    codes = nutrients.set_index("name").loc[FEATURES, ["id", "nutrient_nbr"]]
    codes["nutrient_nbr"] = codes["nutrient_nbr"].astype(float).astype(int)
    return codes


def load_wide(food_nutrient_path, codes):
    """Returns one row per food and one column per feature (amount per 100 g; NaN if not listed).
    codes: a series mapping each feature name to the code used in this file's nutrient_id column"""
    rows = pd.read_csv(food_nutrient_path, usecols=["fdc_id", "nutrient_id", "amount"])
    to_name = {code: name for name, code in codes.items()}
    rows = rows[rows["nutrient_id"].isin(to_name)]
    wide = rows.pivot_table(index="fdc_id", columns="nutrient_id", values="amount")
    return wide.rename(columns=to_name).reindex(columns=FEATURES)


def load_foods():
    """Returns description, source and category for every food in both datasets"""
    sr = pd.read_csv(DATA_RAW / "food.csv", index_col="fdc_id", usecols=["fdc_id", "description", "food_category_id"])
    sr_cat = pd.read_csv(DATA_RAW / "food_category.csv", index_col="id")["description"]
    sr["category"] = sr["food_category_id"].map(sr_cat)
    sr["source"] = "sr_legacy"
    fn = pd.read_csv(DATA_FNDDS / "food.csv", index_col="fdc_id", usecols=["fdc_id", "description", "food_category_id"])
    fn_cat = pd.read_csv(DATA_FNDDS / "wweia_food_category.csv", index_col="wweia_food_category")
    fn["category"] = fn["food_category_id"].map(fn_cat["wweia_food_category_description"])
    fn["source"] = "fndds"
    return pd.concat([sr, fn])[["description", "source", "category"]]


def fill_by_category(wide, categories):
    """Fills missing clustering nutrients with the median of the food's category, then 0.
    Better than 0 everywhere: a missing vitamin K in a leafy green shouldn't become 0.
    Phosphorus is left missing on purpose (the kidney filter treats unknown as unsafe)"""
    filled = wide.copy()
    medians = wide[CLUSTER_FEATURES].groupby(categories.reindex(wide.index)).transform("median")
    filled[CLUSTER_FEATURES] = wide[CLUSTER_FEATURES].fillna(medians).fillna(0)
    return keep_parts_within_totals(filled, wide[CLUSTER_FEATURES].isna())


CARB_PARTS = ["Sugars, Total", "Fiber, total dietary"]
FAT_PARTS = ["Fatty acids, total saturated", "Fatty acids, total monounsaturated", "Fatty acids, total polyunsaturated"]


def keep_parts_within_totals(table, was_filled):
    """A filled value can't be more than its total: filled sugar or fiber is capped at the food's
    carbohydrate, and filled fatty acids are scaled down so they don't add up to more than its fat
    (e.g. a steak with 0 g carbs must not get its category's median sugar). Measured values are kept"""
    table = table.copy()
    carbs = table["Carbohydrate, by difference"]
    for part in CARB_PARTS:
        capped = table[part].clip(upper=carbs)
        table[part] = table[part].where(~was_filled[part], capped)
    fat = table["Total lipid (fat)"]
    filled_fa = table[FAT_PARTS].where(was_filled[FAT_PARTS], 0)
    measured_fa = table[FAT_PARTS].where(~was_filled[FAT_PARTS], 0)
    room = (fat - measured_fa.sum(axis=1)).clip(lower=0)
    total_filled = filled_fa.sum(axis=1)
    scale = (room / total_filled).where(total_filled > room, 1).fillna(1)
    table[FAT_PARTS] = measured_fa + filled_fa.mul(scale, axis=0)
    return table


def clean_and_combine():
    """Returns (selected, foods, report): the cleaned combined table, food info, and what each step removed"""
    codes = nutrient_codes()
    foods = load_foods()
    sr = load_wide(DATA_RAW / "food_nutrient.csv", codes["id"])
    fn = load_wide(DATA_FNDDS / "food_nutrient.csv", codes["nutrient_nbr"])
    report = {"sr_legacy foods": len(sr), "fndds foods": len(foods[foods["source"] == "fndds"])}

    # 1. FNDDS foods with no nutrient data at all
    fn = fn.dropna(how="all")
    report["fndds with no nutrients (dropped)"] = report["fndds foods"] - len(fn)

    # 2. SR Legacy gaps: category median instead of 0 (FNDDS has none)
    report["sr_legacy missing values filled"] = int(sr[CLUSTER_FEATURES].isna().sum().sum())
    sr = fill_by_category(sr, foods["category"])
    fn[CLUSTER_FEATURES] = fn[CLUSTER_FEATURES].fillna(0)

    combined = pd.concat([sr, fn])
    combined["source"] = foods["source"].reindex(combined.index)

    # 3. Foods with every clustering nutrient at 0 (e.g. water): no direction for cosine similarity
    zero = (combined[CLUSTER_FEATURES] == 0).all(axis=1)
    report["all-zero foods (dropped)"] = int(zero.sum())
    combined = combined[~zero]

    # 4. Same name in both datasets: keep SR Legacy (lab-measured reference values)
    names = foods["description"].reindex(combined.index).str.strip().str.lower()
    name_dup = names.duplicated(keep="first")      # SR Legacy rows come first
    report["same name in both (fndds copy dropped)"] = int(name_dup.sum())
    combined = combined[~name_dup]

    # 5. Different names but identical nutrients (e.g. drink variants): keep the first
    vec_dup = combined[FEATURES].round(4).fillna(-1).duplicated(keep="first")
    report["identical nutrient profiles (dropped)"] = int(vec_dup.sum())
    combined = combined[~vec_dup]

    report["final foods"] = len(combined)
    report["final sr_legacy"] = int((combined["source"] == "sr_legacy").sum())
    report["final fndds"] = int((combined["source"] == "fndds").sum())
    return combined, foods.loc[combined.index], report


def scale(selected):
    """Standardizes the 23 clustering nutrients (mean 0, sd 1), like clustering.py"""
    scaled = StandardScaler().fit_transform(selected[CLUSTER_FEATURES])
    return pd.DataFrame(scaled, index=selected.index, columns=CLUSTER_FEATURES)


def cluster(scaled, k=8):
    """K-means with the same settings as clustering.py; returns a cluster label per food"""
    km = KMeans(k, random_state=42, n_init=10)
    return pd.Series(km.fit_predict(scaled), index=scaled.index, name="cluster")


def align_labels(labels, reference):
    """Renumbers clusters so each one gets the number of the reference cluster it shares the most
    foods with (K-means numbers are arbitrary). Uses the foods in both, i.e. SR Legacy.
    Returns (renumbered labels, overlap table of new cluster x reference cluster)"""
    shared = labels.index.intersection(reference.index)
    overlap = pd.crosstab(labels.loc[shared], reference.loc[shared])
    overlap = overlap.reindex(index=sorted(labels.unique()), columns=sorted(reference.unique()), fill_value=0)
    rows, cols = linear_sum_assignment(-overlap.to_numpy())     # best one-to-one match
    mapping = {overlap.index[r]: overlap.columns[c] for r, c in zip(rows, cols)}
    return labels.map(mapping).rename(labels.name), overlap.rename(index=mapping)


if __name__ == "__main__":
    selected, foods, report = clean_and_combine()
    DATA_PROCESSED.mkdir(exist_ok=True)
    scaled = scale(selected)
    labels = cluster(scaled)
    reference_path = DATA_PROCESSED / "cluster_labels.csv"
    if reference_path.exists():     # give each cluster the number it had in the SR Legacy run
        reference = pd.read_csv(reference_path, index_col="fdc_id").squeeze("columns")
        labels, overlap = align_labels(labels, reference)
        print("cluster: old foods -> new foods (share of old foods still in the same-numbered cluster)")
        for c in sorted(overlap.index):
            n_old = int((reference == c).sum())
            print(f"  {c}: {n_old:5,} -> {int((labels == c).sum()):5,}  ({overlap.loc[c, c] / n_old:.0%})")
    selected.to_csv(DATA_PROCESSED / "combined_selected.csv", index_label="fdc_id")
    scaled.to_csv(DATA_PROCESSED / "combined_scaled.csv", index_label="fdc_id")
    foods.to_csv(DATA_PROCESSED / "combined_foods.csv", index_label="fdc_id")
    labels.to_csv(DATA_PROCESSED / "combined_cluster_labels.csv", index_label="fdc_id")
    report["silhouette at k = 8"] = round(silhouette_score(scaled, labels, sample_size=5000, random_state=0), 3)
    for step, n in report.items():
        print(f"{step:42s} {n:>7,}")
    print("cluster sizes:", labels.value_counts().sort_values(ascending=False).tolist())
