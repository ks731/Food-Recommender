"""
Picks which food data the whole pipeline uses. Set the DATASET environment variable:
  sr_legacy (default)  USDA SR Legacy only, 7,793 foods: the original files and results
  combined             SR Legacy + FNDDS, cleaned by combine_data.py (run that first)
Example:  DATASET=combined python3 src/evaluate.py
Results and figures for "combined" go to their own folders, so nothing is overwritten.
"""
import os
from pathlib import Path
import pandas as pd

here = Path(__file__).resolve()
PROJECT_ROOT = here.parent.parent
DATA_RAW = PROJECT_ROOT / "data" / "raw"
DATA_FNDDS = DATA_RAW / "FoodData_Central_survey_food_csv_2024-10-31"
DATA_PROCESSED = PROJECT_ROOT / "data" / "processed"

DATASET = os.environ.get("DATASET", "sr_legacy")
if DATASET not in ("sr_legacy", "combined"):
    raise ValueError(f"DATASET must be 'sr_legacy' or 'combined', not {DATASET!r}")
COMBINED = DATASET == "combined"

if COMBINED:
    SELECTED_PATH = DATA_PROCESSED / "combined_selected.csv"
    SCALED_PATH = DATA_PROCESSED / "combined_scaled.csv"
    LABELS_PATH = DATA_PROCESSED / "combined_cluster_labels.csv"
    LABELS_K4_PATH = DATA_PROCESSED / "combined_cluster_labels_k4.csv"
    RESULTS_DIR = PROJECT_ROOT / "results" / "combined"
    SLIDES_DIR = PROJECT_ROOT / "docs" / "slides" / "combined"
else:
    SELECTED_PATH = DATA_PROCESSED / "nutrients_selected.csv"
    SCALED_PATH = DATA_PROCESSED / "nutrients_scaled.csv"
    LABELS_PATH = DATA_PROCESSED / "cluster_labels.csv"
    LABELS_K4_PATH = DATA_PROCESSED / "cluster_labels_k4.csv"
    RESULTS_DIR = PROJECT_ROOT / "results"
    SLIDES_DIR = PROJECT_ROOT / "docs" / "slides"

PHOSPHORUS_COLUMN = "Phosphorus, P"
PHOSPHORUS_ID = 1091   # "Phosphorus, P" (mg) in data/raw/nutrient.csv
SUGAR_COLUMN = "Sugars, Total"
SUGAR_ID = 2000        # "Sugars, Total" (g) in data/raw/food_nutrient.csv (SR Legacy)
SUGAR_ID_FNDDS = 269   # the same nutrient in FNDDS's food_nutrient.csv (older nutrient numbers)


def load_selected():
    """Returns the 23 clustering nutrients in real units (per 100 g), one row per food"""
    table = pd.read_csv(SELECTED_PATH, index_col="fdc_id")
    return table.drop(columns=[PHOSPHORUS_COLUMN, "source"], errors="ignore")


def load_scaled():
    """Returns the 23 clustering nutrients, standardized"""
    return pd.read_csv(SCALED_PATH, index_col="fdc_id")


def load_labels():
    """Returns the saved k = 8 cluster label per food"""
    return pd.read_csv(LABELS_PATH, index_col="fdc_id").squeeze("columns")


def load_descriptions():
    """Returns a one-column table: description per food"""
    if COMBINED:
        return pd.read_csv(DATA_PROCESSED / "combined_foods.csv", index_col="fdc_id", usecols=["fdc_id", "description"])
    return pd.read_csv(DATA_RAW / "food.csv", index_col="fdc_id", usecols=["fdc_id", "description"])


def load_phosphorus(index):
    """Returns phosphorus (mg per 100 g) for these foods; NaN where USDA has no value"""
    if COMBINED:
        phosphorus = pd.read_csv(SELECTED_PATH, index_col="fdc_id", usecols=["fdc_id", PHOSPHORUS_COLUMN])
        return phosphorus[PHOSPHORUS_COLUMN].reindex(index)
    rows = pd.read_csv(DATA_RAW / "food_nutrient.csv", usecols=["fdc_id", "nutrient_id", "amount"])
    phosphorus = rows[rows["nutrient_id"] == PHOSPHORUS_ID].set_index("fdc_id")["amount"]
    return phosphorus.reindex(index).rename(PHOSPHORUS_COLUMN)


def load_sugar(index):
    """Returns total sugars (g per 100 g) for these foods; NaN where USDA has no value.
    Reads the raw files, since the processed tables fill missing sugar"""
    rows = pd.read_csv(DATA_RAW / "food_nutrient.csv", usecols=["fdc_id", "nutrient_id", "amount"])
    sugar = rows[rows["nutrient_id"] == SUGAR_ID].set_index("fdc_id")["amount"]
    if COMBINED:
        fndds = pd.read_csv(DATA_FNDDS / "food_nutrient.csv", usecols=["fdc_id", "nutrient_id", "amount"])
        fndds_sugar = fndds[fndds["nutrient_id"] == SUGAR_ID_FNDDS].set_index("fdc_id")["amount"]
        sugar = pd.concat([sugar, fndds_sugar])
    return sugar.reindex(index).rename(SUGAR_COLUMN)


def portion_files():
    """Returns the food_portion.csv files that hold serving sizes for this dataset"""
    files = [DATA_RAW / "food_portion.csv"]
    if COMBINED:
        files.append(DATA_FNDDS / "food_portion.csv")
    return files
