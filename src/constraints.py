import pandas as pd
import dataset

selected_table = dataset.load_selected()
SODIUM_COLUMN = "Sodium, Na"

def sodium_cap_per_100g(daily_limit, beta=1/3, grams=100):
    """Returns the most sodium per 100 g a food can have so a `grams` portion stays under the per-meal cap"""
    return daily_limit * beta * 100 / grams

def load_serving_grams(paths=None):
    """Returns each food's typical serving in grams: the gram weight of its first listed portion.
    paths: food_portion.csv files to read; None uses the current dataset's (see dataset.py)"""
    paths = dataset.portion_files() if paths is None else paths
    portions = pd.concat(pd.read_csv(p, usecols=["fdc_id", "seq_num", "gram_weight"]) for p in paths)
    portions = portions[portions["gram_weight"] > 0]
    first = portions.sort_values(["fdc_id", "seq_num"]).drop_duplicates("fdc_id")
    return first.set_index("fdc_id")["gram_weight"]

def portion_grams(index, grams):
    """Returns the grams to check for these foods: one number for all, or each food's own serving.
    Foods with no serving data fall back to 100 g"""
    if isinstance(grams, pd.Series):
        return grams.reindex(index).fillna(100)
    return grams

PHOSPHORUS_COLUMN = dataset.PHOSPHORUS_COLUMN

# Per-meal caps for CKD stages 3-4, not on dialysis (National Kidney Foundation,
# "Creating a Kidney-Friendly Plate"). Sodium in mg, potassium mg, phosphorus mg, protein g.
KIDNEY_CAPS = {
    SODIUM_COLUMN: 500,
    "Potassium, K": 450,
    PHOSPHORUS_COLUMN: 250,
    "Protein": 15,
}

def load_phosphorus():
    """Returns phosphorus (mg per 100 g) for every food in selected_table; NaN where USDA has no value.
    Kept out of the clustering: it is only used by the kidney filter"""
    return dataset.load_phosphorus(selected_table.index)

kidney_table = selected_table[[SODIUM_COLUMN, "Potassium, K", "Protein"]].join(load_phosphorus())

CARB_COLUMN = "Carbohydrate, by difference"
SUGAR_COLUMN = dataset.SUGAR_COLUMN

# Per-meal caps for diabetes. Carbs: lower end of the 45-60 g per meal carb-counting guideline.
# Sugar: Dietary Guidelines 2025-2030, at most 10 g added sugar per meal. USDA data has no
# added sugar, so total sugars stand in (stricter: natural sugar in fruit and milk counts too)
DIABETES_CAPS = {CARB_COLUMN: 45, SUGAR_COLUMN: 10}

def load_sugar():
    """Returns total sugars for every food in selected_table; missing sugar is 0 when the food has 0 g carbs"""
    sugar = dataset.load_sugar(selected_table.index)
    carbs = selected_table[CARB_COLUMN]
    return sugar.mask(sugar.isna() & (carbs == 0), 0)

diabetes_table = selected_table[[CARB_COLUMN]].join(load_sugar())

def filter_by_diabetes(df, caps=DIABETES_CAPS, grams=100):
    """Keeps foods in df whose carbs and sugar in a `grams` portion are at most their caps.
    A food with no sugar value is dropped, since it can't be shown to be safe"""
    g = portion_grams(df.index, grams)
    values = diabetes_table.loc[df.index, list(caps)]
    portion = values.mul(g / 100, axis=0)
    mask = portion.le(pd.Series(caps)).all(axis=1)
    return df[mask]

def filter_by_kidney(df, caps=KIDNEY_CAPS, grams=100):
    """Keeps foods in df whose amount of every capped nutrient in a `grams` portion is at most its cap.
    A food with no value for a capped nutrient is dropped, since it can't be shown to be safe"""
    g = portion_grams(df.index, grams)
    values = kidney_table.loc[df.index, list(caps)]
    portion = values.mul(g / 100, axis=0)
    mask = portion.le(pd.Series(caps)).all(axis=1)
    return df[mask]

def filter_by_sodium(df, daily_limit, beta=1/3, grams=100):
    """Keeps foods whose sodium in a `grams` portion is at most daily_limit * beta.
    grams can be one number for every food, or a series of grams per food (e.g. load_serving_grams())"""
    cap = sodium_cap_per_100g(daily_limit, beta, portion_grams(df.index, grams))
    mask = df[SODIUM_COLUMN] <= cap
    kept = df[mask]
    return kept

result = filter_by_sodium(selected_table,1500)
