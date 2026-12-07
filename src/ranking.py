import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.metrics.pairwise import cosine_similarity
from constraints import (filter_by_sodium, filter_by_kidney, filter_by_diabetes, sodium_cap_per_100g, portion_grams,
                         selected_table, SODIUM_COLUMN)
from user_profiles import make_profile, PRESETS


import dataset

food_descriptions = dataset.load_descriptions()
scaled_table = dataset.load_scaled()
cluster_labels = dataset.load_labels()

def compute_centroids(df, labels):
    """Returns the average of the foods in each cluster"""
    centroids = df.groupby(labels).mean()
    return centroids
cluster_centroids = compute_centroids(scaled_table, cluster_labels)

def nearest_cluster(centroids, profile):
    """Returns the single nearest cluster"""
    return clusters_by_distance(centroids,profile)[0]

def clusters_by_distance(centroids, profile):
    """Returns all clusters from nearest to farthest from the profile"""
    diff = centroids - profile["u"]
    sq = diff ** 2
    weighted = sq.mul(profile["weights"])
    dist = weighted.sum(axis=1) ** 0.5
    order = dist.sort_values().index
    return order

def rank_by_similarity(foods, u, top_n=10):
    """Returns a series of top n foods, best first """
    sims = cosine_similarity(foods, u.values.reshape(1,-1))
    scores = pd.Series(sims.ravel(), index=foods.index)
    top_scores = scores.sort_values(ascending=False).head(top_n)
    return top_scores

def sodium_penalty_scores(foods, u, daily_limit, penalty, beta=1/3, grams=100):
    """Returns (similarity, similarity minus penalty * portion sodium / cap) for every food"""
    sims = rank_by_similarity(foods, u, top_n=len(foods))
    cap = sodium_cap_per_100g(daily_limit, beta, portion_grams(sims.index,grams))
    sodium = selected_table.loc[sims.index, SODIUM_COLUMN]
    adjusted = sims - penalty * sodium / cap if penalty else sims
    return sims, adjusted

MMR_POOL = 300   # variety-aware picks look at this many best-matching candidates per cluster


def pick_with_variety(candidates, scores, n, diversity, chosen=()):
    """Maximal marginal relevance (Carbonell & Goldstein, 1998): picks n foods one at a time, each maximizing
    (1 - diversity) * its score - diversity * its cosine similarity to the closest food already picked.
    candidates: scaled nutrient rows; scores: how well each matches the goal (higher is better);
    chosen: scaled rows of foods picked earlier (e.g. from a nearer cluster), so variety carries across clusters.
    diversity = 0 gives the plain top n by score. Returns the picked ids in order"""
    pool = scores.sort_values(ascending=False, kind="stable").head(max(n, MMR_POOL)).index
    if diversity <= 0 or len(pool) <= 1:
        return list(pool[:n])
    vectors = candidates.loc[pool].to_numpy(dtype=float)
    unit = vectors / np.maximum(np.linalg.norm(vectors, axis=1, keepdims=True), 1e-12)
    rel = scores.loc[pool].to_numpy(dtype=float)
    closest = np.full(len(pool), -np.inf)          # similarity to the nearest food picked so far
    if len(chosen):
        prev = np.asarray(chosen, dtype=float)
        prev = prev / np.maximum(np.linalg.norm(prev, axis=1, keepdims=True), 1e-12)
        closest = (unit @ prev.T).max(axis=1)
    picked, available = [], np.ones(len(pool), dtype=bool)
    while len(picked) < n and available.any():
        penalty = np.where(np.isfinite(closest), closest, 0.0)
        value = np.where(available, (1 - diversity) * rel - diversity * penalty, -np.inf)
        best = int(np.argmax(value))
        picked.append(pool[best])
        available[best] = False
        closest = np.maximum(closest, unit @ unit[best])
    return picked


def recommend(profile, top_n=10, hard=True, sodium_penalty=0.0, labels=None, exclude=None, diversity=0.0):
    """Recommends the top n foods, filling from the next-nearest cluster if needed.
    hard=True drops foods over the sodium cap; sodium_penalty > 0 lowers each food's
    rank by sodium_penalty * sodium / cap (the soft baseline). "scores" is always the
    plain similarity, so fidelity stays comparable across settings.
    labels: a cluster label per food (e.g. from a k = 4 run); None uses the saved k = 8 clusters.
    The sodium check uses the profile's portion size ("grams", default 100).
    If the profile has "kidney_caps" (see add_kidney), hard=True also drops foods over those caps.
    Same for "diabetes_caps" (see add_diabetes).
    exclude: food ids never to recommend (e.g. alcoholic drinks in the web UI); None leaves all in.
    diversity: 0 (default) ranks by match only; 0-1 trades some match for foods that differ from each other
    (see pick_with_variety), so near-copies like five versions of chicken breast don't fill the list."""
    if labels is None:
        labels, centroids = cluster_labels, cluster_centroids
    else:
        centroids = compute_centroids(scaled_table, labels)
    grams = profile.get("grams", 100)
    kept = filter_by_sodium(selected_table, profile["sodium_limit"], grams=grams) if hard else selected_table
    if hard and profile.get("kidney_caps"):
        kept = filter_by_kidney(kept, profile["kidney_caps"], grams=grams)
    if exclude is not None:
        kept = kept.drop(kept.index.intersection(exclude))
    if hard and profile.get("diabetes_caps"):
        kept = filter_by_diabetes(kept, profile["diabetes_caps"], grams=grams)
    pieces = []
    found = 0
    for c in clusters_by_distance(centroids, profile):
        in_cluster = labels[labels == c].index
        candidates = scaled_table.loc[in_cluster.intersection(kept.index)]
        if candidates.empty:
            continue
        sims, adjusted = sodium_penalty_scores(candidates, profile["u"], profile["sodium_limit"],
                                             sodium_penalty, grams=grams)
        if diversity > 0:
            chosen = scaled_table.loc[[i for piece in pieces for i in piece.index]].to_numpy() if pieces else ()
            top = pick_with_variety(candidates, adjusted, top_n - found, diversity, chosen)
        else:
            top = adjusted.sort_values(ascending=False, kind="stable").head(top_n - found).index
        piece = sims[top].to_frame(name="scores")
        piece["cluster"] = c
        pieces.append(piece)
        found += len(piece)
        if found >= top_n:
            break
    if not pieces:
        return pd.DataFrame(columns=["scores","cluster", "description", SODIUM_COLUMN])
    ranked = pd.concat(pieces)
    ranked = ranked.join(food_descriptions).join(selected_table[SODIUM_COLUMN])
    return ranked

if __name__ == "__main__":
    test_profile = make_profile(scaled_table, PRESETS["low_carb"], 1500)
    strict = make_profile(scaled_table, PRESETS["low_carb"], 300)
    print(recommend(test_profile, 10))







