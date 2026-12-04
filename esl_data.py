"""
Import this in every notebook so everyone uses the same data, features and splits:

    from esl_data import load_data, get_X_y, outer_splits, inner_cv

See DATA_GUIDE.md for more instructions
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import (
    GroupKFold,
    KFold,
    LeaveOneGroupOut,
    StratifiedKFold,
)

DATA_PATH = Path(__file__).resolve().parent / "data" / "stay_listings.csv"
SEED = 42

# city -> integer code (alphabetical).
CITIES = [
    "Bangkok", "Barcelona", "Berlin", "Cape Town", "Lisbon", "London",
    "Mexico City", "New York", "Paris", "Rome", "Sydney", "Tokyo",
]
CITY_IDS = {city: i for i, city in enumerate(CITIES)}

PROPERTY_TYPES = ["Entire home", "Private room", "Hotel room", "Shared room"]

# Column groups
ID_COL = "listing_id"
GROUP_COL = "city_id"

# Features known before the listing has any bookings
NUMERIC_FEATURES = [
    "bedrooms", "bathrooms", "guest_capacity", "distance_center_km",
    "price_per_night_usd", "cleaning_fee_usd", "superhost",
    "host_response_rate", "host_years", "photo_count", "amenities_count",
    "instant_book", "min_nights",
]
CATEGORICAL_FEATURES = ["property_type"]
FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES

# Outcomes only known after the listing has been live
OUTCOME_COLS = [
    "review_score", "reviews_count", "occupancy_rate_pct",
    "annual_revenue_usd", "log_revenue", "high_demand",
]

TARGET_CLF = "high_demand"   # 1 if occupancy is in the global top 25%
TARGET_REG = "log_revenue"   # log(annual_revenue_usd), added by load_data()


def load_data(path=DATA_PATH):
    # Load the dataset, add `city_id` and `log_revenue`. Returns a DataFrame with a 0..n-1 index
    df = pd.read_csv(path)

    unknown = set(df["city"]) - set(CITIES)
    if unknown:
        raise ValueError(f"Unknown cities in data: {unknown}")

    df.insert(df.columns.get_loc("city") + 1, "city_id", df["city"].map(CITY_IDS).astype(int))
    
    df["log_revenue"] = np.log(df["annual_revenue_usd"])
    return df.reset_index(drop=True)


def get_X_y(df, task, one_hot=True):
    """
    Return (X, y, groups) for task "clf" (high_demand) or "reg" (log_revenue).

    X holds only the launch-time features. With one_hot=True, property_type is
    turned into 4 fixed 0/1 columns, this uses a fixed category list.
    """
    if task not in ("clf", "reg"):
        raise ValueError('task must be "clf" or "reg"')

    X = df[FEATURES].copy()
    if one_hot:
        X["property_type"] = pd.Categorical(X["property_type"],
                                            categories=PROPERTY_TYPES)
        X = pd.get_dummies(X, columns=["property_type"], prefix="pt",
                           prefix_sep="_", dtype=int)
    y = df[TARGET_CLF if task == "clf" else TARGET_REG]
    groups = df[GROUP_COL]
    return X, y, groups

def outer_splits(df):
    # leave one city out (12 folds), deterministic
    for train_idx, test_idx in LeaveOneGroupOut().split(df, groups=df[GROUP_COL]):
        yield df["city"].iloc[test_idx[0]], train_idx, test_idx


def inner_cv(n_splits=None):
    # n_splits=None -> leave one city out over the 11 training cities (11 folds).
    # n_splits=k    -> GroupKFold with k folds (cheaper, 2-3 cities per fold).
    if n_splits is None:
        return LeaveOneGroupOut()
    return GroupKFold(n_splits=n_splits)
    

def random_splits(df, task="clf", n_splits=12, seed=SEED):
    if task == "clf":
        cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
        yield from cv.split(df, df[TARGET_CLF])
    else:
        cv = KFold(n_splits=n_splits, shuffle=True, random_state=seed)
        yield from cv.split(df)


def split_summary(df):
    # One row per outer fold
    rows = []
    for city, tr, te in outer_splits(df):
        rows.append({
            "test_city": city,
            "n_train": len(tr),
            "n_test": len(te),
            "train_high_demand_rate": df[TARGET_CLF].iloc[tr].mean(),
            "test_high_demand_rate": df[TARGET_CLF].iloc[te].mean(),
        })
    return pd.DataFrame(rows).round(3)