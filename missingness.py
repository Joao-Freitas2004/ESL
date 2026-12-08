import numpy as np
import pandas as pd

from sklearn.experimental import enable_iterative_imputer
from sklearn.impute import IterativeImputer, SimpleImputer

from esl_data import CITY_IDS, SEED, get_X_y, load_data

# possible columns that can have enforced missingness
MISSING_COLUMNS = ["price_per_night_usd", "cleaning_fee_usd", "photo_count", "amenities_count", "host_response_rate"]

"""
From Lecture 1:
    -> MCAR: choose listings randomly
    -> MAR: choose private rooms more often, using the observed property type
"""
MISSING_SCENARIOS = [("MCAR", 0.10), ("MCAR", 0.35), ("MAR", 0.35)]

# use 'reg' for regression or 'clf' for classification
def load_task(task):
    
    df = load_data()
    X, y, groups = get_X_y(df, task)

    # hide exactly the same values
    ids = pd.Index(df["listing_id"].to_numpy(), name="listing_id")
    if not ids.is_unique:
        raise ValueError("Expected one row per listing_id.")

    return df, X.set_axis(ids), y.set_axis(ids), groups.set_axis(ids)


def impute(method):
    if method == "median":
        return SimpleImputer(strategy="median")

    if method == "regression":
        return IterativeImputer(initial_strategy="median", skip_complete=False, max_iter=12, random_state=SEED) # max_iter = 12 for efficiency, but of course can be changed to higher values

    raise ValueError(f"Unknown imputation method: {method}")


def hide_values(X, city, part, mechanism, rate, repeat):
    
    result = X.copy()
    result[MISSING_COLUMNS] = result[MISSING_COLUMNS].astype(float)

    ids = X.index.sort_values()
    num_to_hide = round(rate * len(ids))

    probabilities = None
    if mechanism == "MAR":
        private_room = X.loc[ids, "pt_Private room"].to_numpy(dtype=bool)
        weights = np.where(private_room, 3.0, 1.0)
        probabilities = weights / weights.sum()

    for column_number, column in enumerate(MISSING_COLUMNS):
        rng = np.random.default_rng([
            SEED,
            CITY_IDS[city],
            0 if part == "train" else 1,
            0 if mechanism == "MCAR" else 1,
            repeat,
            column_number,
        ])

        # order and then replace the first num_to_hide elements with NaN values
        order = rng.choice(len(ids), size=len(ids), replace=False, p=probabilities)
        result.loc[ids.take(order[:num_to_hide]), column] = np.nan

    return result


def missing_versions(X_train, X_test, city, repeats=1): # repeats = 1 for efficiency
    for mechanism, rate in MISSING_SCENARIOS:
        for repeat in range(repeats):
            train_missing = hide_values(X_train, city, "train", mechanism, rate, repeat)
            test_missing = hide_values(X_test, city, "test", mechanism, rate, repeat)

            yield mechanism, rate, repeat, train_missing, test_missing