tldr: always load the data through `esl_data.py`, dont use
outcome columns or `city` as features, and evaluate with `outer_splits()`

## Setup

run in powershell
py -3.13 -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt

Keep notebooks in the repo root so `import esl_data` resolves.

## Files


`data/stay_listings.csv` | Raw data, read-only.
`esl_data.py` | Loading, column groups, splits.
`01_data_preprocessing.ipynb` | Preprocessing and split design.

## Dataset

10k listings, 12 cities, no missing values, no duplicates.

`load_data()` returns the raw columns plus:
- `city_id`: fixed alphabetical code (Bangkok=0 … Tokyo=11), used as the split group
- `log_revenue = log(annual_revenue_usd)`: skew drops from 1.65 to −0.65

| Group | Columns | Constant |
|---|---|---|
| Features (14) | `property_type`, `bedrooms`, `bathrooms`, `guest_capacity`, `distance_center_km`, `price_per_night_usd`, `cleaning_fee_usd`, `superhost`, `host_response_rate`, `host_years`, `photo_count`, `amenities_count`, `instant_book`, `min_nights` | `FEATURES` |
| Host-related features | `superhost`, `host_response_rate`, `host_years` | |
| Outcomes (leakage) | `review_score`, `reviews_count`, `occupancy_rate_pct`, `annual_revenue_usd`, `log_revenue`, `high_demand` | `OUTCOME_COLS` |
| Targets | `high_demand` (occupancy >= 66.6%, global top 25%), `log_revenue` | `TARGET_CLF`, `TARGET_REG` |
| Group / ID | `city`, `city_id`, `listing_id` | |

`get_X_y(df, "clf" | "reg")` returns `(X, y, groups)`. `X` holds the 14 features, with
`property_type` one-hot encoded against a fixed category list, so there is no leakage.

## Rules

- Use the shared splits and `SEED = 42`.
- Never modify the CSV; derive variants in your notebook.

## Splits

All splits are grouped by city.

| Function | Use |
|---|---|
| `outer_splits(df)` | **Test.** Leave one city out, 12 folds. Yields `(test_city, train_idx, test_idx)` with positional indices. Deterministic. |
| `inner_cv()` / `inner_cv(k)` | **Validation/tuning** within the outer train set: `LeaveOneGroupOut` (11 folds) or `GroupKFold(k)`. Requires `groups=`. |
| `random_splits(df, task)` | Reference only: shuffled  12-fold that ignores cities. Use it to measure the unseen city gap. |
| `split_summary(df)` | Per-fold sizes and `high_demand` rates. |

```python
from esl_data import load_data, get_X_y, outer_splits, inner_cv

df = load_data()
X, y, groups = get_X_y(df, "clf")

scores = {}
for city, tr, te in outer_splits(df):
    search = GridSearchCV(pipe, grid, cv=inner_cv(), scoring="roc_auc")
    search.fit(X.iloc[tr], y.iloc[tr], groups=groups.iloc[tr])
    scores[city] = roc_auc_score(y.iloc[te], search.predict_proba(X.iloc[te])[:, 1])
```

Every model is scored on the same 12 cities, so compare models with paired tests on the per-city scores.