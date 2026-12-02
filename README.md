# ML Challenge – Listing Occupancy Prediction

Tilburg University, MSc Data Science & Society, Machine Learning course challenge (Nov 2025).

**Task:** predict the occupancy rate (0–1) of short-term rental listings from their attributes. Submissions were scored by mean absolute error (MAE).

## Data

Each listing has:
- **Location:** lat, lon
- **Size:** rooms, bathrooms, beds, guests
- **Booking terms:** min_nights, cancellation policy
- **Reviews:** num_reviews, rating
- **Type:** room type, listing type
- **Free text:** facilities, description

The course dataset is not included in this repository.

## Approach

| Script | Step |
|--------|------|
| `src/01_eda.py` | Target distribution, numeric histograms, categorical counts |
| `src/02_baseline_lightgbm.py` | LightGBM baseline. Numeric + one-hot categorical + TF-IDF on facilities; small manual grid on a hold-out split |
| `src/03_final_lightgbm_ensemble.py` | Final model, described below |

The final model:
- **Feature engineering:** log review count, and rating × log reviews.
- **Preprocessing:** one-hot encoding for categoricals; TF-IDF (1–2-grams) on the listing description.
- **Tuning:** randomized search over LightGBM parameters with 5-fold CV, optimizing MAE.
- **Ensemble:** two LightGBM models with different seeds; predictions averaged and clipped to [0, 1].

## Run

Put the course's `train.json` and `test.json` in the repository root and run from there:

```bash
pip install -r requirements.txt
python src/03_final_lightgbm_ensemble.py   # writes predicted_2.json and submission_2.zip
```

## Tech

Python · pandas · scikit-learn · LightGBM · TF-IDF
