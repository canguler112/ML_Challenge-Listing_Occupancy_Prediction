import json
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.model_selection import KFold, RandomizedSearchCV
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, FunctionTransformer
from sklearn.feature_extraction.text import TfidfVectorizer

from lightgbm import LGBMRegressor


# ============================================================
# LOAD DATA
# ============================================================
TRAIN_PATH = "train.json"
TEST_PATH = "test.json"

train_df = pd.read_json(TRAIN_PATH, orient="records")
test_df = pd.read_json(TEST_PATH, orient="records")

y = train_df["occupancy"]
X = train_df.drop(columns=["occupancy"])


# ============================================================
# FEATURE FUNCTIONS
# ============================================================
def add_features(df):
    df = df.copy()

    # Extra features if num_reviews and rating exist
    if "num_reviews" in df.columns:
        df["log_num_reviews"] = np.log1p(df["num_reviews"])
    if "rating" in df.columns and "log_num_reviews" in df.columns:
        df["rating_x_log_reviews"] = df["rating"] * df["log_num_reviews"]

    return df


# Keep DataFrame structure inside the Pipeline
feat_adder = FunctionTransformer(add_features, validate=False)


# ============================================================
# COLUMN GROUPS (AFTER add_features)
# ============================================================
X_with_feats = add_features(X)

# Use description as text column if it exists
text_cols = [c for c in ["description"] if c in X_with_feats.columns]

numeric_cols = [
    c for c in X_with_feats.columns
    if X_with_feats[c].dtype != "object" and c not in text_cols
]

categorical_cols = [
    c for c in X_with_feats.columns
    if X_with_feats[c].dtype == "object" and c not in text_cols
]


# ============================================================
# PREPROCESSOR
# ============================================================
transformers = [
    ("num", "passthrough", numeric_cols),
    ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_cols),
]

# Add text transformer only if a real text column exists
if text_cols:
    transformers.append(
        (
            "text",
            TfidfVectorizer(
                ngram_range=(1, 2),
                max_features=10000,
                min_df=3,
                sublinear_tf=True,
            ),
            text_cols[0],  # single text column (e.g., "description")
        )
    )

preprocessor = ColumnTransformer(
    transformers=transformers,
    remainder="drop"
)


# ============================================================
# LGBM + PIPELINE
# ============================================================
base_model = LGBMRegressor(
    objective="regression",
    n_estimators=2000,
    random_state=42,
)

pipe = Pipeline(
    steps=[
        ("feat", feat_adder),
        ("prep", preprocessor),
        ("model", base_model),
    ]
)


# ============================================================
# PARAMETER SEARCH
# ============================================================
param_dist = {
    "model__num_leaves": [31, 63, 127],
    "model__learning_rate": [0.03, 0.05, 0.07],
    "model__min_child_samples": [10, 20, 40],
    "model__feature_fraction": [0.7, 0.9, 1.0],
    "model__bagging_fraction": [0.7, 0.9, 1.0],
    "model__bagging_freq": [0, 1],
    "model__lambda_l2": [0.0, 1.0, 5.0],
}

cv = KFold(n_splits=5, shuffle=True, random_state=42)

search = RandomizedSearchCV(
    estimator=pipe,
    param_distributions=param_dist,
    n_iter=20,
    scoring="neg_mean_absolute_error",
    cv=cv,
    verbose=1,
    n_jobs=-1,
    random_state=42,
)

search.fit(X, y)

best_pipe = search.best_estimator_

print("Best MAE (CV):", -search.best_score_)
print("Best params:", search.best_params_)


# ============================================================
# SECOND MODEL FOR SMALL ENSEMBLE
# ============================================================
base_model2 = LGBMRegressor(
    objective="regression",
    n_estimators=2000,
    random_state=99,  # different random_state
)

pipe2 = Pipeline(
    steps=[
        ("feat", feat_adder),
        ("prep", preprocessor),
        ("model", base_model2),
    ]
)

# Extract only the model parameters
model_params = {
    k: v for k, v in search.best_params_.items() if k.startswith("model__")
}
pipe2.set_params(**model_params)

pipe2.fit(X, y)


# ============================================================
# FINAL PREDICTION (ENSEMBLE)
# ============================================================
test_pred1 = best_pipe.predict(test_df)
test_pred2 = pipe2.predict(test_df)

final_pred = (test_pred1 + test_pred2) / 2.0
final_pred = np.clip(final_pred, 0.0, 1.0)


# ============================================================
# WRITE predicted.json
# ============================================================
pred_list = [{"occupancy": float(p)} for p in final_pred]

with open("predicted.json", "w") as f:
    json.dump(pred_list, f, indent=2)


# ============================================================
# ZIP FILE
# ============================================================
with zipfile.ZipFile("submission.zip", "w", zipfile.ZIP_DEFLATED) as zipf:
    zipf.write("predicted.json")

print("Done! submission.zip created successfully.")
