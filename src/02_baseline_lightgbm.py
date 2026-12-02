import pandas as pd
import numpy as np
import json
import zipfile

# 1) Define file path
TRAIN_PATH = "train.json"   # if the file is in the same folder as this .py

# 2) Read training data
train_df = pd.read_json(TRAIN_PATH)

# 3) Basic info outputs (for control)
print("Train shape (rows, cols):", train_df.shape)
print("\nFirst 5 rows:")
print(train_df.head())

print("\nColumn names:")
print(train_df.columns.tolist())

# 4) Check target variable
if "occupancy" in train_df.columns:
    print("\n'occupancy' variable statistics:")
    print(train_df["occupancy"].describe())
else:
    print("\nWARNING: 'occupancy' column not found in train data!")

# 5) Check missing value ratios
print("\nMissing value ratios (first 20 columns):")
missing_ratio = train_df.isna().mean().sort_values(ascending=False)
print(missing_ratio.head(20))


# 6) Hyperparameter Tuning:

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, FunctionTransformer
from sklearn.impute import SimpleImputer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import mean_absolute_error
from lightgbm import LGBMRegressor

# Basic feature engineering
def add_interactions(df):
    out = df.copy()
    # rating * num_reviews
    out["rating_x_reviews"] = out["rating"].fillna(0) * out["num_reviews"].fillna(0)
    # log1p transformations
    for col in ["num_reviews", "min_nights", "guests", "beds"]:
        out[f"log1p_{col}"] = np.log1p(out[col].fillna(0))
    return out

# Column lists
numeric_cols = ["lat", "lon", "rooms", "bathrooms", "beds",
                "min_nights", "num_reviews", "rating", "guests"]
categorical_cols = ["room_type", "listing_type", "cancellation", "host"]
text_col = "facilities"

# Create missing columns if needed
for c in numeric_cols + categorical_cols + [text_col]:
    if c not in train_df.columns:
        train_df[c] = np.nan

extra_numeric = ["rating_x_reviews", "log1p_num_reviews",
                 "log1p_min_nights", "log1p_guests", "log1p_beds"]
all_numeric = numeric_cols + extra_numeric
all_categorical = categorical_cols

# Preprocessing pipeline
numeric_pipe = Pipeline([
    ("imputer", SimpleImputer(strategy="median"))
])

categorical_pipe = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("onehot", OneHotEncoder(handle_unknown="ignore"))
])

text_pipe = Pipeline([
    ("imputer", SimpleImputer(strategy="constant", fill_value="")),
    ("squeeze", FunctionTransformer(lambda x: x.squeeze(), validate=False)),
    ("tfidf", TfidfVectorizer(min_df=5, ngram_range=(1, 2)))
])

pre = ColumnTransformer([
    ("num", numeric_pipe, all_numeric),
    ("cat", categorical_pipe, all_categorical),
    ("txt", text_pipe, [text_col]),
])

# Train/validation split
X_train, X_val, y_train, y_val = train_test_split(
    train_df, train_df["occupancy"], test_size=0.2, random_state=42
)

# Very simple manual tuning: only 4 combinations
param_list = [
    {"num_leaves": 31, "learning_rate": 0.05},
    {"num_leaves": 63, "learning_rate": 0.05},
    {"num_leaves": 31, "learning_rate": 0.03},
    {"num_leaves": 63, "learning_rate": 0.03},
]

best_mae = None
best_params = None
best_model = None

for params in param_list:
    print("\nTrying:", params)

    model = LGBMRegressor(
        random_state=42,
        n_estimators=400,
        min_child_samples=20,
        subsample=0.8,
        colsample_bytree=0.8,
        verbose=-1,   # suppress log spam
        **params
    )

    pipe = Pipeline([
        ("fe", FunctionTransformer(add_interactions, validate=False)),
        ("pre", pre),
        ("model", model),
    ])

    pipe.fit(X_train, y_train)
    val_pred = pipe.predict(X_val)
    val_mae = mean_absolute_error(y_val, val_pred)

    print(f"MAE: {val_mae:.5f}")

    if (best_mae is None) or (val_mae < best_mae):
        best_mae = val_mae
        best_params = params
        best_model = pipe

print("\nBest parameters:", best_params)
print(f"Best Validation MAE: {best_mae:.5f}")

# 7) Train a NEW model on the entire training data with best params
print("\nTraining new model with best parameters on the entire training data.")

final_model = LGBMRegressor(
    random_state=42,
    n_estimators=400,
    min_child_samples=20,
    subsample=0.8,
    colsample_bytree=0.8,
    verbose=-1,
    **best_params
)

final_pipe = Pipeline([
    ("fe", FunctionTransformer(add_interactions, validate=False)),
    ("pre", pre),
    ("model", final_model),
])

final_pipe.fit(train_df, train_df["occupancy"])

# Read test data
TEST_PATH = "test.json"
test_df = pd.read_json(TEST_PATH).reset_index(drop=True)

# Ensure missing columns exist here as well
for c in numeric_cols + categorical_cols + [text_col]:
    if c not in test_df.columns:
        test_df[c] = np.nan

# Predict
test_pred = final_pipe.predict(test_df)
test_pred = np.clip(test_pred, 0.0, 1.0)

# Build list of dictionaries with only "occupancy"
pred_list = [{"occupancy": float(p)} for p in test_pred]

# Save predicted.json
with open("predicted.json", "w") as f:
    json.dump(pred_list, f)

# Zip it as submission.zip
with zipfile.ZipFile("submission.zip", "w", zipfile.ZIP_DEFLATED) as zipf:
    zipf.write("predicted.json")

print("\nPredictions saved to predicted.json and zipped as submission.zip.")
