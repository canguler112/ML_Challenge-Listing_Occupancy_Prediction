import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

plt.style.use("ggplot")

# -----------------------------
# Train datasını oku
# -----------------------------
train_df = pd.read_json("train.json")

# Sayısal ve kategorik kolonları belirle
numeric_cols = train_df.select_dtypes(include=[np.number]).columns.tolist()
categorical_cols = train_df.select_dtypes(include=["object"]).columns.tolist()

# =============================================================
# 1) OCCUPANCY HISTOGRAMI
# =============================================================
plt.figure(figsize=(6,4))
train_df["occupancy"].hist(bins=30, edgecolor="black")
plt.title("Occupancy Distribution")
plt.xlabel("occupancy")
plt.ylabel("count")
plt.show()

# =============================================================
# 2) SAYISAL DEĞİŞKENLERİN HISTOGRAMLARI
# (occupancy hariç)
# =============================================================
for col in numeric_cols:
    if col != "occupancy":
        plt.figure(figsize=(6,4))
        train_df[col].dropna().hist(bins=30, edgecolor="black")
        plt.title(f"{col} Distribution")
        plt.xlabel(col)
        plt.ylabel("count")
        plt.show()

# =============================================================
# 3) SAYISAL DEĞİŞKENLER vs OCCUPANCY SCATTERPLOT
# =============================================================
for col in numeric_cols:
    if col != "occupancy":
        plt.figure(figsize=(6,4))
        plt.scatter(train_df[col], train_df["occupancy"], alpha=0.4)
        plt.title(f"{col} vs occupancy")
        plt.xlabel(col)
        plt.ylabel("occupancy")
        plt.show()

# =============================================================
# 4) KORELASYON HEATMAP
# =============================================================
plt.figure(figsize=(12,10))
corr = train_df[numeric_cols].corr()
sns.heatmap(corr, cmap="viridis", annot=False)
plt.title("Correlation Heatmap (Numeric Variables)")
plt.show()

# =============================================================
# 5) KATEGORİK KOLONLAR: BARPLOT (İlk 10 kategori)
# =============================================================
for col in categorical_cols:
    plt.figure(figsize=(7,4))
    train_df[col].value_counts().head(10).plot(kind="bar")
    plt.title(f"{col} - Top 10 Categories")
    plt.xlabel(col)
    plt.ylabel("frequency")
    plt.show()

# =============================================================
# 6) FACILITIES METİN ANALİZİ (Uzunluk dağılımı)
# =============================================================
if "facilities" in train_df.columns:
    fac_len = train_df["facilities"].astype(str).apply(len)

    plt.figure(figsize=(6,4))
    plt.hist(fac_len, bins=30, edgecolor="black")
    plt.title("Facilities Length Distribution")
    plt.xlabel("text length")
    plt.ylabel("count")
    plt.show()
