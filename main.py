"""
=============================================================================
 MUSIC LISTENING DATA — LISTENER SEGMENTATION & REVENUE DRIVER ANALYSIS
=============================================================================
 Dataset : "Music Listening Data (~500k Users)" by Gabriel Kahen (Kaggle)
 Objective:
   1. Segment listeners using K-Means Clustering to identify behavioural
      cohorts (casual, moderate, power listeners).
   2. Predict streaming revenue drivers using Linear Regression to
      understand which user-level features maximise revenue.

 Business context:
   - Streaming platforms earn per-play royalties; understanding which
     listener segments drive the most plays (and therefore revenue) is
     central to pricing strategy, content acquisition, and retention.
   - Demand theory tells us that heavy consumers exhibit inelastic demand
     for the service, making them ideal targets for premium-tier pricing.
   - Customer Lifetime Value (CLV) is directly proportional to engagement
     intensity; segmentation lets us quantify CLV per cluster.

 Author  : Armaan Mulani
 Date    : February 2026
 Python  : 3.10+
=============================================================================
"""

# ──────────────────────────────────────────────────────────────────────────────
# 0 · IMPORTS
# ──────────────────────────────────────────────────────────────────────────────
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_squared_error

# Reproducibility
RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)

# Plot aesthetics
sns.set_style("whitegrid")
plt.rcParams.update({
    "figure.dpi": 120,
    "axes.titlesize": 13,
    "axes.labelsize": 11,
    "font.size": 10,
})


# ──────────────────────────────────────────────────────────────────────────────
# 1 · DATA LOADING
# ──────────────────────────────────────────────────────────────────────────────
print("=" * 72)
print(" STEP 1 — DATA LOADING")
print("=" * 72)

import kagglehub
from kagglehub import KaggleDatasetAdapter

# The dataset contains 4 CSV files:
#   users.csv, user_top_tracks.csv, user_top_artists.csv, user_top_albums.csv
# We load user_top_tracks.csv — it has per-user, per-track playcount data
# which is ideal for aggregation, clustering, and revenue modelling.

df = kagglehub.load_dataset(
    KaggleDatasetAdapter.PANDAS,
    "gabrielkahen/music-listening-data-500k-users",
    "user_top_tracks.csv",
)

print(f"  ✓ Loaded 'user_top_tracks.csv' from Kaggle (online)")

# Standardise column names to lowercase with underscores for consistency
df.columns = (
    df.columns
    .str.strip()
    .str.lower()
    .str.replace(r"[^a-z0-9]+", "_", regex=True)
    .str.strip("_")
)

print(f"  Raw shape : {df.shape}")
print(f"  Columns   : {list(df.columns)}")
print()


# ──────────────────────────────────────────────────────────────────────────────
# 2 · DATA PREPARATION
# ──────────────────────────────────────────────────────────────────────────────
# The dataset has one row per user × track (top 50 tracks per user), with a
# `playcount` column.  We aggregate to the user level for modelling.
# ──────────────────────────────────────────────────────────────────────────────
print("=" * 72)
print(" STEP 2 — DATA PREPARATION")
print("=" * 72)

# --- 2a. Column mapping (known schema) --------------------------------------
# Columns: user_id, rank, track_name, artist_name, playcount, mbid
user_col      = "user_id"
track_col     = "track_name"
playcount_col = "playcount"

print(f"  User column      : {user_col}")
print(f"  Track column     : {track_col}")
print(f"  Playcount column : {playcount_col}")

# --- 2b. Remove duplicates --------------------------------------------------
initial_rows = len(df)
df.drop_duplicates(inplace=True)
print(f"  Duplicates removed : {initial_rows - len(df):,}")

# --- 2c. Handle missing values ----------------------------------------------
missing_before = df.isnull().sum().sum()
df.dropna(subset=[user_col], inplace=True)                    # user_id must exist
df[track_col] = df[track_col].fillna("unknown")               # fill missing tracks
df[playcount_col] = pd.to_numeric(df[playcount_col], errors="coerce").fillna(0)
missing_after = df.isnull().sum().sum()
print(f"  Missing values handled : {missing_before - missing_after:,} resolved")

# --- 2d. Feature engineering — aggregate to user level -----------------------
# Each row = one track entry for a user (top-50 list).  We sum playcounts,
# count unique tracks, and derive average plays per track.

user_features = (
    df.groupby(user_col)
    .agg(
        total_playcount         = (playcount_col, "sum"),
        average_playcount       = (playcount_col, "mean"),
        number_of_unique_tracks = (track_col, "nunique"),
    )
    .reset_index()
)

# Rename the user column for clarity downstream
user_features.rename(columns={user_col: "user_id"}, inplace=True)

print(f"\n  user_features shape : {user_features.shape}")
print(user_features.head(10).to_string(index=False))
print()


# ──────────────────────────────────────────────────────────────────────────────
# 3 · EXPLORATORY DATA ANALYSIS (EDA)
# ──────────────────────────────────────────────────────────────────────────────
print("=" * 72)
print(" STEP 3 — EXPLORATORY DATA ANALYSIS")
print("=" * 72)

# --- 3a. Summary statistics --------------------------------------------------
numeric_cols = ["total_playcount", "average_playcount", "number_of_unique_tracks"]
summary = user_features[numeric_cols].describe().round(2)
print("\n  Summary Statistics:\n")
print(summary.to_string())
print()

# --- 3b. Distribution of total_playcount ------------------------------------
fig, ax = plt.subplots(figsize=(8, 4))
sns.histplot(
    user_features["total_playcount"],
    bins=60,
    kde=True,
    color="#4C72B0",
    edgecolor="white",
    ax=ax,
)
ax.set_title("Distribution of Total Play Count per User")
ax.set_xlabel("Total Play Count")
ax.set_ylabel("Number of Users")
plt.tight_layout()
plt.savefig("fig1_playcount_distribution.png", bbox_inches="tight")
plt.show()

# --- 3c. Correlation heatmap ------------------------------------------------
fig, ax = plt.subplots(figsize=(6, 5))
corr = user_features[numeric_cols].corr()
sns.heatmap(
    corr,
    annot=True,
    fmt=".2f",
    cmap="coolwarm",
    linewidths=0.5,
    square=True,
    ax=ax,
)
ax.set_title("Feature Correlation Heatmap")
plt.tight_layout()
plt.savefig("fig2_correlation_heatmap.png", bbox_inches="tight")
plt.show()

print("  Figures saved: fig1_playcount_distribution.png, fig2_correlation_heatmap.png\n")


# ──────────────────────────────────────────────────────────────────────────────
# 4 · K-MEANS CLUSTERING — LISTENER SEGMENTATION
# ──────────────────────────────────────────────────────────────────────────────
# WHY SEGMENTATION?
# ------------------
# Revenue optimisation requires differential treatment of listener cohorts:
#   • High-engagement clusters (power listeners) represent the highest
#     Customer Lifetime Value (CLV).  They warrant premium retention
#     campaigns and exclusive content deals.
#   • Low-engagement clusters may be price-sensitive; freemium or ad-
#     supported tiers can maximise total revenue from this group.
#   • Understanding cluster composition informs demand-side pricing:
#     inelastic heavy users justify higher subscription prices, while
#     elastic casual users are better served with lower price points
#     to avoid churn (first-degree price discrimination in practice).
# ──────────────────────────────────────────────────────────────────────────────
print("=" * 72)
print(" STEP 4 — K-MEANS CLUSTERING (LISTENER SEGMENTATION)")
print("=" * 72)

# --- 4a. Feature scaling -----------------------------------------------------
scaler = StandardScaler()
X_scaled = scaler.fit_transform(user_features[numeric_cols])

# --- 4b. Elbow Method — determine optimal k ----------------------------------
K_RANGE = range(1, 11)
inertias = []

for k in K_RANGE:
    km = KMeans(n_clusters=k, n_init=10, random_state=RANDOM_STATE)
    km.fit(X_scaled)
    inertias.append(km.inertia_)

fig, ax = plt.subplots(figsize=(7, 4))
ax.plot(K_RANGE, inertias, marker="o", linewidth=2, color="#DD8452")
ax.set_title("Elbow Method — Optimal Number of Clusters")
ax.set_xlabel("Number of Clusters (k)")
ax.set_ylabel("Inertia (Within-Cluster Sum of Squares)")
ax.set_xticks(list(K_RANGE))
plt.tight_layout()
plt.savefig("fig3_elbow_method.png", bbox_inches="tight")
plt.show()

# --- 4c. Silhouette Score validation -----------------------------------------
# To avoid long compute times on the full dataset we evaluate silhouette
# on a random subset (max 20k samples).  This still gives a reliable
# indication of cluster cohesion without waiting minutes.
SAMPLE_SIZE = 20000
if X_scaled.shape[0] > SAMPLE_SIZE:
    idx = np.random.choice(X_scaled.shape[0], SAMPLE_SIZE, replace=False)
    X_sil = X_scaled[idx]
else:
    X_sil = X_scaled

sil_scores = {}
for k in range(2, 11):
    print(f"  computing silhouette for k={k}...")
    km = KMeans(n_clusters=k, n_init=10, random_state=RANDOM_STATE)
    labels = km.fit_predict(X_sil)
    sil_scores[k] = silhouette_score(X_sil, labels)

print("\n  Silhouette Scores (sampled):")
for k, score in sil_scores.items():
    print(f"    k = {k:2d}  →  {score:.4f}")

optimal_k = max(sil_scores, key=sil_scores.get)
print(f"\n  ✓ Optimal k (highest silhouette score on sample) = {optimal_k}")

# --- 4d. Train final K-Means model -------------------------------------------
kmeans_final = KMeans(
    n_clusters=optimal_k,
    n_init=10,
    random_state=RANDOM_STATE,
)
user_features["cluster"] = kmeans_final.fit_predict(X_scaled)

# --- 4e. Cluster-wise summary statistics -------------------------------------
cluster_summary = (
    user_features
    .groupby("cluster")[numeric_cols]
    .agg(["mean", "median", "count"])
    .round(2)
)

print("\n  Cluster-wise Summary Statistics:\n")
print(cluster_summary.to_string())
print()

# Interpretation helper
cluster_means = user_features.groupby("cluster")["total_playcount"].mean()
high_cluster = cluster_means.idxmax()
low_cluster  = cluster_means.idxmin()

print(f"  ▸ Cluster {high_cluster} = Power Listeners  (highest avg playcount)")
print(f"    → These users have the highest CLV and represent the core revenue")
print(f"      base.  Retention campaigns, loyalty rewards, and early-access")
print(f"      content should target this segment to reduce churn risk.")
print()
print(f"  ▸ Cluster {low_cluster} = Casual Listeners  (lowest avg playcount)")
print(f"    → Engagement uplift strategies (personalised playlists, push")
print(f"      notifications) can shift these users toward higher tiers,")
print(f"      increasing marginal revenue per user.")
print()

# --- 4f. Cluster scatter plot ------------------------------------------------
fig, ax = plt.subplots(figsize=(8, 6))
scatter = ax.scatter(
    user_features["total_playcount"],
    user_features["number_of_unique_tracks"],
    c=user_features["cluster"],
    cmap="viridis",
    alpha=0.5,
    s=12,
    edgecolors="none",
)
ax.set_title("Listener Segments — K-Means Clustering")
ax.set_xlabel("Total Play Count")
ax.set_ylabel("Number of Unique Tracks")
legend = ax.legend(
    *scatter.legend_elements(),
    title="Cluster",
    loc="upper right",
)
ax.add_artist(legend)
plt.tight_layout()
plt.savefig("fig4_cluster_scatter.png", bbox_inches="tight")
plt.show()
print("  Figure saved: fig4_cluster_scatter.png\n")


# ──────────────────────────────────────────────────────────────────────────────
# 5 · LINEAR REGRESSION — STREAMING REVENUE DRIVERS
# ──────────────────────────────────────────────────────────────────────────────
# REVENUE MODEL
# ──────────────────────────────────────────────────────────────────────────────
# Streaming services pay artists (and earn revenue) on a per-play basis.
# We estimate user-level revenue as:
#       estimated_revenue = total_playcount × $0.02
#
# The regression quantifies which user-level behavioural features most
# strongly predict revenue, enabling the platform to:
#   • Forecast lifetime revenue per cohort (CLV estimation).
#   • Optimise content-acquisition spend toward genres / artists that
#     drive plays in the highest-revenue segments.
#   • Inform pricing strategy: if average_playcount (engagement depth)
#     is a stronger driver than breadth (unique tracks), the platform
#     should invest in repeat-listen features (e.g., smart shuffle,
#     radio stations) rather than catalogue expansion.
# ──────────────────────────────────────────────────────────────────────────────
print("=" * 72)
print(" STEP 5 — LINEAR REGRESSION (REVENUE DRIVERS)")
print("=" * 72)

REVENUE_PER_PLAY = 0.02  # USD

user_features["estimated_revenue"] = (
    user_features["total_playcount"] * REVENUE_PER_PLAY
)

# Feature matrix and target vector
feature_cols = ["total_playcount", "average_playcount", "number_of_unique_tracks"]
X = user_features[feature_cols]
y = user_features["estimated_revenue"]

# --- 5a. Train-test split (80 / 20) -----------------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.20,
    random_state=RANDOM_STATE,
)

print(f"  Training samples : {len(X_train):,}")
print(f"  Testing samples  : {len(X_test):,}")

# --- 5b. Model training ------------------------------------------------------
lr_model = LinearRegression()
lr_model.fit(X_train, y_train)

# --- 5c. Predictions & evaluation --------------------------------------------
y_pred = lr_model.predict(X_test)

r2  = r2_score(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)

print(f"\n  Model Performance:")
print(f"    R² Score           : {r2:.6f}")
print(f"    Mean Squared Error : {mse:.6f}")
print()

# --- 5d. Feature coefficients ------------------------------------------------
coeff_df = pd.DataFrame({
    "Feature":     feature_cols,
    "Coefficient": lr_model.coef_,
}).sort_values("Coefficient", ascending=False, key=abs)

print("  Feature Coefficients (sorted by absolute magnitude):\n")
print(coeff_df.to_string(index=False))
print(f"\n  Intercept : {lr_model.intercept_:.6f}")
print()

# --- 5e. Coefficient bar chart -----------------------------------------------
fig, ax = plt.subplots(figsize=(7, 4))
colors = ["#55A868" if c > 0 else "#C44E52" for c in coeff_df["Coefficient"]]
ax.barh(coeff_df["Feature"], coeff_df["Coefficient"], color=colors, edgecolor="white")
ax.set_title("Linear Regression — Feature Coefficients")
ax.set_xlabel("Coefficient Value")
ax.axvline(0, color="grey", linewidth=0.8, linestyle="--")
plt.tight_layout()
plt.savefig("fig5_lr_coefficients.png", bbox_inches="tight")
plt.show()
print("  Figure saved: fig5_lr_coefficients.png\n")

# --- 5f. Actual vs Predicted scatter -----------------------------------------
fig, ax = plt.subplots(figsize=(6, 6))
ax.scatter(y_test, y_pred, alpha=0.3, s=8, color="#4C72B0", edgecolors="none")
lims = [min(y_test.min(), y_pred.min()), max(y_test.max(), y_pred.max())]
ax.plot(lims, lims, "r--", linewidth=1, label="Perfect prediction")
ax.set_title("Actual vs Predicted Revenue")
ax.set_xlabel("Actual Revenue (USD)")
ax.set_ylabel("Predicted Revenue (USD)")
ax.legend()
plt.tight_layout()
plt.savefig("fig6_actual_vs_predicted.png", bbox_inches="tight")
plt.show()
print("  Figure saved: fig6_actual_vs_predicted.png\n")


# ──────────────────────────────────────────────────────────────────────────────
# 6 · BUSINESS INTERPRETATION
# ──────────────────────────────────────────────────────────────────────────────
print("=" * 72)
print(" STEP 6 — BUSINESS INTERPRETATION & STRATEGIC INSIGHTS")
print("=" * 72)

top_feature = coeff_df.iloc[0]["Feature"]

interpretation = f"""
┌──────────────────────────────────────────────────────────────────────┐
│                   BUSINESS INTERPRETATION                            │
├──────────────────────────────────────────────────────────────────────┤
│                                                                      │
│  1. DEMAND THEORY                                                    │
│     ─────────────                                                    │
│     The clustering reveals distinct demand curves across listener     │
│     segments.  Power listeners exhibit inelastic demand — they will   │
│     continue streaming regardless of minor price increases.  Casual   │
│     listeners show elastic demand and are more likely to churn with   │
│     price hikes.  This heterogeneity is the foundation for tiered     │
│     pricing models (e.g., Free / Individual / Family / Student).     │
│                                                                      │
│  2. REVENUE MAXIMISATION                                             │
│     ─────────────────────                                            │
│     The strongest revenue predictor is '{top_feature}'.
│     Maximising this metric through product features (personalised     │
│     recommendations, autoplay, curated playlists) directly increases  │
│     per-user revenue.  Revenue = f(engagement), so any investment     │
│     that raises engagement depth yields proportional revenue gains.   │
│                                                                      │
│  3. CUSTOMER LIFETIME VALUE (CLV)                                    │
│     ─────────────────────────────                                    │
│     CLV = (Average Revenue per Period) × (Retention Period).          │
│     Cluster {high_cluster} (power listeners) has the highest per-period
│     revenue; extending their retention by even one month yields a     │
│     disproportionate CLV increase.  Targeted retention spending on    │
│     this cluster has the best ROI.                                    │
│                                                                      │
│  4. PRICING STRATEGY                                                 │
│     ─────────────────                                                │
│     First-degree price discrimination is impractical, but third-      │
│     degree discrimination (segment-based pricing) is standard.        │
│     The clusters map directly to pricing tiers:                       │
│       • Power listeners   → Premium tier ($9.99–$14.99/mo)           │
│       • Moderate listeners → Standard tier ($4.99–$6.99/mo)          │
│       • Casual listeners   → Free / ad-supported tier                │
│     This captures maximum consumer surplus without driving churn.     │
│                                                                      │
│  5. RISK SEGMENTATION                                                │
│     ────────────────────                                              │
│     Churn risk is inversely correlated with engagement intensity.     │
│     Casual listeners are the highest churn-risk segment.  Proactive   │
│     interventions (free trials of premium features, onboarding        │
│     nudges) should be concentrated here.  Power listeners are low-    │
│     churn but high-loss if they do leave — monitoring engagement      │
│     drops in this cohort is critical for early-warning systems.       │
│                                                                      │
└──────────────────────────────────────────────────────────────────────┘
"""

print(interpretation)


# ──────────────────────────────────────────────────────────────────────────────
# 7 · FINAL SUMMARY TABLE
# ──────────────────────────────────────────────────────────────────────────────
print("=" * 72)
print(" STEP 7 — FINAL SUMMARY")
print("=" * 72)

print(f"""
  Dataset rows (raw)          : {initial_rows:,}
  Users analysed              : {len(user_features):,}
  Optimal clusters (k)        : {optimal_k}
  Best silhouette score       : {sil_scores[optimal_k]:.4f}
  Linear Regression R²        : {r2:.6f}
  Linear Regression MSE       : {mse:.6f}
  Top revenue driver          : {top_feature}
  Revenue per play assumed    : ${REVENUE_PER_PLAY}

  Figures generated:
    1. fig1_playcount_distribution.png
    2. fig2_correlation_heatmap.png
    3. fig3_elbow_method.png
    4. fig4_cluster_scatter.png
    5. fig5_lr_coefficients.png
    6. fig6_actual_vs_predicted.png
""")

print("=" * 72)
print(" ✓  PIPELINE COMPLETE")
print("=" * 72)
