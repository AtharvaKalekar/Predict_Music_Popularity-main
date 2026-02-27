"""Streamlit dashboard for listener segmentation & revenue prediction.

Usage:
    streamlit run app.py

The app reloads models on each start; for production you could persist
models to disk after training.
"""

import streamlit as st
import pandas as pd
import numpy as np
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression

# keep constants consistent with pipeline
REVENUE_PER_PLAY = 0.02

@st.cache_data
def load_and_prepare():
    import kagglehub
    from kagglehub import KaggleDatasetAdapter

    df = kagglehub.load_dataset(
        KaggleDatasetAdapter.PANDAS,
        "gabrielkahen/music-listening-data-500k-users",
        "user_top_tracks.csv",
    )

    df.columns = (
        df.columns
        .str.strip()
        .str.lower()
        .str.replace(r"[^a-z0-9]+", "_", regex=True)
        .str.strip("_")
    )
    df = df.drop_duplicates()
    df = df.dropna(subset=["user_id"])
    df["playcount"] = pd.to_numeric(df["playcount"], errors="coerce").fillna(0)

    user_features = (
        df.groupby("user_id")
        .agg(
            total_playcount=("playcount", "sum"),
            average_playcount=("playcount", "mean"),
            number_of_unique_tracks=("track_name", "nunique"),
        )
        .reset_index()
    )
    user_features["estimated_revenue"] = user_features["total_playcount"] * REVENUE_PER_PLAY
    return user_features

@st.cache_data
def train_models(features_df):
    # fit scaler + clustering on the feature matrix
    X = features_df[["total_playcount", "average_playcount", "number_of_unique_tracks"]]
    scaler = StandardScaler().fit(X)
    Xs = scaler.transform(X)

    kmeans = KMeans(n_clusters=3, random_state=42, n_init=10).fit(Xs)
    # assign cluster labels back to the dataframe for statistics
    features_df = features_df.copy()
    features_df["cluster"] = kmeans.predict(Xs)

    # train regression on original (unscaled) features
    lr = LinearRegression().fit(X, features_df["estimated_revenue"])
    return scaler, kmeans, lr, features_df

st.title("🎵 Music Listener Segmentation & Revenue Dashboard")

st.markdown("""
This interactive dashboard allows you to explore listener segments and
predict estimated revenue based on user-level playcount features.
""")

# load data and models
user_features = load_and_prepare()
scaler, kmeans, lr, user_features = train_models(user_features)

st.sidebar.header("New user input")
total = st.sidebar.number_input("Total playcount", min_value=0, value=1000)
avg = st.sidebar.number_input("Average playcount per track", min_value=0.0, value=20.0)
unique = st.sidebar.number_input("Unique tracks", min_value=1, value=50)

new = pd.DataFrame({
    "total_playcount": [total],
    "average_playcount": [avg],
    "number_of_unique_tracks": [unique],
})

# clustering prediction
new_scaled = scaler.transform(new)
cluster_label = kmeans.predict(new_scaled)[0]
revenue_pred = lr.predict(new)[0]

st.subheader("Predicted cluster & revenue")
st.write(f"Cluster assignment: **{cluster_label}**")
st.write(f"Estimated monthly revenue: **${revenue_pred:.2f}**")

# show segment statistics with interactive selection
st.subheader("Cluster statistics")
cluster_stats = user_features.groupby("cluster")[
    ["total_playcount", "average_playcount", "estimated_revenue"]
].mean()
selected_cluster = st.selectbox("Select cluster to inspect", sorted(cluster_stats.index.tolist()))
st.write(cluster_stats.loc[[selected_cluster]])

# cluster distribution chart
st.subheader("Cluster distribution")
cluster_counts = user_features["cluster"].value_counts().sort_index()
st.bar_chart(cluster_counts)

# scatter plot of users colored by cluster
st.subheader("User feature scatter (total vs unique tracks)")
import plotly.express as px
fig = px.scatter(
    user_features,
    x="total_playcount",
    y="number_of_unique_tracks",
    color="cluster",
    hover_data=["average_playcount", "estimated_revenue"],
    title="Listener segments",
)
# highlight new point
fig.add_scatter(x=[total], y=[unique], mode="markers", marker=dict(size=12, color="black", symbol="x"), name="New user")
st.plotly_chart(fig, use_container_width=True)

st.markdown("---")
# display generated analysis figures (if present)
import os
from PIL import Image

st.subheader("Analysis figures")
fig_files = [
    "fig1_playcount_distribution.png",
    "fig2_correlation_heatmap.png",
    "fig3_elbow_method.png",
    "fig4_cluster_scatter.png",
    "fig5_lr_coefficients.png",
    "fig6_actual_vs_predicted.png",
]

for f in fig_files:
    if os.path.exists(f):
        try:
            img = Image.open(f)
            st.image(img, caption=f, use_column_width=True)
        except Exception:
            st.write(f"Unable to display {f}")
    else:
        st.info(f"Figure not found: {f} — run main.py to generate analysis figures")
st.markdown("*Note: models are re-trained on-the-fly when the app starts.*")
