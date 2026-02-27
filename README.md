# Music Listening Data — Listener Segmentation & Revenue Driver Analysis

## Overview

This project analyses the **"Music Listening Data (~500k Users)"** dataset from Kaggle (by Gabriel Kahen) to:

1. **Segment listeners** using K-Means Clustering — identifying behavioural cohorts (casual, moderate, power listeners).
2. **Predict streaming revenue drivers** using Linear Regression — understanding which user-level features most strongly influence revenue.

## Dataset

- **Source:** [Kaggle — Music Listening Data (~500k Users)](https://www.kaggle.com/datasets/gabrielkahen/music-listening-data-500k-users)
- **Granularity:** One row per listen event (user × timestamp × track).
- **Size:** ~500,000 users, millions of listen events.

## Project Structure

```
Business_project/
├── main.py              # Full ML pipeline (data prep → EDA → clustering → regression)
├── requirements.txt     # Python dependencies
├── README.md            # This file
└── fig*.png             # Generated visualisations (created at runtime)
```

## Setup & Execution

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Configure Kaggle credentials

The script and notebook use `kagglehub` to download the dataset automatically.
Set your Kaggle API credentials:

```bash
export KAGGLE_USERNAME="your_username"
export KAGGLE_KEY="your_api_key"
```

Or place a `kaggle.json` file in `~/.kaggle/`.

### 3. Run the pipeline

```bash
python main.py
```

### 4. Google Colab

Open `music_analysis_colab.ipynb` in Google Colab (File → Upload notebook or
open from GitHub). All cells are runnable and download the data on the fly.

### 5. Streamlit Dashboard

Start the interactive app with:

```bash
streamlit run app.py
```

This will launch a web interface where you can input user-level features and
see cluster assignment and estimated revenue. The app trains models when it
starts and caches results for faster performance.

## Methodology

| Step | Technique | Purpose |
|------|-----------|---------|
| Data Preparation | Dedup, imputation, aggregation | Clean user-level feature matrix |
| EDA | Histograms, correlation heatmap | Understand feature distributions |
| Clustering | K-Means + Elbow + Silhouette | Behavioural listener segmentation |
| Regression | Linear Regression (OLS) | Identify revenue-driving features |

## Key Business Insights

- **Demand Theory:** Power listeners exhibit inelastic demand — ideal for premium pricing.
- **Revenue Maximisation:** Engagement depth (average plays per track) is a strong revenue predictor.
- **CLV:** High-engagement clusters have disproportionately high lifetime value.
- **Pricing Strategy:** Clusters map naturally to Free / Standard / Premium tiers.
- **Risk Segmentation:** Casual listeners are the highest churn-risk cohort.

## Output

The script generates six publication-ready figures and prints cluster summaries, regression coefficients, and a business interpretation to the console.

## Requirements

- Python 3.10+
- See `requirements.txt` for packages.

## License

Academic use — university mini-project submission.

## Images
![Fig1](fig1_playcount_distribution.png)
![Fig2](fig2_correlation_heatmap.png)
![Fig3](fig3_elbow_method.png)
![Fig4](fig4_cluster_scatter.png)
![Fig5](fig5_lr_coefficients.png)
![Fig6](fig6_actual_vs_predicted.png)