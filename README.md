# SmartCart Customer Segmentation System

[![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![uv](https://img.shields.io/badge/Package%20Manager-uv-DE5FE9)](https://docs.astral.sh/uv/)
[![scikit-learn](https://img.shields.io/badge/ML-scikit--learn-F7931E?logo=scikitlearn&logoColor=white)](https://scikit-learn.org/)
[![Streamlit](https://img.shields.io/badge/Dashboard-Streamlit-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io/)
[![License: MIT](https://img.shields.io/badge/License-MIT-EAB308.svg)](LICENSE)

![SmartCart Dashboard](assets/dashboard.png)

An end-to-end customer segmentation pipeline with an interactive **Royal Noir & Gold** Streamlit dashboard, built with **Python**, **uv**, **scikit-learn**, and **Plotly**. It processes customer records, engineers outlier-resistant behavioral features, selects the best clustering configuration via Silhouette Score, and supports real-time single-customer simulation in a dark, gold-accented interface.

<!-- After deploying, uncomment this line and replace the URL:
**[Live Demo → Launch SmartCart on Streamlit Cloud](https://YOUR-APP-URL.streamlit.app/)**
-->

---

## Features

- **Outlier-Resistant Feature Engineering** (`src/features.py`)
  - Normalizes column names and drops identifier columns (`ID`, `CustomerID`, `id`).
  - Derives `age` (18–95), `annual_income_k` (clipped to 5–200), and `spending_score` (0–100), plus behavioral ratios (`income_per_age`, `spending_intensity`), `total_purchases`, `recency`, `education`, and `marital_status`.
  - Applies `SimpleImputer` + `RobustScaler` (winsorized at ±5) to numeric features and `OneHotEncoder(handle_unknown="ignore")` to categorical features.

- **Automated Model Selection & Inference** (`src/features.py`, `src/train.py`)
  - Evaluates `KMeans` and `AgglomerativeClustering` across a range of cluster counts (`k`) using **Silhouette Score**, or uses a fixed `--k` when supplied.
  - Wraps the winning estimator in `NearestCentroidClusterer`, so `.predict()` works reliably on unseen records, and saves the pipeline to `models/segmentation_pipeline.joblib`.

- **Interactive Streamlit Dashboard** (`app.py`)
  - **Live Customer Simulator:** preset profiles and sliders for yearly income (\$k), spending level (0–100), total orders, age, days since last order, education, and marital status, with the segment card updating instantly.
  - **Dynamic Personas & Charts:** ranked segments, KPI summary cards, persona cards, a 2D map, a 3D view, group size and spend spread charts, a full numbers table, and custom CSV upload.

---

## How It Works

```text
Customer CSV (data/raw/customers.csv or UI CSV upload)
        │
        ▼
Feature Engineering & Preprocessing (src/features.py)
  • Numeric:     SimpleImputer + RobustScaler
  • Categorical: SimpleImputer + OneHotEncoder(handle_unknown="ignore")
        │
        ▼
Model Training & Selection (src/train.py)
  • Sweeps KMeans & AgglomerativeClustering via Silhouette Score (or fixed --k)
  • Wraps winner in NearestCentroidClusterer → models/segmentation_pipeline.joblib
        │
        ▼
Streamlit Dashboard (app.py)
  • Left panel: live customer simulator + preset archetypes
  • Main view: KPIs, persona cards, 2D/3D/distribution charts, summary table
```

---

## Dashboard Preview

![Customer Personas](assets/personas.png)

| 2D Segment Map | 3D View |
|---|---|
| ![2D Map](assets/segment-map.png) | ![3D View](assets/segment-3d.png) |

![Group Size and Spend Spread](assets/segment-spread.png)

---

## Project Structure

```text
smartcart-customer-segmentation/
├── .streamlit/
│   └── config.toml                     # Dark theme with gold accent
├── assets/                             # README screenshots
├── .gitignore                          # Ignores virtual envs, caches, raw data, and model artifacts
├── .python-version                     # Pinned Python version for uv
├── app.py                              # Streamlit dashboard, presets, simulator, and Plotly charts
├── LICENSE                             # MIT License
├── pyproject.toml                      # Dependencies and Ruff configuration
├── README.md                           # Project documentation
├── uv.lock                             # Locked dependency versions
├── data/
│   ├── processed/                      # Optional labeled exports (ignored by Git)
│   └── raw/
│       └── customers.csv               # Raw customer dataset (ignored by Git)
├── models/
│   └── segmentation_pipeline.joblib    # Trained pipeline artifact
└── src/
    ├── __init__.py
    ├── features.py                     # Feature engineering, preprocessor, NearestCentroidClusterer
    ├── train.py                        # CLI training script with Silhouette model selection
    └── customer_segmentation_app/
        └── __init__.py                 # Package marker
```

---

## Getting Started

### Prerequisites

- Python 3.11+
- [uv](https://docs.astral.sh/uv/) package manager

### 1. Clone the repository

```bash
git clone https://github.com/asad-gillani/smartcart-customer-segmentation.git
cd smartcart-customer-segmentation
```

### 2. Install dependencies

```bash
uv sync
```

### 3. Prepare the dataset

Place your raw customer CSV at `data/raw/customers.csv`. This path is ignored by Git, so your data stays local. Comma, tab, and semicolon delimiters are detected automatically.

### 4. Train the segmentation pipeline

Automatic model selection via Silhouette Score:

```bash
uv run python -m src.train --data data/raw/customers.csv --output models/segmentation_pipeline.joblib
```

Or train with a fixed number of clusters (for example, 4):

```bash
uv run python -m src.train --data data/raw/customers.csv --output models/segmentation_pipeline.joblib --k 4
```

> Run training with `python -m src.train` from the repository root so the saved model resolves `src.features` correctly.

| Option | Default | Description |
|---|---|---|
| `--data` | `data/raw/customers.csv` | Input customer CSV |
| `--output` | `models/segmentation_pipeline.joblib` | Where to save the trained pipeline |
| `--k` | *(auto)* | Fixed cluster count; skips the k search |
| `--k-min`, `--k-max` | `3`, `8` | Range of k evaluated when `--k` is not set |
| `--seed` | `42` | Random seed for reproducible results |
| `--export` | *(none)* | Optional path, e.g. `data/processed/segmented_customers.csv`, for a labeled export |

### 5. Launch the dashboard

```bash
uv run streamlit run app.py
```

---

## Dataset Schema & CSV Upload

- Supports raw customer/marketing columns: `Year_Birth`, `Income`, `Mnt*` spend columns, purchase count columns, `Recency`, `Education`, and `Marital_Status`.
- Also supports pre-engineered columns: `age`, `annual_income_k`, `spending_score`, `total_purchases`, `recency`, `education`, and `marital_status`.
- You can upload a custom CSV directly in the dashboard under **"Optional: Fine-Tune Extra Profile Details or Upload Your Own CSV"** to refresh cohort metrics, persona cards, charts, and summary tables.

**How raw columns become features**

| Feature | Derivation |
|---|---|
| `age` | `2026 − Year_Birth`, clipped to 18–95 |
| `annual_income_k` | `Income / 1000`, clipped to 5–200 |
| `spending_score` | Sum of `Mnt*` columns ÷ 2,000 × 100, clipped to 0–100 |
| `total_purchases` | Web + catalog + store purchases |
| `income_per_age` | `annual_income_k / age` |
| `spending_intensity` | `spending_score / annual_income_k` |
| `education` | Undergraduate · Graduate · Postgraduate |
| `marital_status` | Partnered (married, together) · Single (all others) |

Missing values are imputed inside the pipeline, so partially filled records can still be scored.

---

## Code Quality

```bash
uv run ruff format .
uv run ruff check .
```

---

## Deployment on Streamlit Community Cloud

1. Commit the trained model, which is Git-ignored by default:

   ```bash
   git add -f models/segmentation_pipeline.joblib
   ```

2. Push the repository to the `main` branch on GitHub.
3. Sign in to [Streamlit Community Cloud](https://share.streamlit.io/) and click **Create app**.
4. Select the repository `asad-gillani/smartcart-customer-segmentation`, branch `main`, and main file path `app.py`, then click **Deploy**.

> **Note:** The trained model stores per-segment statistics, so the simulator and persona cards work without any raw data. The 2D/3D maps and distribution charts appear once a CSV is uploaded in the dashboard.

---

## Author

**Syed Asad Gillani**

## License

This project is licensed under the [MIT License](LICENSE).