# Example Datasets

This directory contains example CSV datasets for testing and demonstrating the Interactive Anomaly Detection System.

## 1. Synthetic Anomaly Dataset (`sample_anomaly_data.csv`)

- **Origin:** **Synthetic dataset** generated programmatically using `sklearn.datasets.make_blobs` (normal clusters) combined with controlled uniform random outliers.
- **Purpose:** Provides a clean, reproducible benchmark with known injected outliers for testing Isolation Forest parameter sensitivity (`contamination` and `n_estimators`).
- **Features:**
  - `transaction_amount` (numerical)
  - `account_age_days` (numerical)
  - `api_requests_per_min` (numerical)
  - `latency_ms` (numerical)
  - `segment` (categorical metadata, excluded from Isolation Forest training)

> **Note:** This dataset is purely synthetic and created for testing and academic demonstration. It does not represent real user or production data.

## 2. Real-World Dataset: Wine Quality (Red) (`wine_quality_red.csv`)

- **Origin:** Real-world physicochemical dataset from the **UCI Machine Learning Repository** (Cortez et al., 2009: *"Modeling wine preferences by data mining from physicochemical properties"*, Decision Support Systems, Elsevier).
- **Source URL:** `https://archive.ics.uci.edu/ml/machine-learning-databases/wine-quality/winequality-red.csv`
- **Features:** 11 physicochemical numerical properties (`fixed acidity`, `volatile acidity`, `citric acid`, `residual sugar`, `chlorides`, `free sulfur dioxide`, `total sulfur dioxide`, `density`, `pH`, `sulphates`, `alcohol`) plus `quality`.
- **Use Case:** Ideal for exploring real-world multivariate outliers (e.g., wines with unusual chemical profiles such as extreme volatile acidity, residual sugar, or sulfur dioxide levels).

### Loading Instructions

1. Start the Flask application locally or open the deployed web interface.
2. Click **"Synthetic Anomaly Data"** or **"Wine Quality (Red)"** in the left sidebar under **Or Load Example Dataset**, or drag and drop either CSV file from the `data/` folder into the upload zone.
3. Select the desired numerical features, adjust `Contamination` and `Number of Estimators`, and click **Run Anomaly Detection**.
