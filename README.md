# Interactive Anomaly Detection System (Isolation Forest)

A full-stack machine learning web application built with **Flask**, **Scikit-learn**, **Bootstrap 5**, and **Plotly.js** for interactive unsupervised anomaly detection using the **Isolation Forest** algorithm.

---

## 1. Problem Statement & Objectives

Identifying unusual or anomalous observations in tabular datasets is critical across fraud detection, industrial telemetry, network monitoring, and quality assurance. Static scripts make it difficult for analysts and students to experiment with feature subsets and hyperparameter sensitivity.

**Project Objectives:**
- Accept arbitrary CSV dataset uploads with strict validation and profiling.
- Identify numerical vs. categorical columns and allow dynamic feature selection.
- Handle missing and infinite numerical values transparently without silently dropping records.
- Train Scikit-learn's `IsolationForest` with user-configured `contamination`, `n_estimators`, and `random_state`.
- Update metrics, interactive Plotly.js charts, and a searchable/sortable results table dynamically via the Fetch API (no full page refresh).
- Export processed results with anomaly labels and severity scores as a downloadable CSV.

---

## 2. How Isolation Forest Works

**Isolation Forest** (`sklearn.ensemble.IsolationForest`) is an unsupervised ensemble algorithm that isolates observations rather than profiling normal points:
1. It builds an ensemble of random binary trees (isolation trees). At each node, a feature and a split threshold between its minimum and maximum values are chosen at random.
2. Because anomalies are few and differ from the majority, they are isolated closer to the root of the tree (shorter average path length).
3. **Labels (`model.predict(X)`):** `1` denotes a **Normal** observation; `-1` denotes an **Anomaly**.
4. **Anomaly Scores (`model.decision_function(X)`):** Lower decision function values indicate more anomalous observations. For intuitive severity ranking, the application also computes:
   $$\text{Anomaly Score} = -\text{decision\_function}(X)$$
   so that **higher values represent greater anomaly severity**. These scores are relative isolation measures, **not** calibrated probabilities.
5. **Key Hyperparameters:**
   - **Contamination (`0.01` – `0.30`, step `0.01`, default `0.05`):** Expected proportion of anomalies in the dataset; shifts the decision threshold.
   - **Number of Estimators (`50` – `500`, step `50`, default `100`):** Number of isolation trees; more trees increase compute time and generally improve prediction stability.
   - **Random State (default `42`):** Controls random feature/split selection for reproducible results.

---

## 3. Technology Stack

| Layer | Technologies |
| :--- | :--- |
| **Frontend** | HTML5, CSS3, JavaScript (ES6+ Fetch API), Bootstrap 5.3 |
| **Visualization** | Plotly.js (interactive scatter, 1D strip, histogram, box plot, severity ranking) |
| **Backend** | Python 3.12, Flask 3.1 |
| **Machine Learning** | Scikit-learn (`IsolationForest`), Pandas, NumPy |
| **Deployment** | Gunicorn, Render |

---

## 4. Project Directory Structure

```text
ml_task3/
├── app.py                          # Flask application entry point
├── backend/
│   ├── __init__.py
│   ├── routes.py                   # REST API & dashboard routes
│   ├── anomaly_detector.py         # Isolation Forest training & scoring
│   └── data_processor.py           # CSV validation, preprocessing & temp storage
├── frontend/
│   ├── templates/
│   │   └── index.html              # Responsive Bootstrap 5 dashboard
│   └── static/
│       ├── css/style.css           # Custom dashboard styling
│       └── js/dashboard.js         # Fetch API, Plotly.js & table logic
├── data/
│   ├── sample_anomaly_data.csv     # Synthetic dataset (make_blobs + outliers)
│   ├── wine_quality_red.csv        # Real-world UCI Wine Quality (Red) dataset
│   └── README.md                   # Dataset documentation & attribution
├── reports/
│   └── figures/                    # Reserved for exported figures
├── tests/
│   ├── test_anomaly_detector.py    # ML & preprocessing unit tests
│   └── test_routes.py              # Flask API integration tests
├── requirements.txt
├── Procfile
├── render.yaml
├── .gitignore
└── README.md
```

---

## 5. Local Setup & Execution (Windows PowerShell)

### 1. Create and Activate a Virtual Environment

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

### 2. Install Dependencies

```powershell
pip install --upgrade pip
pip install -r requirements.txt
```

### 3. Run the Flask Application Locally

```powershell
python app.py
```

Open your browser and navigate to `http://127.0.0.1:5000`.

### 4. Run Automated Tests

```powershell
pytest -v
```

---

## 6. Usage Guide

1. **Upload a Dataset:** Drag and drop a `.csv` file (up to 10 MB) into the upload zone, click **Browse Files**, or load one of the two built-in example datasets (`Synthetic Anomaly Data` or `Wine Quality (Red)`).
2. **Inspect Preview & Select Features:** Review the dataset dimensions and first 5 rows. Check or uncheck numerical features in the sidebar (non-numerical columns are automatically excluded from model training).
3. **Configure Parameters:** Adjust **Contamination** (`0.01`–`0.30`), **Number of Estimators** (`50`–`500`), and **Random State** (default `42`).
4. **Run Detection:** Click **Run Anomaly Detection**. Results update asynchronously without reloading the page.
5. **Analyze Visuals:**
   - **Scatter Plot:** Displays Normal points in blue and Anomalies in red. For >2 selected features, use the X/Y axis selectors to inspect any pair of features while keeping the model trained on all selected features. For 1 feature, a 1D observation plot is shown.
   - **Score Analysis:** Inspect the anomaly score distribution histogram, Normal vs. Anomaly box plot, and top anomalous observations ranked by severity.
   - **Results Table:** Search, sort, and filter by `All`, `Anomalies Only`, or `Normal Only`.
6. **Download Results:** Click **Download Results CSV** to export the original dataset with `anomaly_label`, `decision_function_score`, `anomaly_score`, and `anomaly_status`.

---

## 7. API Endpoints

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/` | Serves the main dashboard interface. |
| `POST` | `/api/upload` | Validates and profiles an uploaded CSV file; returns `dataset_id`, dimensions, column types, and preview rows. |
| `POST` | `/api/sample/<sample_key>` | Loads a built-in sample dataset (`synthetic` or `wine`). |
| `POST` | `/api/detect` | Runs Isolation Forest on selected features and parameters; returns labels, scores, counts, and records. |
| `GET` | `/api/results/download` | Downloads the latest (or `?dataset_id=...`) processed dataset as CSV. |
| `GET` | `/api/health` | Returns JSON health status (`200 OK`) for cloud monitoring. |

---

## 8. Cloud Deployment (Render)

This repository includes `Procfile`, `render.yaml`, and `requirements.txt` configured for **Render** with **Gunicorn** (`gunicorn app:app`). Uploaded datasets and generated results are stored in ephemeral OS temp storage (`tempfile.gettempdir()`) with automatic TTL expiration cleanup, so no persistent local disk is required.

### Deploying via GitHub & Render
1. Push this project to a GitHub repository.
2. Sign in to [Render](https://render.com) and click **New + → Blueprint** (or **Web Service**).
3. Connect your GitHub repository. If using Blueprint, Render automatically reads `render.yaml`:
   - **Build Command:** `pip install -r requirements.txt`
   - **Start Command:** `gunicorn app:app --bind 0.0.0.0:$PORT --workers 2 --threads 4 --timeout 120`
   - **Health Check Path:** `/api/health`
4. Deploy the service and wait for the build to complete.
5. **Verify Deployment:**
   - Visit `https://<your-app>.onrender.com/api/health` and confirm `{"status": "healthy"}`.
   - Open `https://<your-app>.onrender.com/`, load a sample dataset, run Isolation Forest, and test CSV download.

---

## 9. Limitations & Future Improvements

- **Ephemeral Multi-Worker Storage:** Temporary datasets are stored on the container's local `/tmp` directory, which is suitable for single-instance Render deployments but would require shared object storage (e.g., S3/Redis) if scaled horizontally across multiple containers.
- **Unscaled Features & Categorical Encoding:** Isolation Forest is invariant to monotonic feature scaling, but categorical columns are currently excluded rather than encoded.
- **Future Improvements:** Add optional feature scaling/PCA 2D projection for high-dimensional datasets, support One-Class SVM / Local Outlier Factor comparisons, and persist experiment history.
