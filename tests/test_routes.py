"""Integration tests for Flask routes, CSV upload, detection, and CSV export."""

from __future__ import annotations

from io import BytesIO

import pytest

from app import create_app


@pytest.fixture()
def client(tmp_path, monkeypatch):
    monkeypatch.setenv("UPLOAD_TEMP_DIR", str(tmp_path))
    app = create_app()
    app.config["TESTING"] = True
    with app.test_client() as test_client:
        yield test_client


def _sample_csv_bytes() -> BytesIO:
    csv_text = (
        "id,feature_x,feature_y,category\n"
        "1,0.1,0.2,A\n"
        "2,0.2,0.1,A\n"
        "3,0.15,0.25,B\n"
        "4,0.0,0.0,A\n"
        "5,-0.1,0.1,B\n"
        "6,0.05,-0.05,A\n"
        "7,0.3,0.2,B\n"
        "8,-0.2,-0.1,A\n"
        "9,0.12,0.18,B\n"
        "10,12.5,14.0,Outlier\n"
    )
    return BytesIO(csv_text.encode("utf-8"))


def test_health_endpoint(client):
    resp = client.get("/api/health")
    assert resp.status_code == 200
    data = resp.get_json()
    assert data["status"] == "healthy"


def test_index_page(client):
    resp = client.get("/")
    assert resp.status_code == 200
    assert b"Interactive Anomaly Detection System" in resp.data


def test_upload_invalid_file_rejected(client):
    resp = client.post(
        "/api/upload",
        data={"file": (BytesIO(b"hello world"), "notes.txt")},
        content_type="multipart/form-data",
    )
    assert resp.status_code == 400
    assert "Unsupported file format" in resp.get_json()["error"]


def test_upload_no_numeric_columns_rejected(client):
    csv_bytes = BytesIO(b"name,city\nAlice,NYC\nBob,LA\nCara,SF\nDan,CHI\nEve,SEA\n")
    resp = client.post(
        "/api/upload",
        data={"file": (csv_bytes, "text_only.csv")},
        content_type="multipart/form-data",
    )
    assert resp.status_code == 400
    assert "No numerical columns" in resp.get_json()["error"]


def test_download_before_detection_returns_404(client):
    resp = client.get("/api/results/download")
    assert resp.status_code == 404


def test_full_upload_detect_and_download_flow(client):
    # 1. Upload CSV
    upload_resp = client.post(
        "/api/upload",
        data={"file": (_sample_csv_bytes(), "test_data.csv")},
        content_type="multipart/form-data",
    )
    assert upload_resp.status_code == 200
    meta = upload_resp.get_json()
    assert meta["filename"] == "test_data.csv"
    assert meta["rows"] == 10
    assert meta["columns"] == 4
    assert len(meta["preview"]) == 5
    assert "feature_x" in meta["numerical_columns"]
    assert "category" in meta["categorical_columns"]

    dataset_id = meta["dataset_id"]

    # 2. Detect anomalies
    detect_resp = client.post(
        "/api/detect",
        json={
            "dataset_id": dataset_id,
            "selected_features": ["feature_x", "feature_y"],
            "contamination": 0.10,
            "n_estimators": 100,
            "random_state": 42,
        },
    )
    assert detect_resp.status_code == 200
    res = detect_resp.get_json()
    assert res["total_count"] == 10
    assert res["normal_count"] + res["anomaly_count"] == 10
    assert set(res["labels"]).issubset({-1, 1})
    assert len(res["anomaly_scores"]) == 10

    # 3. Download results CSV
    dl_resp = client.get(f"/api/results/download?dataset_id={dataset_id}")
    assert dl_resp.status_code == 200
    assert "text/csv" in dl_resp.content_type
    csv_output = dl_resp.data.decode("utf-8")
    assert "anomaly_label" in csv_output
    assert "anomaly_score" in csv_output
    assert "anomaly_status" in csv_output


def test_detect_rejects_path_traversal_dataset_id(client):
    resp = client.post(
        "/api/detect",
        json={
            "dataset_id": "../../etc/passwd",
            "selected_features": ["feature_x"],
            "contamination": 0.05,
            "n_estimators": 100,
            "random_state": 42,
        },
    )
    assert resp.status_code == 400
    assert "Invalid dataset identifier" in resp.get_json()["error"]


def test_sample_datasets_load_and_detect(client):
    for sample_key in ("synthetic", "wine"):
        resp = client.post(f"/api/sample/{sample_key}")
        assert resp.status_code == 200
        meta = resp.get_json()
        assert meta["rows"] > 0
        assert len(meta["numerical_columns"]) >= 1

        detect_resp = client.post(
            "/api/detect",
            json={
                "dataset_id": meta["dataset_id"],
                "selected_features": meta["numerical_columns"][:2],
                "contamination": 0.05,
                "n_estimators": 50,
                "random_state": 42,
            },
        )
        assert detect_resp.status_code == 200
        res = detect_resp.get_json()
        assert res["total_count"] == meta["rows"]

