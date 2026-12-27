"""API tests for the AI ChurnGuard full-stack app."""

from fastapi.testclient import TestClient

from app import app

client = TestClient(app)

HIGH_RISK = {
    "gender": "Female",
    "SeniorCitizen": 0,
    "Partner": "No",
    "Dependents": "No",
    "tenure": 1,
    "PhoneService": "Yes",
    "MultipleLines": "Yes",
    "InternetService": "Fiber optic",
    "OnlineSecurity": "No",
    "OnlineBackup": "No",
    "DeviceProtection": "No",
    "TechSupport": "No",
    "StreamingTV": "Yes",
    "StreamingMovies": "Yes",
    "Contract": "Month-to-month",
    "PaperlessBilling": "Yes",
    "PaymentMethod": "Electronic check",
    "MonthlyCharges": 96.35,
    "TotalCharges": 96.35,
}

LOW_RISK = {
    "gender": "Male",
    "SeniorCitizen": 0,
    "Partner": "Yes",
    "Dependents": "Yes",
    "tenure": 60,
    "PhoneService": "Yes",
    "MultipleLines": "No",
    "InternetService": "DSL",
    "OnlineSecurity": "Yes",
    "OnlineBackup": "Yes",
    "DeviceProtection": "Yes",
    "TechSupport": "Yes",
    "StreamingTV": "No",
    "StreamingMovies": "No",
    "Contract": "Two year",
    "PaperlessBilling": "No",
    "PaymentMethod": "Credit card (automatic)",
    "MonthlyCharges": 45.0,
    "TotalCharges": 2700.0,
}


def test_health_reports_loaded_model():
    response = client.get("/api/health")
    assert response.status_code == 200
    assert response.json()["model_loaded"] is True


def test_dashboard_html_is_served():
    response = client.get("/")
    assert response.status_code == 200
    assert "AI ChurnGuard" in response.text
    assert "/static/app.js" in response.text


def test_model_card_exposes_measured_metrics():
    response = client.get("/api/model")
    assert response.status_code == 200
    body = response.json()
    assert body["model"] == "RandomForest"
    assert body["threshold"] == 0.59
    assert body["holdout"]["roc_auc"] == 0.8393
    assert body["holdout"]["confusion_matrix"] == [[872, 161], [129, 243]]
    assert body["top_drivers"][0]["feature"] == "Contract"


def test_high_risk_customer_is_flagged_for_retention():
    response = client.post("/api/predict", json=HIGH_RISK)
    assert response.status_code == 200
    body = response.json()
    assert body["prediction"] == "high_risk"
    assert body["risk_band"] == "High"
    assert body["priority"] == "P1"
    assert body["churn_probability"] >= body["threshold"]
    assert "retention offer" in body["retention_action"].lower()
    assert body["annual_value_at_risk"] == 1156.2


def test_low_risk_customer_is_not_flagged():
    response = client.post("/api/predict", json=LOW_RISK)
    assert response.status_code == 200
    body = response.json()
    assert body["prediction"] == "low_risk"
    assert body["risk_band"] == "Low"
    assert body["priority"] == "P3"
    assert body["churn_probability"] < body["threshold"]
    assert "standard engagement" in body["retention_action"].lower()


def test_invalid_contract_is_rejected():
    payload = {**LOW_RISK, "Contract": "Lifetime"}
    response = client.post("/api/predict", json=payload)
    assert response.status_code == 422


def test_out_of_range_tenure_is_rejected():
    payload = {**LOW_RISK, "tenure": -1}
    response = client.post("/api/predict", json=payload)
    assert response.status_code == 422


def test_unknown_fields_are_rejected():
    payload = {**LOW_RISK, "customerID": "7590-VHVEG"}
    response = client.post("/api/predict", json=payload)
    assert response.status_code == 422
