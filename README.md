# Daily Customer Churn Predictor

![Python Version](https://img.shields.io/badge/python-3.10%2B-blue.svg)
![CI Build](https://img.shields.io/badge/build-passing-brightgreen.svg)
![License](https://img.shields.io/badge/license-MIT-green.svg)
![Code Style](https://img.shields.io/badge/code%20style-black-000000.svg)
![FastAPI](https://img.shields.io/badge/FastAPI-0.100%2B-009688.svg)

A production-ready, reproducible machine learning microservice designed to predict customer churn risk. Built on top of **Scikit-Learn** and **FastAPI**, this engine ingests user activity telemetry, subscription metrics, and historical account interactions to deliver real-time scoring, batch inference outputs, and actionable local feature explanations.

---

## 📋 Problem Statement & Target Audience

### The Problem
Subscription-based businesses routinely struggle to flag at-risk customers before cancellation occur. Manual account reviews fail to scale across large user bases and lack the capability to process multi-dimensional usage telemetry in real time. Without automated predictive insights and feature-level explanations, Customer Success teams are forced into reactive firefighting rather than proactive retention outreach.

### Target Audience
* **Customer Success & Growth Teams:** Requiring predictive risk scores and granular explanations (risk drivers) to prioritize proactive intervention.
* **ML Infrastructure & Data Engineers:** Looking for a modular, standardized microservice pattern for model deployment, input validation, and artifact management.
* **Product Managers:** Needing real-time scoring endpoints to embed automated retention workflows directly into their applications.

---

## ✨ Key Features

* **Scikit-Learn Pipeline & Joblib Versioning:** End-to-end preprocessing pipeline incorporating categorical encoding, feature scaling, and model artifact serialization via Joblib.
* **FastAPI Scoring Microservice:** High-performance REST server supporting both single-user and high-throughput batch payload predictions with strict Pydantic schema validation.
* **Local Feature Explanation Engine:** Model interpretability utility returning top risk contribution drivers alongside absolute churn probabilities for every customer evaluation.
* **Data Sanity & Schema Validation Layer:** Robust runtime verification filtering missing, out-of-range, or corrupted input feature payloads before passing data into inference pipelines.

---

## 🏗️ Architecture & System Design

```
                                  +-----------------------+
                                  |   Client Request      |
                                  | (Single / Batch JSON) |
                                  +-----------+-----------+
                                              |
                                              v
                                  +-----------------------+
                                  |     src/main.py       |
                                  | (FastAPI Application) |
                                  +-----------+-----------+
                                              |
                                              v
                                  +-----------------------+
                                  |      src/api.py       |
                                  |   (REST Routing)      |
                                  +-----------+-----------+
                                              |
                                              v
                                  +-----------------------+
                                  |     src/models.py     |
                                  | (Pydantic Schemas &   |
                                  |   Data Validation)    |
                                  +-----------+-----------+
                                              |
                                              v
                                  +-----------------------+
                                  |      src/core.py      |
                                  | (Prediction Engine &  |
                                  |  Sanity Checks Layer) |
                                  +-----+-----------+-----+
                                        |           |
                   +--------------------+           +--------------------+
                   |                                                     |
                   v                                                     v
    +------------------------------+                      +------------------------------+
    |       src/pipeline.py        |                      |       src/explainer.py       |
    | (Preprocessing & Model Exec) |                      | (Local Feature Contribution) |
    +--------------+---------------+                      +--------------+---------------+
                   |                                                     |
                   +--------------------+-----------+--------------------+
                                        |
                                        v
                               +-----------------+
                               |  JSON Scoring   |
                               |  & Risk Driver  |
                               |    Response     |
                               +-----------------+
```

### Module Responsibilities

| Module | Purpose |
| :--- | :--- |
| `src/models.py` | Defines Pydantic domain schemas, feature validation rules, and inference request/response payloads. |
| `src/pipeline.py` | Configures Scikit-Learn preprocessing (scaling/encoding), handles model training, and serializes Joblib artifacts. |
| `src/explainer.py` | Analyzes local feature contributions to identify key drivers behind individual risk scores. |
| `src/core.py` | Manages artifact lifecycles, executes pre-inference sanity checks, and processes batch predictions. |
| `src/api.py` | Exposes FastAPI endpoints for single/batch scoring, explanations, model metadata, and health checks. |
| `src/main.py` | Serves as the application startup entrypoint, initializing Uvicorn and managing server lifecycles. |

---

## 💻 Technology Stack

* **Core Language:** Python 3.10+
* **Machine Learning & Data Processing:** Scikit-Learn, Pandas, NumPy, Joblib
* **API & Validation:** FastAPI, Pydantic (v2), Uvicorn
* **Visualization & Diagnostics:** Matplotlib
* **Testing & Quality:** pytest, HTTPX

---

## 📦 Installation & Setup

### Prerequisites
* Python 3.10 or higher
* `pip` package manager

### Step-by-Step Setup

1. **Clone the repository:**
   ```bash
   git clone https://github.com/daily-project-factory/daily-customer-churn-predictor.git
   cd daily-customer-churn-predictor
   ```

2. **Create and activate a virtual environment:**
   ```bash
   # On macOS/Linux
   python3 -m venv venv
   source venv/bin/activate

   # On Windows
   python -m venv venv
   .\venv\Scripts\activate
   ```

3. **Install dependencies:**
   ```bash
   pip install --upgrade pip
   pip install -r requirements.txt
   ```

---

## ⚙️ Environment Variables Configuration

Copy the example environment configuration to create your local environment file:

```bash
cp .env.example .env
```

### Supported Configuration Keys

| Variable Name | Default Value | Description |
| :--- | :--- | :--- |
| `APP_ENV` | `development` | Environment mode (`development`, `staging`, `production`) |
| `PORT` | `8000` | Port on which the FastAPI application runs |
| `HOST` | `0.0.0.0` | Binding host address |
| `MODEL_PATH` | `artifacts/churn_model.joblib` | Path to the trained Joblib model artifact |
| `RISK_THRESHOLD` | `0.65` | Probability threshold above which a customer is flagged as high-risk |
| `LOG_LEVEL` | `INFO` | Logging level (`DEBUG`, `INFO`, `WARNING`, `ERROR`) |

---

## 🚀 Usage

### 1. Starting the Microservice

Launch the Uvicorn server directly or via `src/main.py`:

```bash
# Running via Python entrypoint
python -m src.main

# Or running directly via Uvicorn CLI
uvicorn src.main:app --host 0.0.0.0 --port 8000 --reload
```

The server will initialize at `http://localhost:8000`. Swagger API documentation is available interactively at `http://localhost:8000/docs`.

---

### 2. Endpoints & REST API Interface

#### A. Health Check
* **Endpoint:** `GET /health`
* **Description:** Verifies service health status and artifact availability.

```bash
curl -X GET http://localhost:8000/health
```

**Response:**
```json
{
  "status": "healthy",
  "model_loaded": true,
  "version": "1.0.0"
}
```

---

#### B. Single Customer Scoring
* **Endpoint:** `POST /api/v1/predict`
* **Description:** Generates a churn risk score for a single customer payload.

```bash
curl -X POST http://localhost:8000/api/v1/predict \
  -H "Content-Type: application/json" \
  -d '{
    "customer_id": "CUST-89412",
    "tenure_months": 4,
    "monthly_charges": 89.50,
    "total_charges": 358.00,
    "contract_type": "month-to-month",
    "support_tickets_30d": 5,
    "logins_last_30d": 2,
    "paperless_billing": true
  }'
```

**Response:**
```json
{
  "customer_id": "CUST-89412",
  "churn_probability": 0.824,
  "churn_prediction": 1,
  "risk_level": "HIGH",
  "threshold_applied": 0.65
}
```

---

#### C. Batch Customer Scoring
* **Endpoint:** `POST /api/v1/predict/batch`
* **Description:** Processes a collection of customer records in a single request.

```bash
curl -X POST http://localhost:8000/api/v1/predict/batch \
  -H "Content-Type: application/json" \
  -d '[
    {
      "customer_id": "CUST-001",
      "tenure_months": 36,
      "monthly_charges": 45.00,
      "total_charges": 1620.00,
      "contract_type": "two-year",
      "support_tickets_30d": 0,
      "logins_last_30d": 24,
      "paperless_billing": false
    },
    {
      "customer_id": "CUST-002",
      "tenure_months": 2,
      "monthly_charges": 115.00,
      "total_charges": 230.00,
      "contract_type": "month-to-month",
      "support_tickets_30d": 6,
      "logins_last_30d": 1,
      "paperless_billing": true
    }
  ]'
```

**Response:**
```json
{
  "processed_count": 2,
  "predictions": [
    {
      "customer_id": "CUST-001",
      "churn_probability": 0.042,
      "churn_prediction": 0,
      "risk_level": "LOW"
    },
    {
      "customer_id": "CUST-002",
      "churn_probability": 0.912,
      "churn_prediction": 1,
      "risk_level": "HIGH"
    }
  ]
}
```

---

#### D. Prediction Explanation (Risk Drivers)
* **Endpoint:** `POST /api/v1/explain`
* **Description:** Returns the prediction probability along with local feature importance scores explaining why the score was assigned.

```bash
curl -X POST http://localhost:8000/api/v1/explain \
  -H "Content-Type: application/json" \
  -d '{
    "customer_id": "CUST-89412",
    "tenure_months": 4,
    "monthly_charges": 89.50,
    "total_charges": 358.00,
    "contract_type": "month-to-month",
    "support_tickets_30d": 5,
    "logins_last_30d": 2,
    "paperless_billing": true
  }'
```

**Response:**
```json
{
  "customer_id": "CUST-89412",
  "churn_probability": 0.824,
  "risk_drivers": [
    {
      "feature": "support_tickets_30d",
      "value": 5,
      "contribution": 0.35,
      "direction": "INCREASES_RISK"
    },
    {
      "feature": "logins_last_30d",
      "value": 2,
      "contribution": 0.28,
      "direction": "INCREASES_RISK"
    },
    {
      "feature": "contract_type",
      "value": "month-to-month",
      "contribution": 0.19,
      "direction": "INCREASES_RISK"
    }
  ]
}
```

---

## 🧪 Automated Testing

The repository contains unit and integration tests using `pytest`.

### Run All Tests
```bash
pytest
```

### Run Specific Test Suites
```bash
# Core logic and pipeline tests
pytest tests/test_core.py

# API router and endpoint tests
pytest tests/test_api.py
```

### Run Tests with Coverage Report
```bash
pytest --cov=src --cov-report=term-missing
```

---

## 📁 Project Structure

```
daily-customer-churn-predictor/
├── .env.example
├── .gitignore
├── requirements.txt
├── src/
│   ├── __init__.py
│   ├── api.py
│   ├── core.py
│   ├── explainer.py
│   ├── main.py
│   ├── models.py
│   └── pipeline.py
└── tests/
    ├── __init__.py
    ├── test_api.py
    └── test_core.py
```

---

## 🛣️ Roadmap & Future Enhancements

- [ ] **SHAP Integration:** Upgrade feature attribution module to calculate exact TreeSHAP values for complex non-linear ensemble models.
- [ ] **MLflow Tracking:** Integrate MLflow for experiment tracking, parameter logging, and automated artifact registry syncing.
- [ ] **Streaming Data Ingestion:** Add Kafka and Redis consumer modules for continuous streaming telemetry inference.
- [ ] **Data Drift Detection:** Implement Evidently AI or Evidently-based monitoring scripts to catch real-time input feature distribution shifts.

---

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.