# Enterprise AIOps Monitoring & Incident Prediction

Beginner-friendly FastAPI project built around `aiops_enterprise_dataset.csv`.

## Features
- Data cleaning and validation
- Current anomaly detection (`is_anomaly`)
- Incident type and severity classification
- 30-minute incident early warning (`incident_next_30m`)
- 30-minute CPU and memory forecasting
- Chronological train/test split with a 30-minute boundary gap
- FastAPI Swagger documentation

## Setup
1. Put `aiops_enterprise_dataset.csv` in the `data/` folder.
2. Create and activate a virtual environment.
3. Install packages: `pip install -r requirements.txt`
4. Clean data: `python -m app.cleaning`
5. Train models: `python -m app.train`
6. Start API: `uvicorn app.main:app --reload`
7. Open http://127.0.0.1:8000/docs

See the step-by-step guide provided with this project for detailed explanations and tests.

**Important:** This is a learning demonstration on synthetic data, not a production incident detector.
