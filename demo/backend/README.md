---
title: Diabetes Risk Prediction API
emoji: 🩺
colorFrom: blue
colorTo: gray
sdk: docker
app_port: 7860
pinned: false
license: mit
short_description: LightGBM diabetes risk model with SHAP explanations
---

# Diabetes Risk Prediction API

FastAPI service for the LightGBM model of the
[Diabetes-Risk-Prediction](https://github.com/josepjp31/Diabetes-Risk-Prediction) project, trained on the
CDC BRFSS *Diabetes Health Indicators* survey (253,680 respondents, 21 features). Every prediction comes
with a per-feature SHAP explanation computed on the fly with `shap.TreeExplainer`.

> Demonstration of a machine-learning model trained on survey data. **Not a medical device** and not
> intended for diagnosis.

## Endpoints

| Method | Path        | Description |
|--------|-------------|-------------|
| GET    | `/health`   | `status`, `model_loaded`, `startup_ms`, `model_type` |
| GET    | `/metadata` | Feature metadata, presets, model comparison, test-set threshold curve, recommended threshold |
| POST   | `/predict`  | Body: the 21 integer-coded features. Returns `probability`, `base_value`, sorted `shap_contributions` and `top_summary` |
| GET    | `/docs`     | Interactive OpenAPI documentation |

SHAP values are in **log-odds**: `sigmoid(base_value + Σ shap_value) == probability`.

## Configuration

| Variable | Default | Purpose |
|----------|---------|---------|
| `ALLOWED_ORIGINS` | `http://localhost:5173,http://localhost:3000` | Comma-separated CORS origins (add your Vercel URL) |
| `ALLOWED_ORIGIN_REGEX` | — | Optional regex, e.g. `https://.*\.vercel\.app` for preview deployments |
| `ARTIFACTS_DIR` | auto-detected | Folder with `model.joblib`, `metrics.json`, `presets.json` |
| `LOG_LEVEL` | `INFO` | Python logging level |

## Run locally

```bash
# from demo/backend, with the demo virtual environment active
pip install -r requirements-dev.txt
uvicorn app.main:app --reload --port 7860
pytest
```

Docker (build context = `demo/`):

```bash
docker build -f demo/backend/Dockerfile -t diabetes-risk-api demo
docker run --rm -p 7860:7860 -e ALLOWED_ORIGINS=http://localhost:5173 diabetes-risk-api
```
