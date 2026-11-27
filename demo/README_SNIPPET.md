<!--
Proposed header for the main README.md. Paste it right below the title and badges, then replace:
  - LIVE_DEMO_URL   -> your Vercel production URL
  - API_URL         -> your Render service URL (https://<service-name>.onrender.com)
  - docs/demo.gif   -> a short screen recording of the demo (about 10-15 s, under 5 MB; e.g. ScreenToGif or Kap)
-->

## Live demo

**[▶ Try the interactive demo](https://diabetes-risk-prediction-red.vercel.app)**: adjust a patient profile and see the predicted diabetes
risk, the reasons behind it (SHAP) and how the decision threshold trades missed cases for false alarms.

<p align="center">
  <a href="LIVE_DEMO_URL">
    <img src="docs/demo.gif" width="90%" alt="Demo: choosing a patient profile, editing answers, moving the decision threshold and reading the SHAP explanation">
  </a>
</p>

* **Real-time inference.** The LightGBM model from this project, served by a FastAPI API in Docker
  ([API docs](https://diabetes-risk-api-axbm.onrender.com)).
* **Per-patient explanations.** Exact TreeSHAP contributions for every prediction, with a plain-language summary.
* **Threshold explorer.** Move the decision threshold and watch recall, precision, the false-negative rate and the
  confusion matrix on the 50,736-patient test set update instantly.
* **Model comparison.** Logistic Regression, Random Forest, LightGBM and MLP, side by side (ROC-AUC, PR-AUC,
  recall, precision, F1).

> The demo is a machine-learning showcase trained on self-reported CDC BRFSS survey answers. It is **not** a
> diagnostic tool.

### Architecture

```mermaid
flowchart LR
    user([User browser])

    subgraph vercel["Vercel · static hosting"]
        spa["React + TypeScript SPA<br/>Vite · Tailwind · Recharts<br/><i>threshold metrics computed client-side</i>"]
    end

    subgraph render["Render · Docker web service"]
        api["FastAPI + Pydantic v2<br/>/health · /metadata · /predict"]
        engine["Inference engine<br/>LightGBM + shap.TreeExplainer<br/><i>loaded once at startup</i>"]
        artifacts[("artifacts/<br/>model.joblib<br/>metrics.json<br/>presets.json")]
        api --> engine
        artifacts -. loaded at startup .-> engine
    end

    subgraph repo["GitHub repository"]
        src["src/ academic pipeline<br/>+ diabetes_train_test_split.xlsx"]
        export["demo/export_artifacts.py<br/><i>run once, verifies results</i>"]
        gha["GitHub Actions<br/>pytest + Docker smoke test"]
        src --> export
    end

    user -->|HTTPS| spa
    spa -->|"JSON (CORS)"| api
    export -->|writes| artifacts
    repo -->|"git push → CI"| gha
    gha -->|"checks pass → auto deploy"| render
    repo -->|"git push → auto deploy"| vercel
```

<details>
<summary>Run the demo locally</summary>

```bash
# API (Python 3.11)
python -m venv demo/.venv && demo/.venv/bin/pip install -r demo/backend/requirements-dev.txt
cd demo/backend && ../.venv/bin/uvicorn app.main:app --port 7860

# Web interface (Node 20+), in a second terminal
cd demo/frontend && npm install && npm run dev     # http://localhost:5173
```

Full instructions, including deployment to Render and Vercel: [`demo/DEPLOY.md`](demo/DEPLOY.md).
</details>

### Repository structure (demo additions)

```
demo/
├── export_artifacts.py   # trains/exports the final model, metrics, threshold curve and presets
├── artifacts/            # model.joblib · metrics.json · presets.json
├── backend/              # FastAPI + SHAP inference API (Dockerfile, deployed on Render)
├── frontend/             # Vite + React + TypeScript interface (Vercel)
└── DEPLOY.md             # step-by-step local run and deployment guide
.github/workflows/backend-ci.yml      # API tests + Docker build/smoke test (gates the Render deploy)
```
