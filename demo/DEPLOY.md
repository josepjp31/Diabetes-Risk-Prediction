# Deploying the Diabetes Risk demo

The demo has two independent services:

| Part | Folder | Stack | Hosting (free tier) |
|------|--------|-------|---------------------|
| Inference API | `demo/backend/` + `demo/artifacts/` | FastAPI · LightGBM · SHAP · Docker | Hugging Face Spaces (Docker SDK) |
| Web interface | `demo/frontend/` | Vite · React · TypeScript · Tailwind · Recharts | Vercel |

Commands are run from the **repository root** unless stated otherwise. Windows (PowerShell) and
Linux/macOS variants are shown where they differ.

---

## 0. Prerequisites

* Python **3.11**
* Node.js **20+** and npm
* Docker (optional, only to test the container locally)
* Accounts on [Hugging Face](https://huggingface.co) and [Vercel](https://vercel.com), and the repository on GitHub

---

## 1. Python environment and artifacts

The artifacts in `demo/artifacts/` are committed, so you only need this step to regenerate them
(e.g. after changing the presets or the feature metadata).

```powershell
# Windows
py -3.11 -m venv demo/.venv
demo/.venv/Scripts/python -m pip install -r demo/requirements-export.txt -r demo/backend/requirements-dev.txt
demo/.venv/Scripts/python demo/export_artifacts.py
```

```bash
# Linux / macOS
python3.11 -m venv demo/.venv
demo/.venv/bin/python -m pip install -r demo/requirements-export.txt -r demo/backend/requirements-dev.txt
demo/.venv/bin/python demo/export_artifacts.py
```

What the script does:

1. Loads the project's train/test split from `diabetes_train_test_split.xlsx` via `src/common.load_split`
   (the first run converts the Excel to a CSV cache in `data/`, which takes about a minute).
2. Retrains the final LightGBM model with the project's hyper-parameters and **aborts unless the test
   confusion matrix matches `results/gradient_boosting_binary_metrics.json` exactly**.
3. Refits Logistic Regression, Random Forest and the MLP once to compute PR-AUC (about 1–2 minutes).
   Add `--skip-baselines` to skip this step; their PR-AUC is then stored as `null`.
4. Writes `model.joblib` (~330 KB), `metrics.json` (~40 KB) and `presets.json` (~2 KB).

> `numpy`, `scikit-learn`, `lightgbm` and `joblib` are pinned to the same versions in
> `demo/requirements-export.txt` and `demo/backend/requirements.txt`. Keep them in sync, or the pickled
> model may fail to load in production.

---

## 2. Run locally

### 2.1 Backend (port 7860)

```powershell
cd demo/backend
../.venv/Scripts/python -m pytest                       # 20 tests
../.venv/Scripts/python -m uvicorn app.main:app --reload --port 7860
```

(Linux/macOS: replace `../.venv/Scripts/python` with `../.venv/bin/python`.)

Check it: <http://localhost:7860/health> and the interactive docs at <http://localhost:7860/docs>.

By default CORS allows `http://localhost:5173` and `http://localhost:3000`. To allow another origin, for
example `vite preview` on port 4173:

```powershell
$env:ALLOWED_ORIGINS = "http://localhost:5173,http://localhost:4173"   # PowerShell
```
```bash
export ALLOWED_ORIGINS="http://localhost:5173,http://localhost:4173"   # bash
```

### 2.2 Backend in Docker (optional)

The build context is `demo/`, so the image can copy both `backend/` and `artifacts/`:

```bash
docker build -f demo/backend/Dockerfile -t diabetes-risk-api demo
docker run --rm -p 7860:7860 -e ALLOWED_ORIGINS=http://localhost:5173 diabetes-risk-api
```

### 2.3 Frontend (port 5173)

```bash
cd demo/frontend
npm install
cp .env.example .env.local        # PowerShell: Copy-Item .env.example .env.local
npm run dev                       # http://localhost:5173
npm run build                     # type-check + production build into dist/
```

`VITE_API_URL` defaults to `http://localhost:7860` when it is not set.

---

## 3. Deploy the API to Hugging Face Spaces

### Option A: automatic sync from GitHub (recommended)

The workflow `.github/workflows/sync-hf-space.yml` runs the backend tests and then uploads
`demo/backend/` and `demo/artifacts/` to your Space on every push to `main` that touches them. You can
also run it by hand from the *Actions* tab (*Run workflow*).

1. **Create a write token** at <https://huggingface.co/settings/tokens>: either *Write*, or
   *Fine-grained* with write access to your Space.
2. In GitHub go to **Settings → Secrets and variables → Actions** and add:

   | Kind | Name | Example value |
   |------|------|---------------|
   | Secret | `HF_TOKEN` | `hf_xxx…` |
   | Variable | `HF_SPACE_ID` | `your-hf-username/diabetes-risk-api` |
   | Variable (optional) | `ALLOWED_ORIGINS` | `https://diabetes-risk.vercel.app,http://localhost:5173` |
   | Variable (optional) | `ALLOWED_ORIGIN_REGEX` | `https://diabetes-risk-.*\.vercel\.app` |

3. Push to `main`, or run the workflow by hand. If the Space doesn't exist yet, the workflow creates it
   (Docker SDK, public).
4. Wait for the Space to finish building (*Building → Running*, roughly 3–5 minutes the first time). The API
   is then served at:

   ```
   https://<hf-username>-<space-name>.hf.space        e.g. https://your-hf-username-diabetes-risk-api.hf.space/health
   ```

   (lowercase, with `/`, `_` and `.` replaced by `-`; the Space page shows it under *⋮ → Embed this Space*).

The Space repo ends up laid out like this:

```
Dockerfile          <- demo/backend/Dockerfile
README.md           <- demo/backend/README.md (YAML front matter: sdk: docker, app_port: 7860)
backend/requirements.txt
backend/app/...
artifacts/model.joblib, metrics.json, presets.json
```

### Option B: manual upload

```bash
pip install "huggingface_hub>=0.30,<1.0"
huggingface-cli login                      # paste the write token

mkdir -p /tmp/space/backend /tmp/space/artifacts
cp demo/backend/Dockerfile demo/backend/README.md /tmp/space/
cp -r demo/backend/requirements.txt demo/backend/app /tmp/space/backend/
cp demo/artifacts/model.joblib demo/artifacts/metrics.json demo/artifacts/presets.json /tmp/space/artifacts/

huggingface-cli repo create diabetes-risk-api --type space --space_sdk docker
huggingface-cli upload your-hf-username/diabetes-risk-api /tmp/space . --repo-type space
```

### Space settings

* **Variables** (*Settings → Variables and secrets*): set `ALLOWED_ORIGINS` to your Vercel URL(s). The
  workflow does this for you if the GitHub variable is defined. The Space restarts when a variable changes.
* **Sleep:** free CPU Spaces sleep after a period of inactivity. The first request after that triggers a
  cold start (about 30–60 s); the frontend shows a *“Waking up inference engine…”* banner while it waits.

---

## 4. Deploy the frontend to Vercel

1. <https://vercel.com/new> → **Import** the GitHub repository.
2. Configure the project:

   | Setting | Value |
   |---------|-------|
   | Root Directory | `demo/frontend` |
   | Framework Preset | Vite (auto-detected; `vercel.json` also sets it) |
   | Build Command | `npm run build` |
   | Output Directory | `dist` |
   | Environment variable | `VITE_API_URL = https://<hf-username>-<space-name>.hf.space` (no trailing slash) |

3. Click **Deploy**. Every push to `main` redeploys automatically.
4. Copy the production URL (e.g. `https://diabetes-risk.vercel.app`) and add it to `ALLOWED_ORIGINS` on the
   Space, either through the GitHub variable plus a workflow run, or directly in the Space settings.

`VITE_*` variables are baked in **at build time**. After changing `VITE_API_URL`, redeploy
(*Deployments → ⋯ → Redeploy*).

Optionally, so the frontend is not rebuilt when only the backend changes, set *Settings → Git → Ignored Build Step* to:

```bash
git diff --quiet HEAD^ HEAD -- .
```

(Vercel runs it from the Root Directory, so the build is skipped unless `demo/frontend` changed.)

CLI alternative:

```bash
npm i -g vercel
cd demo/frontend
vercel link
vercel env add VITE_API_URL production
vercel --prod
```

---

## 5. Post-deployment checklist

```bash
API=https://<hf-username>-<space-name>.hf.space
curl -s $API/health
curl -s $API/metadata | head -c 300
curl -s -X POST $API/predict -H "Content-Type: application/json" -d '{"HighBP":1,"HighChol":1,"CholCheck":1,"BMI":36,"Smoker":1,"Stroke":0,"HeartDiseaseorAttack":1,"PhysActivity":0,"Fruits":0,"Veggies":1,"HvyAlcoholConsump":0,"AnyHealthcare":1,"NoDocbcCost":0,"GenHlth":4,"MentHlth":5,"PhysHlth":15,"DiffWalk":1,"Sex":0,"Age":10,"Education":4,"Income":3}'
```

* The Vercel site loads, shows *Model online* in the header, and predicts the *Borderline* profile automatically.
* If the browser console shows `blocked by CORS policy`, the Vercel origin is missing from `ALLOWED_ORIGINS`
  (exact match: scheme, host, no trailing slash).

## Troubleshooting

| Symptom | Cause / fix |
|---------|-------------|
| Space build fails on `lightgbm` import (`libgomp.so.1`) | The Dockerfile installs `libgomp1`; make sure the Space uses the synced `Dockerfile`. |
| `FileNotFoundError: Artifacts ... not found` | `artifacts/` missing in the Space, or `ARTIFACTS_DIR` points to the wrong folder. |
| Push of `model.joblib` rejected by the Hub | Use the workflow or `huggingface-cli upload` (Hub API) rather than a plain `git push`. |
| Unpickling warnings or errors for the model | Version mismatch: keep the pinned ML libraries identical in both requirement files and re-export. |
| Frontend stuck on the “Waking up” banner | Open the Space page to check its status; a paused or erroring Space never answers. |
