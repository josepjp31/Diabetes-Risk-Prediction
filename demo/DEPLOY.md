# Deploying the Diabetes Risk demo

The demo has two independent services:

| Part | Folder | Stack | Hosting (free tier) |
|------|--------|-------|---------------------|
| Inference API | `demo/backend/` + `demo/artifacts/` | FastAPI · LightGBM · SHAP · Docker | Render (free web service) |
| Web interface | `demo/frontend/` | Vite · React · TypeScript · Tailwind · Recharts | Vercel |

Commands are run from the **repository root** unless stated otherwise. Windows (PowerShell) and
Linux/macOS variants are shown where they differ.

---

## 0. Prerequisites

* Python **3.11**
* Node.js **20+** and npm
* Docker (optional, only to test the container locally)
* Accounts on [Render](https://render.com) and [Vercel](https://vercel.com) (both can sign in with GitHub), and the repository on GitHub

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

## 3. Deploy the API to Render (free Docker web service)

Render builds `demo/backend/Dockerfile` straight from GitHub and redeploys on every push. No tokens or
deploy workflow are needed. The workflow `.github/workflows/backend-ci.yml` runs the tests and builds and
smoke-tests the Docker image; Render can wait for it to pass before deploying.

1. Sign in at <https://dashboard.render.com> with GitHub, then **New → Web Service** and select the
   `Diabetes-Risk-Prediction` repository (grant Render access to it if asked).
2. Fill in the form:

   | Setting | Value |
   |---------|-------|
   | Name | `diabetes-risk-api` (becomes part of the URL) |
   | Language | **Docker** |
   | Branch | `main` |
   | Region | the closest one to your users (e.g. Frankfurt) |
   | Root Directory | *(leave empty)* |
   | Instance Type | **Free** |

3. Under **Advanced**:

   | Setting | Value |
   |---------|-------|
   | Dockerfile Path | `demo/backend/Dockerfile` |
   | Docker Build Context Directory | `demo` |
   | Health Check Path | `/health` |
   | Environment variable | `ALLOWED_ORIGINS` = `http://localhost:5173` for now (the Vercel URL is added in step 5) |
   | Auto-Deploy | **After CI Checks Pass** (or *On Commit*) |
   | Build Filters → Included Paths | `demo/backend/**` and `demo/artifacts/**` |

   Render injects `PORT` automatically; the container listens on it (7860 locally).

4. Click **Deploy Web Service**. The first build takes about 3–5 minutes. When the log shows
   `Inference engine ready`, the API is live at:

   ```
   https://diabetes-risk-api.onrender.com/health
   ```

   (Render adds a random suffix if the name is taken; copy the exact URL from the top of the service page.)

### Free-tier behaviour

* **Sleep:** the service spins down after 15 minutes without traffic. The next request wakes it up in about
  30–60 s; the frontend shows a *“Waking up inference engine…”* banner and waits up to 90 s.
* **Resources:** 512 MB RAM and a fraction of a CPU. The API uses about 230 MB with one worker, so it fits
  comfortably; predictions are slower than on a laptop but still well under a second.
* **Hours:** 750 free instance-hours per month, enough for one always-available service.

### Alternative: manual image build

To check the image yourself before Render does (requires Docker):

```bash
docker build -f demo/backend/Dockerfile -t diabetes-risk-api demo
docker run --rm -p 10000:10000 -e PORT=10000 diabetes-risk-api     # same $PORT mechanism as Render
curl http://localhost:10000/health
```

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
   | Environment variable | `VITE_API_URL = https://diabetes-risk-api.onrender.com` (your Render URL, no trailing slash) |

3. Click **Deploy**. Every push to `main` redeploys automatically.
4. Copy the production URL (e.g. `https://diabetes-risk.vercel.app`).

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

## 5. Connect both services (CORS)

In Render, open the service → **Environment** → edit `ALLOWED_ORIGINS`:

```
https://diabetes-risk.vercel.app,http://localhost:5173
```

Save; Render redeploys with the new value. To also accept Vercel preview deployments, add
`ALLOWED_ORIGIN_REGEX` = `https://diabetes-risk-.*\.vercel\.app` (adjust to your project name).

---

## 6. Post-deployment checklist

```bash
API=https://diabetes-risk-api.onrender.com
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
| Render build cannot find files (`COPY backend/...` fails) | Docker Build Context Directory must be `demo` and Dockerfile Path `demo/backend/Dockerfile`. |
| `lightgbm` import error (`libgomp.so.1`) | The Dockerfile installs `libgomp1`; make sure Render uses `demo/backend/Dockerfile`. |
| `FileNotFoundError: Artifacts ... not found` | `demo/artifacts/*` was not committed, or `ARTIFACTS_DIR` points to the wrong folder. |
| Unpickling warnings or errors for the model | Version mismatch: keep the pinned ML libraries identical in both requirement files and re-export. |
| Frontend stuck on the “Waking up” banner | Check the Render service page: a failed deploy or a suspended service never answers. |
| Render deploy never starts with *After CI Checks Pass* | The *Backend CI* workflow failed or did not run for that commit; check the *Actions* tab. |
