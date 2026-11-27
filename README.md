# Diabetes Risk Prediction

Diabetes risk classification on the CDC BRFSS survey (253,680 respondents, ~6:1 class imbalance), using a
recall-oriented decision threshold and per-patient SHAP explanations. The selected LightGBM model is served
through an interactive web demo.

[![Live Demo](https://img.shields.io/badge/Live_Demo-Open_app-2ea44f?style=for-the-badge)](https://diabetes-risk-prediction-red.vercel.app/)

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![LightGBM](https://img.shields.io/badge/LightGBM-4.x-9ACD32)
![SHAP](https://img.shields.io/badge/SHAP-TreeExplainer-FF0051)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.x-F7931E?logo=scikitlearn&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-009688?logo=fastapi&logoColor=white)
![React](https://img.shields.io/badge/React-TypeScript-61DAFB?logo=react&logoColor=black)
![Docker](https://img.shields.io/badge/Docker-2496ED?logo=docker&logoColor=white)
![License](https://img.shields.io/badge/license-MIT-lightgrey)

**Live demo: <https://diabetes-risk-prediction-red.vercel.app/>**

> The inference API runs on a free Render instance that sleeps when idle; the first request after a period
> of inactivity can take up to a minute while the container wakes up.

![Interactive Demo](./DemoDiabetes-Risk-Detection-ezgif.com-video-to-gif-converter.gif)

## Table of contents

[Interactive web demo](#interactive-web-demo--architecture) ·
[Authorship](#authorship-and-contributions) ·
[Results](#results-test-set-20--stratified-hold-out-50736-patients) ·
[Decision threshold](#why-a-recall-oriented-threshold) ·
[Dataset and class imbalance](#dataset-and-class-imbalance) ·
[Methodology](#methodology-in-short) ·
[Figures](#figures) ·
[Notes and limitations](#notes-and-limitations) ·
[Reproducibility](#reproducibility) ·
[Repository structure](#repository-structure) ·
[Getting started](#getting-started-ml-pipeline-windows--vs-code) ·
[Troubleshooting](#troubleshooting-windows) ·
[Disclaimer](#disclaimer)

## Interactive web demo & architecture

What you can try in the [live demo](https://diabetes-risk-prediction-red.vercel.app/):

* **Three patient profiles in one click** (*Low risk*, *Borderline*, *High risk*), then edit any of the 21
  survey answers. The prediction updates automatically.
* **Decision-threshold slider (0.05–0.95)**, computed in the browser without calling the API: the verdict and the
  test-set Recall, Precision, False Negative Rate and confusion matrix (50,736 patients) update instantly from a
  precomputed threshold curve.
* **Per-prediction explanations** with exact SHAP values from `shap.TreeExplainer`, in log-odds: the base value
  plus the sum of the contributions equals the model's logit for that patient.
* **Built-in comparison of the four trained models** (Logistic Regression, Random Forest, LightGBM, MLP).

```mermaid
flowchart LR
    U(["User browser"])
    FE["Frontend<br/>React + TypeScript + Recharts<br/>Vercel"]
    API["REST API<br/>GET /health · GET /metadata · POST /predict"]
    BE["Dockerized backend<br/>FastAPI + LightGBM + SHAP TreeExplainer<br/>Render"]
    ART[("Exported artifacts<br/>model.joblib · metrics.json · presets.json")]
    EXP["demo/export_artifacts.py<br/>retrains and verifies the final model"]

    U -->|HTTPS| FE
    FE -->|"JSON over HTTPS (CORS)"| API
    API --> BE
    ART -->|"loaded once at startup"| BE
    EXP -->|writes| ART
```

* The backend loads the model and builds the `TreeExplainer` once at startup; a prediction with its full SHAP
  explanation takes a few milliseconds.
* `demo/export_artifacts.py` retrains the final LightGBM model with the project's hyper-parameters and stops
  unless its test confusion matrix matches `results/gradient_boosting_binary_metrics.json` exactly. It also
  computes the threshold curve and PR-AUC for all four models.
* Continuous integration (`.github/workflows/backend-ci.yml`) runs the API tests and builds and smoke-tests the
  Docker image. Render deploys after the checks pass; Vercel deploys the frontend on every push.

### Run the demo locally

```bash
# 1. API (Python 3.11) - http://localhost:7860/docs
python -m venv demo/.venv
demo/.venv/bin/pip install -r demo/backend/requirements-dev.txt    # Windows: demo\.venv\Scripts\pip
cd demo/backend && ../.venv/bin/uvicorn app.main:app --port 7860   # Windows: ..\.venv\Scripts\uvicorn

#    or with Docker (build context = demo/)
docker build -f demo/backend/Dockerfile -t diabetes-risk-api demo
docker run --rm -p 7860:7860 diabetes-risk-api

# 2. Web interface (Node 20+), in a second terminal - http://localhost:5173
cd demo/frontend && npm install && npm run dev
```

Full instructions (regenerating the artifacts, tests, deployment to Render and Vercel):
[`demo/DEPLOY.md`](demo/DEPLOY.md).

## Authorship and contributions

Group project — Hanyang University, Machine Learning I.
Authors: Silvia Andreeva, Arthur Belloc, Artemis Maigne, Josep Monotoro.

* **My part (Josep):** data post-processing (train/test split) and the neural network (MLP) section.
* Logistic Regression, Random Forest and Gradient Boosting were developed by my teammates. The scripts for
  those sections in this repository were **reconstructed from the code shown in the appendix of the project
  report** and adapted from Google Colab to a local, reproducible pipeline, so they may differ in
  details from the original notebooks.
* The interactive web demo (`demo/`) was added later, on top of the course project.

## Results (test set, 20 % stratified hold-out, 50,736 patients)

| Model | Threshold | Accuracy | Precision | Recall | F1 | ROC-AUC | PR-AUC |
|---|---:|---:|---:|---:|---:|---:|---:|
| Logistic Regression | 0.46 | 0.7036 | 0.2948 | 0.8099 | 0.4322 | 0.8197 | 0.3932 |
| Random Forest | 0.4764 | 0.7105 | 0.2988 | 0.8001 | 0.4351 | 0.8228 | 0.4149 |
| **LightGBM** (binary objective) | 0.1276 | 0.7074 | 0.2985 | **0.8150** | 0.4370 | **0.8279** | **0.4257** |
| MLP v2 | 0.2235 | 0.8017 | 0.3732 | 0.6227 | 0.4667 | 0.8260 | 0.4175 |

> Values from the reproducible local run (`results/*_metrics.json`, consolidated in
> `demo/artifacts/metrics.json`); PR-AUC is computed by `demo/export_artifacts.py`. Each model uses its own
> operating threshold from the project (LightGBM: raw score −1.9222, i.e. probability 0.1276). The project
> report's Colab figures are compared in [Reproducibility](#reproducibility).

* All models reach a very similar ROC-AUC (0.8197–0.8279): the information in the features, rather
  than model complexity, seems to be the limiting factor.
* **Best model:** LightGBM with the standard binary objective: highest recall, ROC-AUC and PR-AUC without
  sacrificing accuracy. It is the model served by the web demo.
* The MLP's higher precision and F1 come from an F1-optimal threshold chosen on the test set (see
  [Notes and limitations](#notes-and-limitations)), at the cost of much lower recall.
* **SHAP, every model:** the top-5 risk factors are `GenHlth`, `BMI`, `Age`, `HighBP` and `HighChol`.

<p align="center">
  <img src="figures/all_models_comparison.png" width="85%" alt="Comparison of accuracy, precision, recall, F1 and ROC-AUC across the four models">
</p>

<p align="center">
  <img src="figures/recall_comparison.png" width="60%" alt="Recall of each model: percentage of diabetic patients correctly detected">
</p>

## Why a recall-oriented threshold

A missed diagnosis (false negative) is clinically worse than a false alarm: in screening, a flagged person is
sent for a proper test (HbA1c, fasting glucose), while a missed case goes unnoticed. With the ~6:1 imbalance,
the default 0.50 threshold is far too conservative. LightGBM on the test set (7,069 diabetic patients):

| Threshold | Recall | Precision | Specificity | Missed cases (FN) | Patients flagged |
|---|---:|---:|---:|---:|---:|
| 0.50 (default) | 0.1664 | 0.5629 | 0.9791 | 5,893 | 2,089 |
| **0.1276** (project threshold) | **0.8150** | 0.2985 | 0.6900 | 1,308 | 19,298 |
| 0.12 (demo default) | 0.8293 | 0.2915 | 0.6737 | 1,207 | 20,110 |

* The project threshold was chosen on 5-fold out-of-fold predictions on the training set: the highest precision
  subject to recall ≥ 0.814. It was not tuned on the test set.
* The demo's slider moves in 0.01 steps, so its default is 0.12, the largest grid value not above 0.1276; this
  keeps test recall at or above the project's.
* The low precision (~0.30) is the expected trade-off: the model works as a wide screening net, not as a diagnosis.

## Dataset and class imbalance

[CDC Diabetes Health Indicators](https://archive.ics.uci.edu/dataset/891/cdc+diabetes+health+indicators)
(BRFSS 2015), UCI Machine Learning Repository id 891: 253,680 survey respondents, 21 self-reported health,
lifestyle and demographic indicators, binary target `Diabetes_binary`.

* **Imbalance:** 13.93 % positive class (6.18 negatives per positive in the test set).
* **Split:** stratified 80/20, `random_state=42`: 202,944 training and 50,736 test respondents
  (7,069 diabetic / 43,667 non-diabetic in the test set).
* No missing values; 9 % duplicated rows are kept (different people with identical answers).
* Published by UCI under the CC BY 4.0 license (check the dataset page for the current terms). The repository
  ships the already split data in `diabetes_train_test_split.xlsx`.

<p align="center">
  <img src="figures/class_distribution.png" width="70%" alt="Class distribution in the training and test sets (about 6:1 imbalance)">
</p>

## Methodology in short

1. **Data:** see [Dataset and class imbalance](#dataset-and-class-imbalance).
2. **Logistic regression:** baseline → `class_weight="balanced"` → grid over `C`, penalty/solver,
   class weight and threshold, selecting the highest validation recall with accuracy ≥ 0.70
   (best: L2, liblinear, balanced, `C=0.001`, threshold 0.46).
3. **Random forest:** randomized search (10 combos, 3-fold CV), threshold from 5-fold out-of-fold
   predictions targeting ≥ 80 % recall (best: 400 trees, depth 10, `min_samples_leaf=10`).
4. **LightGBM:** custom asymmetric cost-sensitive loss vs. standard `binary` vs. `scale_pos_weight=6.2`;
   randomized search (15 combos, 5-fold CV on raw-score AUC) and a raw-score threshold on
   out-of-fold predictions. All three variants perform almost identically.
5. **MLP:** grid search on ROC-AUC (default threshold gives recall 0.135) → F1-optimal threshold
   0.19 (v2, recall 0.63) → SMOTE (v3, worse) → deeper search (v4, +0.004 AUC, not worth it).
6. **Explainability:** SHAP (Linear/Kernel/Tree) for LR, GB and MLP; impurity importance for RF.

## Figures

All figures are generated by the pipeline into `figures/` (the ones committed here come from a local run).

### Confusion matrices of the final models

<p align="center">
  <img src="figures/lr_confusion_tuned.png" width="45%" alt="Confusion matrix, tuned logistic regression">
  <img src="figures/rf_confusion_tuned.png" width="45%" alt="Confusion matrix, tuned random forest">
</p>
<p align="center">
  <img src="figures/gb_confusion_binary.png" width="45%" alt="Confusion matrix, LightGBM with binary objective">
</p>
<p align="center">
  <img src="figures/mlp_v2_eval.png" width="95%" alt="MLP: original (threshold 0.50) vs v2 (tuned threshold) confusion matrices and ROC curve">
</p>

### Neural network (MLP) development

<p align="center">
  <img src="figures/mlp_threshold_tuning_v2.png" width="90%" alt="MLP precision, recall and F1 as a function of the decision threshold">
</p>
<p align="center">
  <img src="figures/mlp_version_comparison.png" width="80%" alt="Metric comparison of the four MLP versions">
</p>

### Explainability (SHAP)

<p align="center">
  <img src="figures/gb_shap_summary.png" width="45%" alt="SHAP summary plot, LightGBM">
  <img src="figures/gb_shap_bar.png" width="45%" alt="SHAP mean absolute importance, LightGBM">
</p>
<p align="center">
  <img src="figures/mlp_shap_summary.png" width="45%" alt="SHAP summary plot, MLP v2">
  <img src="figures/mlp_shap_bar.png" width="45%" alt="SHAP mean absolute importance, MLP v2">
</p>

## Notes and limitations

* **Single hold-out split.** Hyper-parameters and thresholds were tuned on the training set (LR:
  validation split; RF/GB: cross-validation). The MLP F1-optimal threshold was chosen on the test
  set, as in the original experiments, so its test metrics are slightly optimistic.
* The LR validation split size (20 % of the training set) is an assumption (the project report does not
  state it); re-running reproduces the reported tuned model exactly.
* LightGBM runs on CPU by default (the original runs used a GPU). Set `LGBM_DEVICE=gpu` if you have
  a GPU-enabled build.
* MLP and LR SHAP values in the figures are approximations computed with `KernelExplainer` on 100 background
  and 100 test samples. The web demo uses exact `TreeExplainer` values for LightGBM.
* The precision of the diabetic class is low (~0.30) by design: the thresholds trade precision for recall.

## Reproducibility

Local run on Windows (`run_all.ps1 -Fast`, scikit-learn 1.x, CPU):

| Model | Project report | Local run |
|---|---|---|
| Logistic Regression (tuned) | recall 0.8099, AUC 0.8197 | identical (TN 29,971 / FP 13,696 / FN 1,344 / TP 5,725) |
| Random Forest (tuned) | recall 0.80, threshold 0.4764 | identical (TN 30,391 / FP 13,276 / FN 1,413 / TP 5,656) |
| Gradient Boosting, binary | recall 0.81, AUC 0.82789 | identical (TN 30,130 / FP 13,537 / FN 1,308 / TP 5,761) |
| MLP v2 | threshold 0.19, recall 0.6305, acc 0.7985 | threshold 0.22, recall 0.6227, acc 0.8017 |

* **MLP:** neural-network training is not bit-reproducible across library versions / hardware (the report's
  runs were on Google Colab), so the learned weights, and therefore the F1-optimal threshold, differ a little.
  The conclusions do not change (ROC-AUC 0.826 in both).
* **LightGBM `--fast`:** the *custom-loss* and *balanced* variants are trained with the best parameters of the
  *binary* model instead of their own searches, so their numbers differ slightly from Models 1 and 3 of the
  report. Run `python src/04_gradient_boosting.py` without `--fast` to search each variant separately.
* **Web demo:** `demo/export_artifacts.py` (pinned versions in `demo/requirements-export.txt`) reproduces the
  four local-run confusion matrices above exactly before exporting the model.

## Repository structure

```
.
├── src/
│   ├── common.py                    # paths, data loading/split, metrics, and SHAP helpers
│   ├── 01_data_preparation.py       # data checks, stratified split (Excel or UCI download)
│   ├── 02_logistic_regression.py    # normal / balanced / tuned LR + SHAP
│   ├── 03_random_forest.py          # RF, RandomizedSearchCV, threshold tuning
│   ├── 04_gradient_boosting.py      # LightGBM: custom loss / binary / balanced + SHAP
│   ├── 05_mlp_neural_network.py     # MLP original / v2 / v3 / v4 + SHAP
│   └── 06_cross_model_comparison.py # Table + charts comparing all models
├── demo/                            # interactive web demo
│   ├── export_artifacts.py          # retrains/verifies the final model, exports metrics, threshold curve, presets
│   ├── artifacts/                   # model.joblib · metrics.json · presets.json
│   ├── backend/                     # FastAPI + LightGBM + SHAP API, Dockerfile, pytest suite
│   ├── frontend/                    # Vite + React + TypeScript + Tailwind + Recharts
│   └── DEPLOY.md                    # local run and deployment guide (Render + Vercel)
├── .github/workflows/backend-ci.yml # API tests + Docker build/smoke test
├── diabetes_train_test_split.xlsx   # post-processed data (sheets "train" and "test")
├── run_all.ps1                      # full pipeline on Windows (creates .venv, installs deps)
├── run_all.sh                       # same for WSL / Linux / macOS
├── requirements.txt
├── .vscode/                         # interpreter + debug configs for VS Code
├── data/                            # created at runtime: CSV cache of the Excel (git-ignored)
├── figures/                         # generated: confusion matrices, SHAP plots, ...
├── results/                         # generated: metrics (JSON/CSV) per model
└── docs/                            # final report and .pptx presentation
```

## Getting started: ML pipeline (Windows + VS Code)

Requirements: Python 3.10+ and Git. (To run the web demo, see [Run the demo locally](#run-the-demo-locally).)

### Quick start

In **PowerShell**:

```powershell
git clone https://github.com/josepjp31/Diabetes-Risk-Prediction.git
cd Diabetes-Risk-Prediction

Set-ExecutionPolicy -Scope Process Bypass   # allow scripts in this PowerShell session only
.\run_all.ps1 -Fast                         # creates .venv, installs requirements and runs every step
```

On WSL / Linux / macOS use `bash run_all.sh --fast` instead (`.ps1` files are PowerShell-only).

### Manual setup (VS Code)

```powershell
Set-ExecutionPolicy -Scope Process Bypass   # must come BEFORE activating the environment

python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt

code .                                      # open in VS Code
```

In VS Code choose the interpreter `.venv` (`Ctrl+Shift+P` → *Python: Select Interpreter*).

### Data

The pipeline reads the post-processed split from **`diabetes_train_test_split.xlsx` in the
repository root** (sheet `train` and sheet `test`, target column `Diabetes_binary`). The first run
converts it to CSV in `data/processed/` (reading the Excel takes about a minute); later runs use the cache.

If you don't have the Excel, either:

```powershell
python src/01_data_preparation.py --export-excel   # downloads from UCI and creates the Excel
```

or just run any script: without an Excel, the dataset is downloaded from UCI and split in the same way
(stratified 80/20, `random_state=42`). The original data come from:

```python
from ucimlrepo import fetch_ucirepo
cdc_diabetes_health_indicators = fetch_ucirepo(id=891)
X = cdc_diabetes_health_indicators.data.features
y = cdc_diabetes_health_indicators.data.targets
```

### Run the pipeline

```powershell
.\run_all.ps1 -Fast      # quick: skips the hyper-parameter searches (uses the best params of the project report)
.\run_all.ps1            # full: reproduces every search (hours)
```

or step by step:

```powershell
python src/01_data_preparation.py     # loads the Excel, caches it as CSV and runs the data checks
python src/02_logistic_regression.py
python src/03_random_forest.py        # add --fast to skip the search
python src/04_gradient_boosting.py    # --model binary to train only the best variant, --fast to skip the search
python src/05_mlp_neural_network.py   # --fast to skip the grid search, --retrain to refit MLP v3/v4
python src/06_cross_model_comparison.py
```

Figures are saved to `figures/` instead of being shown in a window. To display them interactively,
set `SHOW_PLOTS=1` (PowerShell: `$env:SHOW_PLOTS = "1"`).

### Approximate cost

| Script | Full run | `--fast` |
|---|---|---|
| 02 Logistic Regression (6,006 combinations + KernelSHAP) | minutes | — |
| 03 Random Forest | tens of minutes | minutes |
| 04 LightGBM (3 variants) | hours on CPU | minutes |
| 05 MLP (120-fit grid + KernelSHAP) | tens of minutes to hours | minutes |

MLP v3 (SMOTE, ~7 h) and v4 (640-fit search, ~10 h) are **not** re-searched: their results from the
original runs are stored in the script, and `--retrain` refits them with their best parameters.

## Troubleshooting (Windows)

| Symptom | Cause | Fix |
|---|---|---|
| `.\\run\_all.ps1 : El término ... no se reconoce` | The command was copied from rendered Markdown with escaped characters (`\_`, `\\`) | Type or copy it from a code block: `.\run_all.ps1 -Fast` |
| `.\run_all.ps1: command not found` in WSL | `.ps1` is a PowerShell script; Linux can't run it | Use a PowerShell terminal, or `bash run_all.sh --fast` in WSL |
| `.\.venv\Scripts\Activate.ps1` not recognised | `.venv` was never created | `python -m venv .venv` (or just run `.\run_all.ps1`, which creates it) |
| Activation blocked by execution policy | PowerShell policy | `Set-ExecutionPolicy -Scope Process Bypass` |
| `ModuleNotFoundError: No module named 'pandas'` / `'shap'` / `'matplotlib'` | Dependencies are not installed in the interpreter being used (global Python, or a `pip install` that was cancelled with Ctrl+C) | Run `.\run_all.ps1` again (it installs what is missing) or `pip install -r requirements.txt` with `(.venv)` active, and let it finish |
| `.venv` created on Windows doesn't work in WSL (or vice versa) | Windows venvs use `Scripts\`, Linux venvs use `bin/` | WSL uses its own `.venv-linux` (created by `run_all.sh`) |

For problems with the web demo (CORS, cold starts, deployment), see the troubleshooting table in
[`demo/DEPLOY.md`](demo/DEPLOY.md#troubleshooting).

## Disclaimer

This is a technical machine-learning demonstration and coursework project, trained on self-reported survey
answers. It is **not** a medical device and must not be used for clinical diagnosis or treatment decisions.
Diabetes is diagnosed with clinical tests such as HbA1c or fasting plasma glucose; consult a healthcare
professional about any health concern.

## License

Code released under the MIT License.
