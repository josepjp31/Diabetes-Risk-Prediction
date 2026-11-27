"""Export the artifacts used by the web demo (run once, locally).

Generates in ``demo/artifacts/``:
  * ``model.joblib``   - final LightGBM model (binary objective), trained exactly as in
                         ``src/04_gradient_boosting.py --model binary --fast``. LightGBM works on the
                         raw columns, so no preprocessing pipeline is needed.
  * ``metrics.json``   - model comparison, test-set threshold curve, feature names and metadata.
  * ``presets.json``   - three representative patient profiles.

The academic code in ``src/`` is not modified: the train/test split is loaded through
``src/common.load_split`` so the demo uses exactly the same data as the project.

The comparison metrics (accuracy, precision, recall, F1, ROC-AUC, confusion matrix) are read from
``results/*_metrics.json``, which hold the project's reproducible local run. PR-AUC was never stored,
so the three baseline models are refit with their documented best hyper-parameters to compute it;
their confusion matrices are checked against the stored ones.

Usage (from the repository root):
    demo/.venv/Scripts/python demo/export_artifacts.py            # Windows
    demo/.venv/bin/python demo/export_artifacts.py                # Linux / macOS
    ... demo/export_artifacts.py --skip-baselines                 # PR-AUC = null for LR / RF / MLP
"""
from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import joblib
import lightgbm
import numpy as np
import pandas as pd
import sklearn
from lightgbm import LGBMClassifier
from sklearn.metrics import average_precision_score, roc_auc_score

DEMO_DIR = Path(__file__).resolve().parent
REPO_ROOT = DEMO_DIR.parent
ARTIFACTS_DIR = DEMO_DIR / "artifacts"
RESULTS_DIR = REPO_ROOT / "results"

sys.path.insert(0, str(REPO_ROOT / "src"))
from common import RANDOM_STATE, load_split  # noqa: E402

# Best hyper-parameters of the project's final model (src/04_gradient_boosting.py).
LGBM_PARAMS = {
    "num_leaves": 15, "n_estimators": 500, "min_child_samples": 20, "learning_rate": 0.05,
    "lambda_l2": 1, "lambda_l1": 1, "feature_fraction": 0.6, "bagging_fraction": 0.8,
}
THRESHOLD_GRID = np.round(np.arange(0.05, 0.9501, 0.01), 2)

# ----------------------------------------------------------------------------- feature metadata
NO_YES = [{"value": 0, "label": "No"}, {"value": 1, "label": "Yes"}]

FEATURE_METADATA: dict[str, dict] = {
    # Clinical
    "HighBP": dict(label="High blood pressure", category="Clinical", type="binary",
                   description="Ever told by a health professional that blood pressure is high."),
    "HighChol": dict(label="High cholesterol", category="Clinical", type="binary",
                     description="Ever told by a health professional that cholesterol is high."),
    "CholCheck": dict(label="Cholesterol check (last 5 years)", category="Clinical", type="binary",
                      description="Had a blood cholesterol check within the past five years."),
    "BMI": dict(label="Body mass index", category="Clinical", type="continuous", step=1, unit="kg/m²",
                description="Body mass index computed from self-reported height and weight."),
    "Stroke": dict(label="History of stroke", category="Clinical", type="binary",
                   description="Ever told they had a stroke."),
    "HeartDiseaseorAttack": dict(label="Heart disease or heart attack", category="Clinical", type="binary",
                                 description="Coronary heart disease or myocardial infarction reported."),
    "GenHlth": dict(label="Self-rated general health", category="Clinical", type="ordinal",
                    options=[{"value": 1, "label": "Excellent"}, {"value": 2, "label": "Very good"},
                             {"value": 3, "label": "Good"}, {"value": 4, "label": "Fair"},
                             {"value": 5, "label": "Poor"}],
                    description="How the respondent rates their own health in general."),
    "MentHlth": dict(label="Poor mental health days", category="Clinical", type="continuous", step=1,
                     unit="days / 30",
                     description="Days in the past 30 when mental health (stress, depression, emotions) was not good."),
    "PhysHlth": dict(label="Poor physical health days", category="Clinical", type="continuous", step=1,
                     unit="days / 30",
                     description="Days in the past 30 when physical health (illness, injury) was not good."),
    "DiffWalk": dict(label="Difficulty walking or climbing stairs", category="Clinical", type="binary",
                     description="Serious difficulty walking or climbing stairs."),
    # Lifestyle
    "Smoker": dict(label="Smoked 100+ cigarettes (lifetime)", category="Lifestyle", type="binary",
                   description="Has smoked at least 100 cigarettes (5 packs) in their entire life."),
    "PhysActivity": dict(label="Physical activity (last 30 days)", category="Lifestyle", type="binary",
                         description="Any physical activity or exercise outside of work in the past 30 days."),
    "Fruits": dict(label="Eats fruit daily", category="Lifestyle", type="binary",
                   description="Consumes fruit one or more times per day."),
    "Veggies": dict(label="Eats vegetables daily", category="Lifestyle", type="binary",
                    description="Consumes vegetables one or more times per day."),
    "HvyAlcoholConsump": dict(label="Heavy alcohol consumption", category="Lifestyle", type="binary",
                              description="Men: more than 14 drinks per week. Women: more than 7 drinks per week."),
    # Demographics & healthcare access
    "Sex": dict(label="Sex", category="Demographics", type="binary",
                options=[{"value": 0, "label": "Female"}, {"value": 1, "label": "Male"}],
                description="Biological sex as reported in the survey."),
    "Age": dict(label="Age group", category="Demographics", type="ordinal",
                options=[{"value": 1, "label": "18–24"}, {"value": 2, "label": "25–29"},
                         {"value": 3, "label": "30–34"}, {"value": 4, "label": "35–39"},
                         {"value": 5, "label": "40–44"}, {"value": 6, "label": "45–49"},
                         {"value": 7, "label": "50–54"}, {"value": 8, "label": "55–59"},
                         {"value": 9, "label": "60–64"}, {"value": 10, "label": "65–69"},
                         {"value": 11, "label": "70–74"}, {"value": 12, "label": "75–79"},
                         {"value": 13, "label": "80+"}],
                description="Age bracket in five-year groups."),
    "Education": dict(label="Education level", category="Demographics", type="ordinal",
                      options=[{"value": 1, "label": "Never attended school / kindergarten"},
                               {"value": 2, "label": "Elementary (grades 1–8)"},
                               {"value": 3, "label": "Some high school (grades 9–11)"},
                               {"value": 4, "label": "High school graduate / GED"},
                               {"value": 5, "label": "Some college or technical school"},
                               {"value": 6, "label": "College graduate (4+ years)"}],
                      description="Highest grade or year of school completed."),
    "Income": dict(label="Household income", category="Demographics", type="ordinal",
                   options=[{"value": 1, "label": "Less than $10k"}, {"value": 2, "label": "$10k–$15k"},
                            {"value": 3, "label": "$15k–$20k"}, {"value": 4, "label": "$20k–$25k"},
                            {"value": 5, "label": "$25k–$35k"}, {"value": 6, "label": "$35k–$50k"},
                            {"value": 7, "label": "$50k–$75k"}, {"value": 8, "label": "$75k or more"}],
                   description="Annual household income from all sources."),
    "AnyHealthcare": dict(label="Has health care coverage", category="Demographics", type="binary",
                          description="Has any kind of health care coverage (insurance, prepaid plans, Medicare...)."),
    "NoDocbcCost": dict(label="Skipped doctor due to cost", category="Demographics", type="binary",
                        description="Needed to see a doctor in the past 12 months but could not because of cost."),
}

# ----------------------------------------------------------------------------- presets
PRESETS = {
    "low_risk": {
        "name": "Active young adult",
        "summary": "32-year-old woman, normal weight, no cardiometabolic history, exercises regularly.",
        "values": dict(HighBP=0, HighChol=0, CholCheck=1, BMI=22, Smoker=0, Stroke=0,
                       HeartDiseaseorAttack=0, PhysActivity=1, Fruits=1, Veggies=1,
                       HvyAlcoholConsump=0, AnyHealthcare=1, NoDocbcCost=0, GenHlth=1,
                       MentHlth=2, PhysHlth=0, DiffWalk=0, Sex=0, Age=3, Education=6, Income=8),
    },
    "borderline": {
        "name": "Middle-aged, overweight",
        "summary": "52-year-old man, overweight with high blood pressure, good self-rated health, lightly active.",
        "values": dict(HighBP=1, HighChol=0, CholCheck=1, BMI=29, Smoker=1, Stroke=0,
                       HeartDiseaseorAttack=0, PhysActivity=1, Fruits=0, Veggies=1,
                       HvyAlcoholConsump=0, AnyHealthcare=1, NoDocbcCost=0, GenHlth=3,
                       MentHlth=3, PhysHlth=4, DiffWalk=0, Sex=1, Age=7, Education=5, Income=6),
    },
    "high_risk": {
        "name": "Older adult, cardiometabolic",
        "summary": "67-year-old woman with obesity, hypertension, high cholesterol and fair self-rated health.",
        "values": dict(HighBP=1, HighChol=1, CholCheck=1, BMI=36, Smoker=1, Stroke=0,
                       HeartDiseaseorAttack=1, PhysActivity=0, Fruits=0, Veggies=1,
                       HvyAlcoholConsump=0, AnyHealthcare=1, NoDocbcCost=0, GenHlth=4,
                       MentHlth=5, PhysHlth=15, DiffWalk=1, Sex=0, Age=10, Education=4, Income=3),
    },
}


# ----------------------------------------------------------------------------- helpers
def confusion(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    return {
        "tp": int(((y_pred == 1) & (y_true == 1)).sum()),
        "fp": int(((y_pred == 1) & (y_true == 0)).sum()),
        "tn": int(((y_pred == 0) & (y_true == 0)).sum()),
        "fn": int(((y_pred == 0) & (y_true == 1)).sum()),
    }


def rates(c: dict) -> dict:
    tp, fp, tn, fn = c["tp"], c["fp"], c["tn"], c["fn"]
    recall = tp / (tp + fn) if tp + fn else 0.0
    precision = tp / (tp + fp) if tp + fp else 0.0
    specificity = tn / (tn + fp) if tn + fp else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    accuracy = (tp + tn) / (tp + fp + tn + fn)
    return {"recall": recall, "precision": precision, "specificity": specificity, "f1": f1,
            "accuracy": accuracy, "false_negative_rate": 1.0 - recall if tp + fn else 0.0}


def threshold_curve(y_true: np.ndarray, proba: np.ndarray) -> list[dict]:
    rows = []
    for t in THRESHOLD_GRID:
        c = confusion(y_true, (proba >= t).astype(int))
        r = rates(c)
        rows.append({"threshold": float(t),
                     **{k: round(v, 6) for k, v in r.items() if k != "accuracy"},
                     "accuracy": round(r["accuracy"], 6), **c})
    return rows


def load_result(stem: str) -> dict:
    return json.loads((RESULTS_DIR / f"{stem}_metrics.json").read_text(encoding="utf-8"))


def check_confusion(name: str, got: dict, stored: dict) -> bool:
    same = all(got[k] == stored[k] for k in ("tp", "fp", "tn", "fn"))
    status = "OK (identical)" if same else "differs"
    print(f"  {name:<22} confusion check: {status}  got={got}  stored="
          f"{ {k: stored[k] for k in ('tp', 'fp', 'tn', 'fn')} }")
    return same


def baseline_pr_aucs(X_train, X_test, y_train, y_test) -> dict:
    """Refit LR / RF / MLP with their documented best params to obtain test PR-AUC."""
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import train_test_split
    from sklearn.neural_network import MLPClassifier
    from sklearn.preprocessing import StandardScaler

    y_te = np.asarray(y_test)
    out = {}

    # Logistic Regression: fit on the 80 % training part of the validation split (as in 02_*.py)
    t0 = time.time()
    lr_res = load_result("logistic_regression_tuned")
    X_tr, _, y_tr, _ = train_test_split(X_train, y_train, test_size=0.2,
                                        random_state=RANDOM_STATE, stratify=y_train)
    scaler = StandardScaler().fit(X_tr)
    lr = LogisticRegression(C=0.001, penalty="l2", solver="liblinear", class_weight="balanced",
                            max_iter=3000, random_state=RANDOM_STATE).fit(scaler.transform(X_tr), y_tr)
    p = lr.predict_proba(scaler.transform(X_test))[:, 1]
    out["logistic_regression"] = {
        "pr_auc": float(average_precision_score(y_te, p)),
        "reproduced": check_confusion("Logistic Regression",
                                      confusion(y_te, (p >= lr_res["threshold"]).astype(int)), lr_res),
    }
    print(f"    ({time.time() - t0:.0f}s)")

    # Random Forest
    t0 = time.time()
    rf_res = load_result("random_forest_tuned")
    rf = RandomForestClassifier(random_state=RANDOM_STATE, n_jobs=-1, **rf_res["params"]).fit(X_train, y_train)
    p = rf.predict_proba(X_test)[:, 1]
    out["random_forest"] = {
        "pr_auc": float(average_precision_score(y_te, p)),
        "reproduced": check_confusion("Random Forest",
                                      confusion(y_te, (p >= rf_res["threshold"]).astype(int)), rf_res),
    }
    print(f"    ({time.time() - t0:.0f}s)")

    # MLP v2 (StandardScaler + best grid params; the threshold is a post-hoc choice)
    t0 = time.time()
    mlp_res = load_result("mlp_v2")
    scaler = StandardScaler().fit(X_train)
    mlp = MLPClassifier(random_state=RANDOM_STATE, hidden_layer_sizes=(128, 64), activation="relu",
                        alpha=0.0001, max_iter=300, early_stopping=True).fit(scaler.transform(X_train), y_train)
    p = mlp.predict_proba(scaler.transform(X_test))[:, 1]
    out["mlp"] = {
        "pr_auc": float(average_precision_score(y_te, p)),
        "reproduced": check_confusion("MLP v2",
                                      confusion(y_te, (p >= mlp_res["threshold"]).astype(int)), mlp_res),
    }
    print(f"    ({time.time() - t0:.0f}s)")
    return out


def comparison_entry(key, name, description, stored, pr_auc, reproduced, *, threshold, threshold_note,
                     is_best) -> dict:
    return {
        "key": key, "name": name, "description": description, "is_best": is_best,
        "threshold": threshold, "threshold_note": threshold_note,
        "roc_auc": round(stored["roc_auc"], 4),
        "pr_auc": None if pr_auc is None else round(pr_auc, 4),
        "f1": round(stored["f1"], 4), "recall": round(stored["recall"], 4),
        "precision": round(stored["precision"], 4), "accuracy": round(stored["accuracy"], 4),
        "confusion": {k: stored[k] for k in ("tp", "fp", "tn", "fn")},
        "pr_auc_reproduced_exactly": reproduced,
    }


def validate_presets(feature_names: list[str], X_train: pd.DataFrame) -> None:
    for key, preset in PRESETS.items():
        values = preset["values"]
        missing = set(feature_names) - set(values)
        extra = set(values) - set(feature_names)
        if missing or extra:
            raise ValueError(f"Preset {key}: missing={missing} extra={extra}")
        for f, v in values.items():
            meta = FEATURE_METADATA[f]
            if not meta["min"] <= v <= meta["max"]:
                raise ValueError(f"Preset {key}: {f}={v} outside [{meta['min']}, {meta['max']}]")


# ----------------------------------------------------------------------------- main
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--skip-baselines", action="store_true",
                        help="do not refit LR / RF / MLP (their PR-AUC is stored as null)")
    args = parser.parse_args()
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

    print("Loading train/test split through src/common.load_split ...")
    X_train, X_test, y_train, y_test = load_split()
    feature_names = list(X_train.columns)
    y_te = np.asarray(y_test)
    print(f"  train {X_train.shape}  test {X_test.shape}  features={len(feature_names)}")

    # -- final model -----------------------------------------------------------------------
    print("\nTraining final LightGBM (binary objective) ...")
    t0 = time.time()
    model = LGBMClassifier(objective="binary", random_state=RANDOM_STATE, verbose=-1, n_jobs=-1,
                           device="cpu", **LGBM_PARAMS)
    model.fit(X_train, y_train)
    print(f"  trained in {time.time() - t0:.1f}s")

    gb_res = load_result("gradient_boosting_binary")
    raw = model.predict(X_test, raw_score=True)
    proba = model.predict_proba(X_test)[:, 1]
    gb_reproduced = check_confusion("LightGBM", confusion(y_te, (raw > gb_res["threshold"]).astype(int)), gb_res)
    if not gb_reproduced:
        raise SystemExit("The LightGBM model does not reproduce the project's results - aborting.")
    gb_roc, gb_pr = float(roc_auc_score(y_te, proba)), float(average_precision_score(y_te, proba))
    print(f"  ROC-AUC {gb_roc:.4f} (stored {gb_res['roc_auc']:.4f})  PR-AUC {gb_pr:.4f}")

    model_path = ARTIFACTS_DIR / "model.joblib"
    joblib.dump(model, model_path, compress=3)

    # Recommended threshold: the project's raw-score threshold mapped to probability space,
    # and its grid counterpart (largest grid value not above it, so test recall stays >= project recall).
    exact_threshold = float(1.0 / (1.0 + np.exp(-gb_res["threshold"])))
    grid_threshold = float(THRESHOLD_GRID[THRESHOLD_GRID <= exact_threshold + 1e-9].max())

    # -- baselines -------------------------------------------------------------------------
    pr = {}
    if not args.skip_baselines:
        print("\nRefitting baseline models to compute PR-AUC (one-off, several minutes) ...")
        pr = baseline_pr_aucs(X_train, X_test, y_train, y_test)

    def pr_of(key):
        return (pr[key]["pr_auc"], pr[key]["reproduced"]) if key in pr else (None, None)

    lr_res, rf_res, mlp_res = (load_result(s) for s in ("logistic_regression_tuned", "random_forest_tuned", "mlp_v2"))
    models_comparison = [
        comparison_entry("logistic_regression", "Logistic Regression",
                         "L2, liblinear, class_weight=balanced, C=0.001", lr_res, *pr_of("logistic_regression"),
                         threshold=round(lr_res["threshold"], 4),
                         threshold_note="Highest validation recall with accuracy >= 0.70", is_best=False),
        comparison_entry("random_forest", "Random Forest",
                         "400 trees, max_depth=10, min_samples_leaf=10, balanced", rf_res, *pr_of("random_forest"),
                         threshold=round(rf_res["threshold"], 4),
                         threshold_note="Max precision with OOF recall >= 0.80", is_best=False),
        comparison_entry("lightgbm", "LightGBM",
                         "Binary objective, 500 trees, 15 leaves, lr=0.05", gb_res, gb_pr, True,
                         threshold=round(exact_threshold, 4),
                         threshold_note="Max precision with OOF recall >= 0.814", is_best=True),
        comparison_entry("mlp", "MLP Neural Network",
                         "128-64 ReLU, alpha=1e-4, early stopping", mlp_res, *pr_of("mlp"),
                         threshold=round(mlp_res["threshold"], 4),
                         threshold_note="F1-optimal threshold on the test set", is_best=False),
    ]

    # -- feature metadata ------------------------------------------------------------------
    for f in feature_names:
        meta = FEATURE_METADATA[f]
        meta["min"], meta["max"] = int(X_train[f].min()), int(X_train[f].max())
        meta.setdefault("step", 1)
        if meta["type"] == "binary":
            meta.setdefault("options", NO_YES)
        meta.setdefault("options", None)
        meta.setdefault("unit", None)
        meta["default"] = int(X_train[f].median())
    validate_presets(feature_names, X_train)

    curve = threshold_curve(y_te, proba)
    n_pos = int(y_te.sum())
    metrics = {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "model": {
            "name": "LightGBM", "objective": "binary", "params": LGBM_PARAMS,
            "lightgbm_version": lightgbm.__version__, "sklearn_version": sklearn.__version__,
            "python_version": platform.python_version(),
        },
        "dataset": {
            "name": "CDC Diabetes Health Indicators (BRFSS 2015)",
            "source": "UCI Machine Learning Repository, id 891",
            "n_train": int(len(X_train)), "n_test": int(len(X_test)),
            "test_positives": n_pos, "test_negatives": int(len(y_te) - n_pos),
            "positive_rate": round(float(np.asarray(y_train).mean()), 4),
            "imbalance_ratio": round(float((len(y_te) - n_pos) / n_pos), 2),
        },
        "recommended_threshold": {
            "value": grid_threshold, "exact": round(exact_threshold, 6),
            "raw_score": gb_res["threshold"],
            "description": ("Project threshold chosen on 5-fold out-of-fold predictions to keep recall "
                            ">= 0.814 while maximising precision (raw score mapped to probability)."),
        },
        "test_metrics_at_recommended": {
            "roc_auc": round(gb_roc, 4), "pr_auc": round(gb_pr, 4),
            **{k: round(v, 4) for k, v in rates({k: gb_res[k] for k in ("tp", "fp", "tn", "fn")}).items()},
        },
        "models_comparison": models_comparison,
        "threshold_curve": curve,
        "feature_names": feature_names,
        "feature_metadata": {f: FEATURE_METADATA[f] for f in feature_names},
    }
    (ARTIFACTS_DIR / "metrics.json").write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")

    # -- presets ---------------------------------------------------------------------------
    preset_df = pd.DataFrame([p["values"] for p in PRESETS.values()])[feature_names]
    preset_proba = model.predict_proba(preset_df)[:, 1]
    presets_out = {}
    for (key, preset), p in zip(PRESETS.items(), preset_proba):
        presets_out[key] = {"name": preset["name"], "summary": preset["summary"],
                            "values": {f: int(preset["values"][f]) for f in feature_names},
                            "expected_probability": round(float(p), 6)}
    (ARTIFACTS_DIR / "presets.json").write_text(json.dumps(presets_out, indent=2, ensure_ascii=False), encoding="utf-8")

    # -- report ----------------------------------------------------------------------------
    print("\nPreset probabilities:")
    for key, p in zip(PRESETS, preset_proba):
        print(f"  {key:<11} {p:.4f}")
    if not preset_proba[0] < grid_threshold < preset_proba[2] or not preset_proba[0] < preset_proba[1] < preset_proba[2]:
        raise SystemExit("Presets are not ordered low < borderline < high around the threshold - adjust them.")

    print(f"\nRecommended threshold: {grid_threshold} (exact {exact_threshold:.4f})")
    print("\nArtifacts:")
    for f in ("model.joblib", "metrics.json", "presets.json"):
        path = ARTIFACTS_DIR / f
        print(f"  {path.relative_to(REPO_ROOT)}  {path.stat().st_size / 1024:.0f} KB")


if __name__ == "__main__":
    main()
