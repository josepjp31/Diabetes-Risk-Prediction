"""Inference engine: loads the artifacts once and serves predictions with SHAP explanations."""
from __future__ import annotations

import json
import logging
import math
import os
import time
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import shap

logger = logging.getLogger("inference")

ARTIFACT_FILES = ("model.joblib", "metrics.json", "presets.json")
RELEVANT_SHAP = 0.05  # log-odds; smaller upward contributions are not worth mentioning in a low-risk summary


def resolve_artifacts_dir() -> Path:
    """Locate the artifacts directory.

    Order: ``$ARTIFACTS_DIR`` -> ``<backend>/artifacts``
    -> ``<demo>/artifacts`` (repository layout).
    """
    here = Path(__file__).resolve()
    candidates = []
    if os.environ.get("ARTIFACTS_DIR"):
        candidates.append(Path(os.environ["ARTIFACTS_DIR"]))
    candidates += [here.parents[1] / "artifacts", here.parents[2] / "artifacts"]
    for path in candidates:
        if all((path / f).exists() for f in ARTIFACT_FILES):
            return path
    raise FileNotFoundError(
        f"Artifacts {ARTIFACT_FILES} not found in any of: {[str(c) for c in candidates]}. "
        "Run demo/export_artifacts.py or set ARTIFACTS_DIR."
    )


def _sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-x))


def positive_class_shap(raw: Any, n_features: int) -> np.ndarray:
    """Normalise the SHAP output to a 2-D array ``(n_samples, n_features)`` for the positive class.

    Depending on the SHAP / LightGBM versions, ``TreeExplainer.shap_values`` returns:
      * a list with one array per class -> take the last (positive) class,
      * a 3-D array ``(n_samples, n_features, n_classes)`` -> take the last class,
      * a 2-D array ``(n_samples, n_features)`` -> already the positive class (log-odds).
    """
    if isinstance(raw, list):
        arr = np.asarray(raw[-1])
    else:
        arr = np.asarray(raw)
        if arr.ndim == 3:
            # (n_samples, n_features, n_classes) in current SHAP; (n_classes, n_samples, n_features)
            # in some older releases.
            arr = arr[:, :, -1] if arr.shape[1] == n_features else arr[-1]
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    if arr.ndim != 2 or arr.shape[1] != n_features:
        raise ValueError(f"Unexpected SHAP output shape {arr.shape} for {n_features} features")
    return arr.astype(float)


def positive_class_base_value(expected: Any) -> float:
    """Return the expected value of the positive class as a scalar float."""
    arr = np.atleast_1d(np.asarray(expected, dtype=float)).ravel()
    if arr.size == 0:
        raise ValueError("Empty SHAP expected_value")
    return float(arr[-1])


@dataclass
class InferenceEngine:
    model: Any
    explainer: shap.TreeExplainer
    metrics: dict
    presets: dict
    artifacts_dir: Path
    startup_ms: float = 0.0
    feature_names: list[str] = field(default_factory=list)
    feature_metadata: dict[str, dict] = field(default_factory=dict)

    # ------------------------------------------------------------------ loading
    @classmethod
    def load(cls, artifacts_dir: Path | None = None) -> "InferenceEngine":
        start = time.perf_counter()
        artifacts_dir = artifacts_dir or resolve_artifacts_dir()
        model = joblib.load(artifacts_dir / "model.joblib")
        metrics = json.loads((artifacts_dir / "metrics.json").read_text(encoding="utf-8"))
        presets = json.loads((artifacts_dir / "presets.json").read_text(encoding="utf-8"))

        feature_names = list(metrics["feature_names"])
        model_features = list(getattr(model, "feature_name_", feature_names))
        if model_features != feature_names:
            raise ValueError(f"Model features {model_features} differ from metrics.json {feature_names}")

        explainer = shap.TreeExplainer(model)
        engine = cls(model=model, explainer=explainer, metrics=metrics, presets=presets,
                     artifacts_dir=artifacts_dir, feature_names=feature_names,
                     feature_metadata=metrics["feature_metadata"])
        # Warm-up so the first user request does not pay one-off initialisation costs.
        first_preset = next(iter(presets.values()))
        engine.predict(first_preset["values"])
        engine.startup_ms = round((time.perf_counter() - start) * 1000, 1)
        logger.info("Inference engine ready in %.0f ms (artifacts: %s)", engine.startup_ms, artifacts_dir)
        return engine

    @property
    def model_type(self) -> str:
        return type(self.model).__name__

    @property
    def recommended_threshold(self) -> float:
        return float(self.metrics["recommended_threshold"]["value"])

    # ------------------------------------------------------------------ inference
    def _frame(self, values: dict[str, Any]) -> pd.DataFrame:
        missing = [f for f in self.feature_names if f not in values]
        if missing:
            raise ValueError(f"Missing features: {missing}")
        row = [[values[f] for f in self.feature_names]]  # strict column order
        return pd.DataFrame(row, columns=self.feature_names).astype("int64")

    def display_value(self, feature: str, value: int) -> str:
        meta = self.feature_metadata[feature]
        for opt in meta.get("options") or []:
            if opt["value"] == value:
                return opt["label"]
        unit = meta.get("unit")
        if feature == "BMI":
            return f"{value} {unit}" if unit else str(value)
        if unit and unit.startswith("days"):
            return f"{value} day" + ("" if value == 1 else "s")
        return str(value)

    def predict(self, values: dict[str, Any]) -> dict:
        X = self._frame(values)
        probability = float(self.model.predict_proba(X)[0, 1])

        with warnings.catch_warnings():
            # SHAP warns that LightGBM binary output "changed to a list"; handled by positive_class_shap.
            warnings.filterwarnings("ignore", message=".*shap values output has changed.*")
            raw_shap = self.explainer.shap_values(X)
        contributions = positive_class_shap(raw_shap, len(self.feature_names))[0]
        base_value = positive_class_base_value(self.explainer.expected_value)

        rows = [
            {
                "feature": f,
                "label": self.feature_metadata[f]["label"],
                "category": self.feature_metadata[f]["category"],
                "value": int(X.iloc[0][f]),
                "display_value": self.display_value(f, int(X.iloc[0][f])),
                "shap_value": float(s),
            }
            for f, s in zip(self.feature_names, contributions)
        ]
        rows.sort(key=lambda r: abs(r["shap_value"]), reverse=True)

        return {
            "probability": probability,
            "base_value": base_value,
            "base_probability": _sigmoid(base_value),
            "output_space": "log_odds",
            "shap_contributions": rows,
            "top_summary": self.summarise(rows),
        }

    @staticmethod
    def summarise(rows: list[dict]) -> dict:
        """Plain-language summary of the main SHAP drivers.

        ``rows`` must be sorted by ``abs(shap_value)`` descending. The narrative follows whichever side
        dominates: if the contributions sum to a negative value (prediction below the model's log-odds
        baseline), the two main protective factors lead and the top risk factor is only mentioned when
        it carries real weight (>= RELEVANT_SHAP); otherwise the two main risk factors lead, followed
        by the main protective factor.
        """
        positives = [r for r in rows if r["shap_value"] > 0]
        negatives = [r for r in rows if r["shap_value"] < 0]
        protective_dominates = sum(r["shap_value"] for r in rows) < 0

        def phrase(r: dict) -> str:
            return f"{r['label'].lower()} ({r['display_value']})"

        def joined(items: list[dict]) -> str:
            return " and ".join(phrase(r) for r in items)

        if protective_dominates:
            protective = negatives[:2]
            risk = [r for r in positives[:1] if r["shap_value"] >= RELEVANT_SHAP]
            text = f"Low risk is driven mainly by {joined(protective)}"
            if risk:
                text += f", slightly offset by {phrase(risk[0])}"
            text += "."
        else:
            risk = positives[:2]
            protective = negatives[:1]
            if risk:
                text = f"Risk is driven mainly by {joined(risk)}"
                if protective:
                    text += f", while {phrase(protective[0])} lowers it"
                text += "."
            else:
                text = "No individual factor moves the prediction noticeably."

        def factor(r: dict) -> dict:
            return {"feature": r["feature"], "label": r["label"], "shap_value": r["shap_value"]}

        return {
            "direction": "protective" if protective_dominates else "risk",
            "risk_factors": [factor(r) for r in risk],
            "protective_factors": [factor(r) for r in protective],
            "protective_factor": factor(protective[0]) if protective else None,
            "text": text,
        }
