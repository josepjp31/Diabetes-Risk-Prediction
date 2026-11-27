"""API tests: run from demo/backend with ``pytest``."""
from __future__ import annotations

import math

import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.engine import InferenceEngine, positive_class_base_value, positive_class_shap
from app.main import app
from app.schemas import PatientFeatures

PRESET_KEYS = ("low_risk", "borderline", "high_risk")


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:  # the context manager runs the lifespan (artifact loading)
        yield c


@pytest.fixture(scope="module")
def metadata(client):
    response = client.get("/metadata")
    assert response.status_code == 200
    return response.json()


def predict(client, values):
    response = client.post("/predict", json=values)
    assert response.status_code == 200, response.text
    return response.json()


# ----------------------------------------------------------------------------- /health
def test_health(client):
    body = client.get("/health").json()
    assert body["status"] == "ok"
    assert body["model_loaded"] is True
    assert body["model_type"] == "LGBMClassifier"
    assert body["startup_ms"] > 0


# ----------------------------------------------------------------------------- /metadata
def test_metadata_structure(metadata):
    names = metadata["feature_names"]
    assert len(names) == 21
    assert set(metadata["feature_metadata"]) == set(names)
    assert list(PatientFeatures.model_fields) == names, "Pydantic schema order must match the model"
    assert set(metadata["presets"]) == set(PRESET_KEYS)

    for meta in metadata["feature_metadata"].values():
        assert meta["category"] in {"Clinical", "Lifestyle", "Demographics"}
        assert meta["min"] <= meta["default"] <= meta["max"]
        if meta["type"] in {"binary", "ordinal"}:
            assert [o["value"] for o in meta["options"]] == list(range(meta["min"], meta["max"] + 1))


def test_metadata_models_and_threshold(metadata):
    models = metadata["models_comparison"]
    assert len(models) == 4
    assert [m["name"] for m in models if m["is_best"]] == ["LightGBM"]
    for m in models:
        for key in ("roc_auc", "f1", "recall", "precision"):
            assert 0 < m[key] < 1
    best = next(m for m in models if m["is_best"])
    assert best["roc_auc"] == max(m["roc_auc"] for m in models)

    curve = metadata["threshold_curve"]
    assert len(curve) == 91
    assert curve[0]["threshold"] == pytest.approx(0.05) and curve[-1]["threshold"] == pytest.approx(0.95)
    n_test = metadata["dataset"]["n_test"]
    recalls = [p["recall"] for p in curve]
    assert all(a >= b for a, b in zip(recalls, recalls[1:])), "recall must be non-increasing"
    for p in curve:
        assert p["tp"] + p["fp"] + p["tn"] + p["fn"] == n_test
        assert p["false_negative_rate"] == pytest.approx(1 - p["recall"], abs=1e-6)

    rec = metadata["recommended_threshold"]
    assert 0.05 <= rec["value"] <= rec["exact"] < 0.5
    assert rec["exact"] == pytest.approx(1 / (1 + math.exp(-rec["raw_score"])), abs=1e-6)


# ----------------------------------------------------------------------------- /predict
@pytest.mark.parametrize("key", PRESET_KEYS)
def test_predict_presets(client, metadata, key):
    preset = metadata["presets"][key]
    body = predict(client, preset["values"])

    assert 0 <= body["probability"] <= 1
    assert body["probability"] == pytest.approx(preset["expected_probability"], abs=1e-5)

    contribs = body["shap_contributions"]
    assert [c["feature"] for c in contribs] != []
    assert sorted(c["feature"] for c in contribs) == sorted(metadata["feature_names"])
    abs_values = [abs(c["shap_value"]) for c in contribs]
    assert abs_values == sorted(abs_values, reverse=True)
    for c in contribs:
        assert c["value"] == preset["values"][c["feature"]]
        assert c["label"] == metadata["feature_metadata"][c["feature"]]["label"]

    # SHAP additivity in log-odds: sigmoid(base + sum(shap)) == predicted probability
    logit = body["base_value"] + sum(c["shap_value"] for c in contribs)
    assert 1 / (1 + math.exp(-logit)) == pytest.approx(body["probability"], abs=1e-6)

    summary = body["top_summary"]
    assert len(summary["risk_factors"]) <= 2
    assert len(summary["protective_factors"]) <= 2
    assert all(f["shap_value"] > 0 for f in summary["risk_factors"])
    assert all(f["shap_value"] < 0 for f in summary["protective_factors"])
    if summary["protective_factor"]:
        assert summary["protective_factor"] == summary["protective_factors"][0]
    assert summary["text"]

    # The narrative follows the dominant side: below the baseline <=> negative SHAP sum.
    expected_direction = "protective" if body["probability"] < body["base_probability"] else "risk"
    assert summary["direction"] == expected_direction
    for f in summary["risk_factors"] + summary["protective_factors"]:
        assert f["label"].lower() in summary["text"]


def test_summary_low_risk_highlights_protective_factors(client, metadata):
    body = predict(client, metadata["presets"]["low_risk"]["values"])
    summary = body["top_summary"]
    negatives = [c for c in body["shap_contributions"] if c["shap_value"] < 0]
    top_positive = max(body["shap_contributions"], key=lambda c: c["shap_value"])

    assert body["probability"] < body["base_probability"]
    assert summary["direction"] == "protective"
    assert summary["text"].startswith("Low risk is driven mainly by")
    assert [f["feature"] for f in summary["protective_factors"]] == [c["feature"] for c in negatives[:2]]
    if top_positive["shap_value"] >= 0.05:
        assert [f["feature"] for f in summary["risk_factors"]] == [top_positive["feature"]]
        assert "slightly offset by" in summary["text"]
    else:
        assert summary["risk_factors"] == []
        assert "offset" not in summary["text"]


def test_summary_high_risk_highlights_risk_factors(client, metadata):
    body = predict(client, metadata["presets"]["high_risk"]["values"])
    summary = body["top_summary"]
    positives = [c for c in body["shap_contributions"] if c["shap_value"] > 0]
    negatives = [c for c in body["shap_contributions"] if c["shap_value"] < 0]

    assert summary["direction"] == "risk"
    assert summary["text"].startswith("Risk is driven mainly by")
    assert [f["feature"] for f in summary["risk_factors"]] == [c["feature"] for c in positives[:2]]
    assert [f["feature"] for f in summary["protective_factors"]] == [c["feature"] for c in negatives[:1]]


def _row(feature: str, shap_value: float) -> dict:
    return {"feature": feature, "label": feature.title(), "display_value": "x", "shap_value": shap_value}


@pytest.mark.parametrize("small_positive, mentioned", [(0.049, False), (0.05, True), (0.3, True)])
def test_summarise_protective_offset_threshold(small_positive, mentioned):
    rows = sorted([_row("a", -2.0), _row("b", -1.0), _row("c", small_positive), _row("d", -0.01)],
                  key=lambda r: abs(r["shap_value"]), reverse=True)
    summary = InferenceEngine.summarise(rows)
    assert summary["direction"] == "protective"
    assert summary["text"].startswith("Low risk is driven mainly by a (x) and b (x)")
    assert ("slightly offset by c (x)" in summary["text"]) is mentioned
    assert len(summary["risk_factors"]) == int(mentioned)


def test_summarise_edge_cases():
    only_one_negative = InferenceEngine.summarise([_row("a", -1.0), _row("b", 0.01)])
    assert only_one_negative["text"] == "Low risk is driven mainly by a (x)."
    only_positives = InferenceEngine.summarise([_row("a", 1.0), _row("b", 0.5)])
    assert only_positives["text"] == "Risk is driven mainly by a (x) and b (x)."
    assert only_positives["protective_factor"] is None
    nothing = InferenceEngine.summarise([_row("a", 0.0)])
    assert nothing["direction"] == "risk" and nothing["text"].startswith("No individual factor")


def test_presets_are_ordered(client, metadata):
    p = {k: predict(client, metadata["presets"][k]["values"])["probability"] for k in PRESET_KEYS}
    threshold = metadata["recommended_threshold"]["value"]
    assert p["low_risk"] < threshold < p["high_risk"]
    assert p["low_risk"] < p["borderline"] < p["high_risk"]


def test_predict_is_order_independent(client, metadata):
    values = metadata["presets"]["high_risk"]["values"]
    reversed_values = dict(reversed(list(values.items())))
    assert predict(client, values)["probability"] == predict(client, reversed_values)["probability"]


def test_predict_monotone_risk_factor(client, metadata):
    values = dict(metadata["presets"]["borderline"]["values"])
    lower = predict(client, {**values, "GenHlth": 1})["probability"]
    higher = predict(client, {**values, "GenHlth": 5})["probability"]
    assert higher > lower


# ----------------------------------------------------------------------------- validation
@pytest.mark.parametrize("patch", [
    {"BMI": 5}, {"BMI": 150}, {"HighBP": 2}, {"Age": 0}, {"GenHlth": 6}, {"BMI": 27.5},
    {"Unknown": 1},
])
def test_predict_rejects_invalid(client, metadata, patch):
    values = {**metadata["presets"]["borderline"]["values"], **patch}
    assert client.post("/predict", json=values).status_code == 422


def test_predict_rejects_missing_feature(client, metadata):
    values = dict(metadata["presets"]["borderline"]["values"])
    values.pop("BMI")
    assert client.post("/predict", json=values).status_code == 422


def test_cors_preflight(client):
    response = client.options("/predict", headers={
        "Origin": "http://localhost:5173", "Access-Control-Request-Method": "POST",
        "Access-Control-Request-Headers": "content-type"})
    assert response.status_code == 200
    assert response.headers["access-control-allow-origin"] == "http://localhost:5173"


# ----------------------------------------------------------------------------- SHAP format handling
def test_positive_class_shap_formats():
    n, f = 3, 4
    pos = np.arange(n * f, dtype=float).reshape(n, f)
    neg = -pos
    assert np.array_equal(positive_class_shap(pos, f), pos)                           # 2-D
    assert np.array_equal(positive_class_shap([neg, pos], f), pos)                    # list per class
    assert np.array_equal(positive_class_shap(np.stack([neg, pos], axis=-1), f), pos) # (n, f, classes)
    assert np.array_equal(positive_class_shap(np.stack([neg, pos], axis=0), f), pos)  # (classes, n, f)
    assert np.array_equal(positive_class_shap(pos[0], f), pos[:1])                    # 1-D single row
    with pytest.raises(ValueError):
        positive_class_shap(np.zeros((2, 5)), f)


def test_positive_class_base_value_formats():
    assert positive_class_base_value(-1.5) == -1.5
    assert positive_class_base_value(np.array([1.5, -1.5])) == -1.5
    assert positive_class_base_value([0.2]) == 0.2
    assert isinstance(positive_class_base_value(np.float32(0.5)), float)
