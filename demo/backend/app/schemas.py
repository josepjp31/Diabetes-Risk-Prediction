"""Request / response schemas (Pydantic v2)."""
from __future__ import annotations

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field

Binary = Annotated[int, Field(ge=0, le=1)]


class PatientFeatures(BaseModel):
    """The 21 CDC BRFSS indicators expected by the model (integer-coded, as in the survey)."""

    model_config = ConfigDict(
        extra="forbid",
        json_schema_extra={"example": {
            "HighBP": 1, "HighChol": 0, "CholCheck": 1, "BMI": 29, "Smoker": 1, "Stroke": 0,
            "HeartDiseaseorAttack": 0, "PhysActivity": 1, "Fruits": 0, "Veggies": 1,
            "HvyAlcoholConsump": 0, "AnyHealthcare": 1, "NoDocbcCost": 0, "GenHlth": 3,
            "MentHlth": 3, "PhysHlth": 4, "DiffWalk": 0, "Sex": 1, "Age": 7, "Education": 5,
            "Income": 6,
        }},
    )

    HighBP: Binary
    HighChol: Binary
    CholCheck: Binary
    BMI: Annotated[int, Field(ge=12, le=98, description="Body mass index (kg/m²)")]
    Smoker: Binary
    Stroke: Binary
    HeartDiseaseorAttack: Binary
    PhysActivity: Binary
    Fruits: Binary
    Veggies: Binary
    HvyAlcoholConsump: Binary
    AnyHealthcare: Binary
    NoDocbcCost: Binary
    GenHlth: Annotated[int, Field(ge=1, le=5, description="1 = excellent ... 5 = poor")]
    MentHlth: Annotated[int, Field(ge=0, le=30, description="Poor mental health days (last 30)")]
    PhysHlth: Annotated[int, Field(ge=0, le=30, description="Poor physical health days (last 30)")]
    DiffWalk: Binary
    Sex: Annotated[int, Field(ge=0, le=1, description="0 = female, 1 = male")]
    Age: Annotated[int, Field(ge=1, le=13, description="Five-year age group, 1 = 18-24 ... 13 = 80+")]
    Education: Annotated[int, Field(ge=1, le=6)]
    Income: Annotated[int, Field(ge=1, le=8)]


# ----------------------------------------------------------------------------- health
class HealthResponse(BaseModel):
    status: Literal["ok", "loading"]
    model_loaded: bool
    startup_ms: float | None
    model_type: str | None


# ----------------------------------------------------------------------------- metadata
class FeatureOption(BaseModel):
    value: int
    label: str


class FeatureMeta(BaseModel):
    label: str
    category: Literal["Clinical", "Lifestyle", "Demographics"]
    type: Literal["binary", "continuous", "ordinal"]
    min: int
    max: int
    step: int
    options: list[FeatureOption] | None = None
    unit: str | None = None
    default: int
    description: str


class Preset(BaseModel):
    name: str
    summary: str
    values: dict[str, int]
    expected_probability: float


class ConfusionCounts(BaseModel):
    tp: int
    fp: int
    tn: int
    fn: int


class ModelComparison(BaseModel):
    key: str
    name: str
    description: str
    is_best: bool
    threshold: float
    threshold_note: str
    roc_auc: float
    pr_auc: float | None
    f1: float
    recall: float
    precision: float
    accuracy: float
    confusion: ConfusionCounts


class ThresholdPoint(BaseModel):
    threshold: float
    recall: float
    precision: float
    specificity: float
    f1: float
    accuracy: float
    false_negative_rate: float
    tp: int
    fp: int
    tn: int
    fn: int


class RecommendedThreshold(BaseModel):
    value: float
    exact: float
    raw_score: float
    description: str


class DatasetInfo(BaseModel):
    name: str
    source: str
    n_train: int
    n_test: int
    test_positives: int
    test_negatives: int
    positive_rate: float
    imbalance_ratio: float


class MetadataResponse(BaseModel):
    model_name: str
    feature_names: list[str]
    feature_metadata: dict[str, FeatureMeta]
    presets: dict[str, Preset]
    models_comparison: list[ModelComparison]
    threshold_curve: list[ThresholdPoint]
    recommended_threshold: RecommendedThreshold
    test_metrics_at_recommended: dict[str, float]
    dataset: DatasetInfo


# ----------------------------------------------------------------------------- predict
class ShapContribution(BaseModel):
    feature: str
    label: str
    category: str
    value: int
    display_value: str
    shap_value: float = Field(description="Contribution in log-odds; positive increases risk")


class SummaryFactor(BaseModel):
    feature: str
    label: str
    shap_value: float


class TopSummary(BaseModel):
    direction: Literal["risk", "protective"] = Field(
        description="Which side dominates: 'protective' when the contributions sum below the baseline")
    risk_factors: list[SummaryFactor] = Field(description="Risk factors mentioned in the text")
    protective_factors: list[SummaryFactor] = Field(description="Protective factors mentioned in the text")
    protective_factor: SummaryFactor | None = Field(description="Main protective factor (first of protective_factors)")
    text: str


class PredictResponse(BaseModel):
    probability: float = Field(ge=0, le=1)
    base_value: float = Field(description="SHAP expected value (log-odds) of the positive class")
    base_probability: float = Field(ge=0, le=1)
    output_space: Literal["log_odds"]
    shap_contributions: list[ShapContribution]
    top_summary: TopSummary
    latency_ms: float
