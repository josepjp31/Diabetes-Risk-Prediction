export type Category = "Clinical" | "Lifestyle" | "Demographics";
export type FeatureType = "binary" | "continuous" | "ordinal";

export interface FeatureOption {
  value: number;
  label: string;
}

export interface FeatureMeta {
  label: string;
  category: Category;
  type: FeatureType;
  min: number;
  max: number;
  step: number;
  options: FeatureOption[] | null;
  unit: string | null;
  default: number;
  description: string;
}

export type PatientValues = Record<string, number>;

export interface Preset {
  name: string;
  summary: string;
  values: PatientValues;
  expected_probability: number;
}

export interface Confusion {
  tp: number;
  fp: number;
  tn: number;
  fn: number;
}

export interface ModelComparison {
  key: string;
  name: string;
  description: string;
  is_best: boolean;
  threshold: number;
  threshold_note: string;
  roc_auc: number;
  pr_auc: number | null;
  f1: number;
  recall: number;
  precision: number;
  accuracy: number;
  confusion: Confusion;
}

export interface ThresholdPoint extends Confusion {
  threshold: number;
  recall: number;
  precision: number;
  specificity: number;
  f1: number;
  accuracy: number;
  false_negative_rate: number;
}

export interface Metadata {
  model_name: string;
  feature_names: string[];
  feature_metadata: Record<string, FeatureMeta>;
  presets: Record<string, Preset>;
  models_comparison: ModelComparison[];
  threshold_curve: ThresholdPoint[];
  recommended_threshold: { value: number; exact: number; raw_score: number; description: string };
  test_metrics_at_recommended: Record<string, number>;
  dataset: {
    name: string;
    source: string;
    n_train: number;
    n_test: number;
    test_positives: number;
    test_negatives: number;
    positive_rate: number;
    imbalance_ratio: number;
  };
}

export interface Health {
  status: "ok" | "loading";
  model_loaded: boolean;
  startup_ms: number | null;
  model_type: string | null;
}

export interface ShapContribution {
  feature: string;
  label: string;
  category: Category;
  value: number;
  display_value: string;
  shap_value: number;
}

export interface SummaryFactor {
  feature: string;
  label: string;
  shap_value: number;
}

export interface Prediction {
  probability: number;
  base_value: number;
  base_probability: number;
  output_space: "log_odds";
  shap_contributions: ShapContribution[];
  top_summary: {
    direction: "risk" | "protective";
    risk_factors: SummaryFactor[];
    protective_factors: SummaryFactor[];
    protective_factor: SummaryFactor | null;
    text: string;
  };
  latency_ms: number;
}
