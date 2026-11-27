import { fixed, int, pct } from "../lib/format";
import { pointAt } from "../lib/threshold";
import type { Metadata, ModelComparison } from "../types";

type MetricKey = "roc_auc" | "pr_auc" | "recall" | "precision" | "f1" | "accuracy";
const COLUMNS: { key: MetricKey; label: string; hint: string }[] = [
  { key: "roc_auc", label: "ROC-AUC", hint: "Ranking quality across all thresholds" },
  { key: "pr_auc", label: "PR-AUC", hint: "Average precision; sensitive to class imbalance" },
  { key: "recall", label: "Recall", hint: "Share of diabetic patients detected" },
  { key: "precision", label: "Precision", hint: "Share of flagged patients who are diabetic" },
  { key: "f1", label: "F1", hint: "Harmonic mean of precision and recall" },
  { key: "accuracy", label: "Accuracy", hint: "Share of all patients classified correctly" },
];

function best(models: ModelComparison[], key: MetricKey): number {
  return Math.max(...models.map((m) => m[key] ?? -Infinity));
}

export default function ModelEvaluation({ meta }: { meta: Metadata }) {
  const models = meta.models_comparison;
  const ds = meta.dataset;
  const negShare = ds.test_negatives / ds.n_test;
  const at50 = pointAt(meta.threshold_curve, 0.5);
  const atRec = pointAt(meta.threshold_curve, meta.recommended_threshold.value);

  return (
    <section aria-labelledby="evaluation-title" className="mt-10">
      <div className="mb-4">
        <p className="eyebrow">Model evaluation &amp; architecture</p>
        <h2 id="evaluation-title" className="mt-1 text-lg font-semibold text-ink">
          Four model families, one held-out test set
        </h2>
        <p className="num mt-1 max-w-3xl text-sm text-ink-3">
          Each model was tuned on the training split ({int(ds.n_train)} respondents) and evaluated once on a stratified
          20% hold-out ({int(ds.n_test)} respondents). Thresholds are each model's own operating point from the project.
        </p>
      </div>

      <div className="card overflow-x-auto">
        <table className="num w-full min-w-[760px] text-sm">
          <thead>
            <tr className="border-b border-line text-left text-xs text-ink-3">
              <th scope="col" className="px-5 py-3 font-medium">Model</th>
              <th scope="col" className="px-3 py-3 text-right font-medium">Threshold</th>
              {COLUMNS.map((c) => (
                <th key={c.key} scope="col" className="whitespace-nowrap px-3 py-3 text-right font-medium" title={c.hint}>
                  {c.label}
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            {models.map((m) => (
              <tr key={m.key} className={`border-b border-line last:border-0 ${m.is_best ? "bg-brand-50/60" : ""}`}>
                <th scope="row" className="px-5 py-3 text-left font-normal">
                  <span className="flex items-center gap-2">
                    <span className={`font-medium ${m.is_best ? "text-ink" : "text-ink-2"}`}>{m.name}</span>
                    {m.is_best && (
                      <span className="rounded-full border border-brand-600/30 bg-white px-2 py-0.5 text-[10px] font-semibold uppercase tracking-wide text-brand-600">
                        Deployed
                      </span>
                    )}
                  </span>
                  <span className="mt-0.5 block text-xs text-ink-3">{m.description}</span>
                </th>
                <td className="px-3 py-3 text-right text-ink-3" title={m.threshold_note}>
                  {m.threshold.toFixed(3)}
                  {m.key === "mlp" && <sup className="ml-0.5 text-ink-4">*</sup>}
                </td>
                {COLUMNS.map((c) => {
                  const v = m[c.key];
                  const top = v !== null && v === best(models, c.key);
                  return (
                    <td key={c.key} className={`px-3 py-3 text-right ${top ? "font-semibold text-ink" : "text-ink-2"}`}>
                      {fixed(v, 3)}
                    </td>
                  );
                })}
              </tr>
            ))}
          </tbody>
        </table>
        <p className="border-t border-line px-5 py-2.5 text-xs text-ink-3">
          Bold marks the best value per column. <sup>*</sup>The MLP threshold maximises F1 and was chosen on the test set,
          so its test metrics are slightly optimistic. All ROC-AUCs sit between 0.82 and 0.83: the survey features, not
          model capacity, are the limiting factor. LightGBM was selected for the highest recall and ROC-AUC.
        </p>
      </div>

      <div className="mt-5 grid grid-cols-1 gap-5 lg:grid-cols-2">
        {/* Imbalance */}
        <div className="card p-5">
          <h3 className="text-sm font-semibold text-ink">The class-imbalance challenge</h3>
          <div className="mt-3">
            <div className="flex h-3 overflow-hidden rounded-full" aria-hidden="true">
              <div className="bg-slate-300" style={{ width: `${negShare * 100}%` }} />
              <div className="ml-0.5 bg-brand-600" style={{ width: `${(1 - negShare) * 100}%` }} />
            </div>
            <div className="num mt-1.5 flex justify-between text-xs text-ink-3">
              <span>No diabetes · {pct(negShare)}</span>
              <span>Diabetes · {pct(1 - negShare)}</span>
            </div>
          </div>
          <p className="num mt-3 text-sm leading-relaxed text-ink-2">
            Only about one respondent in seven has diabetes (≈{ds.imbalance_ratio.toFixed(1)} : 1). A model that always
            answers “no diabetes” would be {pct(negShare, 0)} accurate and clinically useless, so accuracy is the wrong
            target.
          </p>
          {at50 && atRec && (
            <p className="num mt-2 text-sm leading-relaxed text-ink-2">
              With the default 0.50 threshold, LightGBM detects just{" "}
              <span className="font-semibold text-ink">{pct(at50.recall)}</span> of diabetic patients. Lowering it to{" "}
              {atRec.threshold.toFixed(2)} raises recall to <span className="font-semibold text-ink">{pct(atRec.recall)}</span>,
              cutting missed cases from {int(at50.fn)} to {int(atRec.fn)}, at the price of more false alarms (precision{" "}
              {pct(at50.precision, 0)} → {pct(atRec.precision, 0)}).
            </p>
          )}
          <p className="mt-2 text-sm leading-relaxed text-ink-2">
            In screening a missed case costs far more than a follow-up test, so the threshold is tuned for recall: the
            model is a wide net that sends people for a proper clinical test, not a diagnosis.
          </p>
        </div>

        {/* Architecture */}
        <div className="card p-5">
          <h3 className="text-sm font-semibold text-ink">How this demo works</h3>
          <ol className="mt-3 space-y-3 text-sm text-ink-2">
            {[
              ["Data", `CDC BRFSS 2015 Diabetes Health Indicators: ${int(ds.n_train + ds.n_test)} survey respondents, 21 self-reported indicators, stratified 80/20 split.`],
              ["Model", "LightGBM gradient-boosted trees (binary objective, 500 trees, 15 leaves) on the raw integer-coded answers. No scaling or encoding needed."],
              ["Threshold", `Picked on 5-fold out-of-fold predictions to keep recall ≥ 81.4% while maximising precision (≈ ${meta.recommended_threshold.exact.toFixed(3)} in probability).`],
              ["Explanations", "Exact TreeSHAP values computed per request on the server; they add up, in log-odds, to the predicted probability."],
              ["Serving", "FastAPI in a Docker container on Hugging Face Spaces; this React + TypeScript interface is a static site on Vercel."],
            ].map(([title, body], i) => (
              <li key={title} className="flex gap-3">
                <span className="num mt-px flex h-5 w-5 shrink-0 items-center justify-center rounded-full border border-line text-[11px] font-semibold text-ink-3">
                  {i + 1}
                </span>
                <span>
                  <span className="font-medium text-ink">{title}.</span> {body}
                </span>
              </li>
            ))}
          </ol>
        </div>
      </div>
    </section>
  );
}
