import { probability as fmtProb } from "../lib/format";
import { THRESHOLD_MAX, THRESHOLD_MIN, THRESHOLD_STEP, isHighRisk, snapThreshold } from "../lib/threshold";
import type { Prediction } from "../types";

interface Props {
  prediction: Prediction | null;
  threshold: number;
  recommended: number | null;
  prevalence: number | null;
  onThreshold: (t: number) => void;
  predicting: boolean;
  error: string | null;
}

export default function RiskCard({ prediction, threshold, recommended, prevalence, onThreshold, predicting, error }: Props) {
  const p = prediction?.probability ?? null;
  const high = p !== null && isHighRisk(p, threshold);
  const atRecommended = recommended !== null && Math.abs(threshold - recommended) < 1e-9;
  const sliderFill = ((threshold - THRESHOLD_MIN) / (THRESHOLD_MAX - THRESHOLD_MIN)) * 100;

  return (
    <div className="card">
      <div className="grid grid-cols-1 gap-6 p-5 md:grid-cols-[minmax(0,1fr)_minmax(0,1.15fr)]">
        {/* Probability */}
        <div className={`transition-opacity ${predicting ? "opacity-60" : ""}`}>
          <p className="eyebrow">Predicted probability of diabetes</p>
          {p === null ? (
            <div className="mt-3 h-12 w-40 animate-pulse rounded bg-slate-100" />
          ) : (
            <div className="mt-1.5 flex flex-wrap items-baseline gap-3">
              <span className="num text-5xl font-semibold tracking-tight text-ink" aria-live="polite">
                {fmtProb(p)}
              </span>
              <span
                className={`inline-flex items-center gap-1.5 rounded-full px-2.5 py-1 text-xs font-semibold ${
                  high ? "bg-risk-50 text-risk-700" : "bg-protect-50 text-protect-700"
                }`}
              >
                {high ? (
                  <svg viewBox="0 0 16 16" className="h-3.5 w-3.5" fill="currentColor" aria-hidden="true">
                    <path d="M8 1.5a1 1 0 0 1 .87.5l6 10.5A1 1 0 0 1 14 14H2a1 1 0 0 1-.87-1.5l6-10.5A1 1 0 0 1 8 1.5Zm0 4a.75.75 0 0 0-.75.75v3a.75.75 0 0 0 1.5 0v-3A.75.75 0 0 0 8 5.5Zm0 6.75a.9.9 0 1 0 0-1.8.9.9 0 0 0 0 1.8Z" />
                  </svg>
                ) : (
                  <svg viewBox="0 0 16 16" className="h-3.5 w-3.5" fill="currentColor" aria-hidden="true">
                    <path d="M8 1a7 7 0 1 1 0 14A7 7 0 0 1 8 1Zm3.03 4.97a.75.75 0 0 0-1.06 0L7.25 8.69 6.03 7.47a.75.75 0 0 0-1.06 1.06l1.75 1.75a.75.75 0 0 0 1.06 0l3.25-3.25a.75.75 0 0 0 0-1.06Z" />
                  </svg>
                )}
                {high ? "High risk" : "Low risk"}
              </span>
            </div>
          )}

          {/* Probability meter with threshold marker */}
          <div className="relative mt-5 h-2 rounded-full bg-slate-100" aria-hidden="true">
            {p !== null && (
              <div
                className={`absolute inset-y-0 left-0 rounded-full transition-[width] duration-300 ${high ? "bg-risk" : "bg-protect"}`}
                style={{ width: `${Math.max(p * 100, 0.8)}%` }}
              />
            )}
            <div className="absolute -top-1.5 h-5 w-0.5 rounded bg-ink" style={{ left: `calc(${threshold * 100}% - 1px)` }} />
          </div>
          <div className="num mt-1.5 flex justify-between text-[11px] text-ink-4">
            <span>0%</span>
            <span>50%</span>
            <span>100%</span>
          </div>

          <p className="mt-3 text-xs leading-relaxed text-ink-3">
            {p === null ? (
              "Waiting for the first prediction…"
            ) : (
              <>
                {high ? "At or above" : "Below"} the decision threshold of{" "}
                <span className="num font-medium text-ink-2">{fmtProb(threshold)}</span>
                {prevalence !== null && (
                  <>
                    . Diabetes prevalence in the survey is <span className="num font-medium text-ink-2">{fmtProb(prevalence)}</span>
                  </>
                )}
                .
              </>
            )}
          </p>
          {error && (
            <p className="mt-2 text-xs text-risk-700" role="alert">
              Prediction failed: {error}
            </p>
          )}
        </div>

        {/* Threshold control */}
        <div className="rounded-lg border border-line bg-canvas p-4">
          <div className="flex items-baseline justify-between gap-2">
            <label htmlFor="threshold" className="text-sm font-medium text-ink">
              Decision threshold
            </label>
            <span className="num text-lg font-semibold text-ink">{threshold.toFixed(2)}</span>
          </div>
          <input
            id="threshold"
            type="range"
            className="range mt-2"
            min={THRESHOLD_MIN}
            max={THRESHOLD_MAX}
            step={THRESHOLD_STEP}
            value={threshold}
            style={{ ["--fill" as string]: `${sliderFill}%` }}
            onChange={(e) => onThreshold(snapThreshold(Number(e.target.value)))}
            aria-describedby="threshold-help"
          />
          <div className="num flex justify-between text-[11px] text-ink-4">
            <span>{THRESHOLD_MIN.toFixed(2)}</span>
            <span>{THRESHOLD_MAX.toFixed(2)}</span>
          </div>
          <p id="threshold-help" className="mt-2 text-xs leading-relaxed text-ink-3">
            Lower values flag more patients: fewer missed cases (higher recall) at the cost of more false alarms.
            The verdict and the test-set metrics below update instantly.
          </p>
          <button
            type="button"
            disabled={recommended === null || atRecommended}
            onClick={() => recommended !== null && onThreshold(recommended)}
            className="mt-3 inline-flex items-center gap-1.5 rounded-md border border-line bg-white px-3 py-1.5 text-xs font-medium text-ink transition-colors hover:border-ink-4 disabled:cursor-default disabled:text-ink-4 disabled:hover:border-line"
          >
            <svg viewBox="0 0 16 16" className="h-3.5 w-3.5" fill="none" stroke="currentColor" strokeWidth="1.6" aria-hidden="true">
              <path d="M2.5 8a5.5 5.5 0 1 0 1.6-3.9M2.5 2.5v2.6h2.6" strokeLinecap="round" strokeLinejoin="round" />
            </svg>
            {atRecommended ? "Using recall-optimised threshold" : `Reset to recall-optimised (${recommended?.toFixed(2) ?? "—"})`}
          </button>
        </div>
      </div>
    </div>
  );
}
