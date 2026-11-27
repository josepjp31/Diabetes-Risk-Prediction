import { useId } from "react";
import type { FeatureMeta } from "../types";

interface Props {
  feature: string;
  meta: FeatureMeta;
  value: number;
  onChange: (feature: string, value: number) => void;
}

function bmiClass(bmi: number): string {
  if (bmi < 18.5) return "Underweight";
  if (bmi < 25) return "Healthy range";
  if (bmi < 30) return "Overweight";
  if (bmi < 35) return "Obesity class I";
  if (bmi < 40) return "Obesity class II";
  return "Obesity class III";
}

const isYesNo = (meta: FeatureMeta) =>
  meta.type === "binary" && (meta.options ?? []).map((o) => o.label).join("/") === "No/Yes";

export default function FieldControl({ feature, meta, value, onChange }: Props) {
  const id = useId();
  const descId = `${id}-desc`;

  const renderLabel = (asGroupTitle = false) => (
    <div className="min-w-0">
      {asGroupTitle ? (
        <p id={`${id}-title`} className="text-sm font-medium text-ink">{meta.label}</p>
      ) : (
        <label htmlFor={id} className="block text-sm font-medium text-ink">
          {meta.label}
        </label>
      )}
      <p id={descId} className="mt-0.5 text-xs leading-snug text-ink-3">
        {meta.description}
      </p>
    </div>
  );
  const label = renderLabel();

  // ── Yes / No toggle ──────────────────────────────────────────────────────────────
  if (isYesNo(meta)) {
    const on = value === 1;
    return (
      <div className="flex items-start justify-between gap-4 py-3">
        {label}
        <button
          id={id}
          type="button"
          role="switch"
          aria-checked={on}
          aria-describedby={descId}
          onClick={() => onChange(feature, on ? 0 : 1)}
          className={`relative mt-0.5 inline-flex h-6 w-11 shrink-0 items-center rounded-full border transition-colors ${
            on ? "border-brand-600 bg-brand-600" : "border-line bg-slate-200"
          }`}
        >
          <span className="sr-only">{on ? "Yes" : "No"}</span>
          <span
            className={`inline-block h-4.5 w-4.5 rounded-full bg-white shadow-sm transition-transform ${
              on ? "translate-x-5.5" : "translate-x-0.5"
            }`}
          />
        </button>
      </div>
    );
  }

  // ── Segmented control: short option lists (sex, general health) ──────────────────
  const options = meta.options ?? [];
  if (options.length > 0 && options.length <= 5) {
    return (
      <div className="py-3">
        <div className="mb-2">{renderLabel(true)}</div>
        <div role="radiogroup" aria-labelledby={`${id}-title`} aria-describedby={descId} className="flex rounded-lg border border-line bg-canvas p-0.5">
          {options.map((opt) => {
            const selected = opt.value === value;
            return (
              <button
                key={opt.value}
                type="button"
                role="radio"
                aria-checked={selected}
                onClick={() => onChange(feature, opt.value)}
                className={`min-w-0 flex-1 whitespace-nowrap rounded-md px-1 py-1.5 text-[11px] font-medium transition-colors sm:px-2 sm:text-xs ${
                  selected ? "border border-line bg-white text-ink shadow-xs" : "border border-transparent text-ink-3 hover:text-ink"
                }`}
              >
                {opt.label}
              </button>
            );
          })}
        </div>
      </div>
    );
  }

  // ── Select: long ordinal scales (age, education, income) ─────────────────────────
  if (options.length > 0) {
    return (
      <div className="py-3">
        <div className="mb-2">{label}</div>
        <select
          id={id}
          aria-describedby={descId}
          value={value}
          onChange={(e) => onChange(feature, Number(e.target.value))}
          className="w-full rounded-lg border border-line bg-white px-3 py-2 text-sm text-ink focus:border-brand-600 focus:outline-none"
        >
          {options.map((opt) => (
            <option key={opt.value} value={opt.value}>
              {opt.label}
            </option>
          ))}
        </select>
      </div>
    );
  }

  // ── Continuous: slider + numeric input ───────────────────────────────────────────
  const fill = ((value - meta.min) / (meta.max - meta.min)) * 100;
  const clamp = (v: number) => Math.min(meta.max, Math.max(meta.min, Math.round(v)));
  return (
    <div className="py-3">
      <div className="mb-2 flex items-start justify-between gap-4">
        {label}
        <div className="flex shrink-0 items-center gap-1.5">
          <input
            type="number"
            aria-label={`${meta.label} value`}
            min={meta.min}
            max={meta.max}
            step={meta.step}
            value={value}
            onChange={(e) => e.target.value !== "" && onChange(feature, clamp(Number(e.target.value)))}
            className="num w-16 rounded-md border border-line bg-white px-2 py-1 text-right text-sm text-ink focus:border-brand-600 focus:outline-none"
          />
          {meta.unit && <span className="w-14 text-xs text-ink-3">{meta.unit}</span>}
        </div>
      </div>
      <input
        id={id}
        type="range"
        className="range"
        aria-describedby={descId}
        min={meta.min}
        max={meta.max}
        step={meta.step}
        value={value}
        style={{ ["--fill" as string]: `${fill}%` }}
        onChange={(e) => onChange(feature, Number(e.target.value))}
      />
      <div className="num mt-0.5 flex justify-between text-[11px] text-ink-4">
        <span>{meta.min}</span>
        {feature === "BMI" && <span className="text-ink-3">{bmiClass(value)}</span>}
        <span>{meta.max}</span>
      </div>
    </div>
  );
}
