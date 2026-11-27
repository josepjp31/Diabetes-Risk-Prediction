import { useMemo, useState } from "react";
import type { Category, Metadata, PatientValues } from "../types";
import FieldControl from "./FieldControl";

const CATEGORIES: Category[] = ["Clinical", "Lifestyle", "Demographics"];
const PRESET_ORDER = ["low_risk", "borderline", "high_risk"];
const PRESET_TAGS: Record<string, string> = { low_risk: "Low", borderline: "Borderline", high_risk: "High" };

interface Props {
  meta: Metadata | null;
  values: PatientValues | null;
  activePreset: string | null;
  onPreset: (key: string) => void;
  onChange: (feature: string, value: number) => void;
  predicting: boolean;
}

export default function PatientPanel({ meta, values, activePreset, onPreset, onChange, predicting }: Props) {
  const [tab, setTab] = useState<Category>("Clinical");

  const byCategory = useMemo(() => {
    const groups: Record<Category, string[]> = { Clinical: [], Lifestyle: [], Demographics: [] };
    meta?.feature_names.forEach((f) => groups[meta.feature_metadata[f].category].push(f));
    return groups;
  }, [meta]);

  const presetKeys = meta ? PRESET_ORDER.filter((k) => k in meta.presets) : [];

  return (
    <section aria-label="Patient input" className="card flex min-w-0 flex-col self-start">
      <div className="flex items-center justify-between border-b border-line px-5 py-3.5">
        <div>
          <p className="eyebrow">Patient input</p>
          <p className="mt-0.5 text-xs text-ink-3">Start from a profile, then adjust any answer.</p>
        </div>
        <span className="flex items-center gap-1.5 text-xs text-ink-3" aria-live="polite">
          {predicting ? (
            <>
              <span className="h-3 w-3 animate-spin rounded-full border-2 border-brand-600 border-t-transparent" aria-hidden="true" />
              Updating
            </>
          ) : values ? (
            <>
              <span className="h-1.5 w-1.5 rounded-full bg-protect" aria-hidden="true" />
              Live
            </>
          ) : null}
        </span>
      </div>

      {/* Presets */}
      <div className="grid grid-cols-1 gap-2 border-b border-line px-5 py-4 sm:grid-cols-3">
        {meta
          ? presetKeys.map((key) => {
              const preset = meta.presets[key];
              const active = key === activePreset;
              return (
                <button
                  key={key}
                  type="button"
                  aria-pressed={active}
                  onClick={() => onPreset(key)}
                  title={preset.summary}
                  className={`rounded-lg border px-3 py-2.5 text-left transition-colors ${
                    active ? "border-brand-600 bg-brand-50" : "border-line bg-white hover:border-ink-4"
                  }`}
                >
                  <span className="eyebrow block !text-[10px]">{PRESET_TAGS[key] ?? key} risk</span>
                  <span className="mt-0.5 block text-[13px] font-medium leading-snug text-ink">{preset.name}</span>
                </button>
              );
            })
          : [0, 1, 2].map((i) => <div key={i} className="h-[58px] animate-pulse rounded-lg bg-slate-100" />)}
      </div>
      {meta && (
        <p className="border-b border-line px-5 py-2.5 text-xs leading-relaxed text-ink-3" aria-live="polite">
          {activePreset ? meta.presets[activePreset].summary : "Custom profile: values edited manually."}
        </p>
      )}

      {/* Tabs */}
      <div role="tablist" aria-label="Feature categories" className="flex gap-0.5 overflow-x-auto border-b border-line px-3 pt-2 sm:gap-1 sm:px-5">
        {CATEGORIES.map((cat) => {
          const selected = tab === cat;
          return (
            <button
              key={cat}
              id={`tab-${cat}`}
              role="tab"
              type="button"
              aria-selected={selected}
              aria-controls={`panel-${cat}`}
              onClick={() => setTab(cat)}
              className={`-mb-px shrink-0 whitespace-nowrap border-b-2 px-2.5 py-2 text-sm font-medium transition-colors sm:px-3 ${
                selected ? "border-brand-600 text-ink" : "border-transparent text-ink-3 hover:text-ink"
              }`}
            >
              {cat}
              <span className="num ml-1.5 text-xs text-ink-4">{byCategory[cat].length || ""}</span>
            </button>
          );
        })}
      </div>

      <div
        id={`panel-${tab}`}
        role="tabpanel"
        aria-labelledby={`tab-${tab}`}
        className="divide-y divide-line px-5 pb-2"
      >
        {meta && values
          ? byCategory[tab].map((f) => (
              <FieldControl key={f} feature={f} meta={meta.feature_metadata[f]} value={values[f]} onChange={onChange} />
            ))
          : Array.from({ length: 6 }, (_, i) => (
              <div key={i} className="py-4">
                <div className="h-3.5 w-1/2 animate-pulse rounded bg-slate-100" />
                <div className="mt-2 h-3 w-3/4 animate-pulse rounded bg-slate-100" />
              </div>
            ))}
      </div>
    </section>
  );
}
