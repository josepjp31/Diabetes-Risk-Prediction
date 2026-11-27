import type { Health } from "../types";

export default function Header({ health }: { health: Health | null }) {
  const online = health?.model_loaded;
  return (
    <header className="border-b border-line bg-white">
      <div className="mx-auto flex max-w-7xl flex-wrap items-center justify-between gap-3 px-4 py-4 sm:px-6 lg:px-8">
        <div className="flex items-center gap-3">
          <svg viewBox="0 0 32 32" className="h-8 w-8 shrink-0" aria-hidden="true">
            <rect width="32" height="32" rx="7" fill="var(--color-brand)" />
            <path d="M6 17h5l2.5-6 4 11 2.5-5H26" fill="none" stroke="#fff" strokeWidth="2.4"
              strokeLinecap="round" strokeLinejoin="round" />
          </svg>
          <div>
            <h1 className="text-[15px] font-semibold leading-tight text-ink">Diabetes Risk Explorer</h1>
            <p className="text-xs text-ink-3">LightGBM classifier with per-patient SHAP explanations · CDC BRFSS survey data</p>
          </div>
        </div>

        <div className="flex items-center gap-2 rounded-full border border-line px-3 py-1 text-xs text-ink-2" role="status">
          <span
            className={`h-2 w-2 rounded-full ${online ? "bg-protect" : "animate-pulse bg-ink-4"}`}
            aria-hidden="true"
          />
          {online ? (
            <span className="num">
              Model online · {health?.model_type} · loaded in {Math.round(health?.startup_ms ?? 0)} ms
            </span>
          ) : (
            <span>Connecting to inference engine</span>
          )}
        </div>
      </div>
    </header>
  );
}
