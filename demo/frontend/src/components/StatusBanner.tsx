import { API_URL } from "../api";

interface Props {
  phase: "loading" | "ready" | "error";
  slow: boolean;
  error?: string;
  onRetry: () => void;
}

export default function StatusBanner({ phase, slow, error, onRetry }: Props) {
  if (phase === "loading" && slow) {
    return (
      <div className="mx-auto max-w-7xl px-4 pt-4 sm:px-6 lg:px-8" role="status" aria-live="polite">
        <div className="flex items-center gap-3 rounded-lg border border-line bg-brand-50 px-4 py-2.5 text-sm text-ink-2">
          <span className="h-3.5 w-3.5 shrink-0 animate-spin rounded-full border-2 border-brand-600 border-t-transparent" aria-hidden="true" />
          <span>
            <span className="font-medium text-ink">Waking up inference engine…</span>{" "}
            The free-tier server sleeps when idle; the first request can take up to a minute.
          </span>
        </div>
      </div>
    );
  }

  if (phase === "error") {
    return (
      <div className="mx-auto max-w-7xl px-4 pt-4 sm:px-6 lg:px-8" role="alert">
        <div className="flex flex-wrap items-center justify-between gap-3 rounded-lg border border-risk/40 bg-risk-50 px-4 py-2.5 text-sm text-ink-2">
          <span>
            <span className="font-medium text-risk-700">Could not reach the inference API</span>{" "}
            <span className="text-ink-3">({API_URL})</span>
            {error && <span className="block text-xs text-ink-3">{error}</span>}
          </span>
          <button
            type="button"
            onClick={onRetry}
            className="rounded-md border border-line bg-white px-3 py-1.5 text-xs font-medium text-ink hover:bg-canvas"
          >
            Retry
          </button>
        </div>
      </div>
    );
  }

  return null;
}
