import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { api, isAbort } from "./api";
import Footer from "./components/Footer";
import Header from "./components/Header";
import ModelEvaluation from "./components/ModelEvaluation";
import PatientPanel from "./components/PatientPanel";
import RiskCard from "./components/RiskCard";
import ShapChart from "./components/ShapChart";
import StatusBanner from "./components/StatusBanner";
import ThresholdKpis from "./components/ThresholdKpis";
import { pointAt } from "./lib/threshold";
import type { Health, Metadata, PatientValues, Prediction } from "./types";

const DEFAULT_PRESET = "borderline";
const SLOW_START_MS = 1500;
const DEBOUNCE_MS = 350;

type BootState = { phase: "loading" | "ready" | "error"; slow: boolean; error?: string };

export default function App() {
  const [boot, setBoot] = useState<BootState>({ phase: "loading", slow: false });
  const [bootAttempt, setBootAttempt] = useState(0);
  const [health, setHealth] = useState<Health | null>(null);
  const [meta, setMeta] = useState<Metadata | null>(null);

  const [values, setValues] = useState<PatientValues | null>(null);
  const [activePreset, setActivePreset] = useState<string | null>(null);
  const [prediction, setPrediction] = useState<Prediction | null>(null);
  const [predicting, setPredicting] = useState(false);
  const [predictError, setPredictError] = useState<string | null>(null);
  const [threshold, setThreshold] = useState(0.5);

  const immediateRef = useRef(true);

  // ── Boot: health + metadata, with a discreet banner on cold starts ───────────────────────
  useEffect(() => {
    let cancelled = false;
    setBoot({ phase: "loading", slow: false });
    const slowTimer = window.setTimeout(() => !cancelled && setBoot((b) => ({ ...b, slow: true })), SLOW_START_MS);

    Promise.all([api.health(), api.metadata()])
      .then(([h, m]) => {
        if (cancelled) return;
        setHealth(h);
        setMeta(m);
        setThreshold(m.recommended_threshold.value);
        const preset = m.presets[DEFAULT_PRESET] ?? Object.values(m.presets)[0];
        immediateRef.current = true;
        setValues({ ...preset.values });
        setActivePreset(m.presets[DEFAULT_PRESET] ? DEFAULT_PRESET : Object.keys(m.presets)[0]);
        setBoot({ phase: "ready", slow: false });
      })
      .catch((err: unknown) => {
        if (cancelled) return;
        setBoot({ phase: "error", slow: false, error: err instanceof Error ? err.message : String(err) });
      })
      .finally(() => window.clearTimeout(slowTimer));

    return () => {
      cancelled = true;
      window.clearTimeout(slowTimer);
    };
  }, [bootAttempt]);

  // ── Prediction: debounced on edits, immediate on preset selection; stale requests aborted ─
  useEffect(() => {
    if (!values) return;
    const controller = new AbortController();
    const delay = immediateRef.current ? 0 : DEBOUNCE_MS;

    const timer = window.setTimeout(() => {
      immediateRef.current = false;
      setPredicting(true);
      api
        .predict(values, controller.signal)
        .then((p) => {
          setPrediction(p);
          setPredictError(null);
        })
        .catch((err: unknown) => {
          if (isAbort(err) || controller.signal.aborted) return;
          setPredictError(err instanceof Error ? err.message : String(err));
        })
        .finally(() => {
          if (!controller.signal.aborted) setPredicting(false);
        });
    }, delay);

    return () => {
      window.clearTimeout(timer);
      controller.abort();
    };
  }, [values]);

  const selectPreset = useCallback(
    (key: string) => {
      if (!meta) return;
      immediateRef.current = true;
      setActivePreset(key);
      setValues({ ...meta.presets[key].values });
    },
    [meta],
  );

  const updateValue = useCallback((feature: string, value: number) => {
    setActivePreset(null);
    setValues((v) => (v ? { ...v, [feature]: value } : v));
  }, []);

  const operatingPoint = useMemo(() => (meta ? pointAt(meta.threshold_curve, threshold) : undefined), [meta, threshold]);

  return (
    <div className="min-h-screen">
      <Header health={health} />

      <StatusBanner
        phase={boot.phase}
        slow={boot.slow}
        error={boot.error}
        onRetry={() => setBootAttempt((n) => n + 1)}
      />

      <main className="mx-auto max-w-7xl px-4 pb-10 pt-5 sm:px-6 lg:px-8">
        <div className="grid grid-cols-1 gap-5 lg:grid-cols-[minmax(0,5fr)_minmax(0,7fr)]">
          <PatientPanel
            meta={meta}
            values={values}
            activePreset={activePreset}
            onPreset={selectPreset}
            onChange={updateValue}
            predicting={predicting}
          />

          <section
            aria-label="Risk and explainability"
            className="results-pane flex min-w-0 flex-col gap-5 lg:sticky lg:top-6 lg:self-start"
          >
            <RiskCard
              prediction={prediction}
              threshold={threshold}
              recommended={meta?.recommended_threshold.value ?? null}
              prevalence={meta?.dataset.positive_rate ?? null}
              onThreshold={setThreshold}
              predicting={predicting}
              error={predictError}
            />
            <ThresholdKpis point={operatingPoint} dataset={meta?.dataset ?? null} />
            <ShapChart prediction={prediction} predicting={predicting} />
          </section>
        </div>

        {meta && <ModelEvaluation meta={meta} />}
      </main>

      <Footer />
    </div>
  );
}
