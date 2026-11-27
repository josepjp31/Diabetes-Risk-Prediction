import { useEffect, useMemo, useState } from "react";
import { Bar, BarChart, CartesianGrid, Cell, ReferenceLine, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { probability as fmtProb, signed } from "../lib/format";
import type { Prediction } from "../types";

const TOP_N = 9;
const RISK = "#d9614c";
const PROTECT = "#0a9396";
const OTHER = "#cbd5e1";

interface Row {
  key: string;
  name: string;
  detail: string;
  shap: number;
  other?: boolean;
  description: string;
}

/** Symmetric axis around zero with "nice" tick steps (avoids duplicated rounded labels). */
function symmetricTicks(extent: number): { ticks: number[]; max: number } {
  const raw = extent / 2;
  const mag = 10 ** Math.floor(Math.log10(raw));
  const step = [1, 2, 2.5, 5, 10].map((m) => m * mag).find((s) => s >= raw) ?? 10 * mag;
  const n = Math.ceil(extent / step);
  const ticks = Array.from({ length: 2 * n + 1 }, (_, i) => Number(((i - n) * step).toFixed(6)));
  return { ticks, max: n * step };
}

function useNarrow(query = "(max-width: 640px)"): boolean {
  const [narrow, setNarrow] = useState(() => window.matchMedia(query).matches);
  useEffect(() => {
    const mq = window.matchMedia(query);
    const onChange = () => setNarrow(mq.matches);
    mq.addEventListener("change", onChange);
    return () => mq.removeEventListener("change", onChange);
  }, [query]);
  return narrow;
}

/** Renders the API summary with the factors it mentions in bold. */
function SummaryText({ prediction }: { prediction: Prediction }) {
  const { text, risk_factors, protective_factors } = prediction.top_summary;
  const byFeature = new Map(prediction.shap_contributions.map((c) => [c.feature, c]));
  const phrases = [...risk_factors, ...protective_factors]
    .map((f) => byFeature.get(f.feature))
    .filter((c): c is NonNullable<typeof c> => Boolean(c))
    .map((c) => `${c.label.toLowerCase()} (${c.display_value})`)
    .filter((p) => text.includes(p));
  if (!phrases.length) return <>{text}</>;

  const escaped = phrases.map((p) => p.replace(/[.*+?^${}()|[\]\\]/g, "\\$&"));
  const parts = text.split(new RegExp(`(${escaped.join("|")})`));
  return (
    <>
      {parts.map((part, i) =>
        phrases.includes(part) ? (
          <strong key={i} className="font-semibold">
            {part}
          </strong>
        ) : (
          <span key={i}>{part}</span>
        ),
      )}
    </>
  );
}

interface Props {
  prediction: Prediction | null;
  predicting: boolean;
}

function YTick({ x, y, payload, rows, maxChars }: { x?: number | string; y?: number | string; payload?: { value: string }; rows: Row[]; maxChars: number }) {
  const row = rows.find((r) => r.key === payload?.value);
  if (!row || x === undefined || y === undefined) return null;
  const name = row.name.length > maxChars ? `${row.name.slice(0, maxChars - 1)}…` : row.name;
  return (
    <g transform={`translate(${x},${y})`}>
      <text x={-8} y={-3} textAnchor="end" fill="#334155" fontSize={12}>
        {name}
      </text>
      <text x={-8} y={11} textAnchor="end" fill="#94a3b8" fontSize={11}>
        {row.detail}
      </text>
    </g>
  );
}

function ShapTooltip({ active, payload }: { active?: boolean; payload?: { payload: Row }[] }) {
  if (!active || !payload?.length) return null;
  const row = payload[0].payload;
  const up = row.shap >= 0;
  return (
    <div className="max-w-64 rounded-lg border border-line bg-white px-3 py-2 text-xs shadow-md">
      <p className="font-semibold text-ink">{row.name}</p>
      <p className="text-ink-3">{row.detail}</p>
      <p className="num mt-1.5 flex items-center gap-1.5 text-ink-2">
        <span className="h-2 w-2 rounded-sm" style={{ background: row.other ? OTHER : up ? RISK : PROTECT }} />
        {signed(row.shap, 3)} log-odds · {up ? "increases" : "decreases"} risk
      </p>
      {row.description && <p className="mt-1 leading-snug text-ink-3">{row.description}</p>}
    </div>
  );
}

export default function ShapChart({ prediction, predicting }: Props) {
  const [showTable, setShowTable] = useState(false);
  const narrow = useNarrow();

  const rows = useMemo<Row[]>(() => {
    if (!prediction) return [];
    const contribs = prediction.shap_contributions;
    const top: Row[] = contribs.slice(0, TOP_N).map((c) => ({
      key: c.feature,
      name: c.label,
      detail: c.display_value,
      shap: c.shap_value,
      description: "",
    }));
    const rest = contribs.slice(TOP_N);
    if (rest.length) {
      top.push({
        key: "__other__",
        name: `${rest.length} other features`,
        detail: "combined",
        shap: rest.reduce((s, c) => s + c.shap_value, 0),
        other: true,
        description: "Sum of the remaining, smaller contributions.",
      });
    }
    return top;
  }, [prediction]);

  const extent = Math.max(0.1, ...rows.map((r) => Math.abs(r.shap)));
  const axis = symmetricTicks(extent);
  const domain: [number, number] = [-axis.max, axis.max];
  const tickDigits = axis.ticks.some((t) => Math.abs(t * 10 - Math.round(t * 10)) > 1e-6) ? 2 : 1;

  return (
    <div className="card">
      <div className="flex flex-wrap items-start justify-between gap-3 border-b border-line px-5 py-3.5">
        <div className="min-w-0">
          <p className="eyebrow">Why this prediction? · SHAP contributions</p>
          <p className="mt-1 text-sm leading-relaxed text-ink" aria-live="polite">
            {prediction ? <SummaryText prediction={prediction} /> : "Computing explanation…"}
          </p>
        </div>
        <div className="flex shrink-0 items-center gap-4 text-xs text-ink-2">
          <span className="flex items-center gap-1.5">
            <span className="h-2.5 w-2.5 rounded-sm" style={{ background: PROTECT }} aria-hidden="true" />
            Lowers risk
          </span>
          <span className="flex items-center gap-1.5">
            <span className="h-2.5 w-2.5 rounded-sm" style={{ background: RISK }} aria-hidden="true" />
            Raises risk
          </span>
        </div>
      </div>

      <div className={`px-2 pb-2 pt-3 transition-opacity sm:px-4 ${predicting ? "opacity-60" : ""}`}>
        {prediction ? (
          showTable ? (
            <table className="num mx-3 my-2 w-[calc(100%-1.5rem)] text-left text-sm">
              <thead className="text-xs text-ink-3">
                <tr className="border-b border-line">
                  <th className="py-2 font-medium">Feature</th>
                  <th className="py-2 font-medium">Value</th>
                  <th className="py-2 text-right font-medium">SHAP (log-odds)</th>
                </tr>
              </thead>
              <tbody>
                {prediction.shap_contributions.map((c) => (
                  <tr key={c.feature} className="border-b border-line/60">
                    <td className="py-1.5 text-ink-2">{c.label}</td>
                    <td className="py-1.5 text-ink-3">{c.display_value}</td>
                    <td className={`py-1.5 text-right font-medium ${c.shap_value >= 0 ? "text-risk-700" : "text-protect-700"}`}>
                      {signed(c.shap_value, 3)}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          ) : (
            <div style={{ height: rows.length * 40 + 36 }} role="img" aria-label={`SHAP contributions: ${prediction.top_summary.text}`}>
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={rows} layout="vertical" margin={{ top: 4, right: 16, bottom: 4, left: 8 }} barCategoryGap={8}>
                  <CartesianGrid horizontal={false} stroke="#eef2f6" />
                  <XAxis
                    type="number"
                    domain={domain}
                    ticks={axis.ticks}
                    tickFormatter={(v: number) => (v === 0 ? "0" : signed(v, tickDigits))}
                    tick={{ fontSize: 11, fill: "#94a3b8" }}
                    axisLine={false}
                    tickLine={false}
                  />
                  <YAxis
                    type="category"
                    dataKey="key"
                    width={narrow ? 132 : 210}
                    axisLine={false}
                    tickLine={false}
                    interval={0}
                    tick={(props) => <YTick {...props} rows={rows} maxChars={narrow ? 18 : 32} />}
                  />
                  <ReferenceLine x={0} stroke="#94a3b8" />
                  <Tooltip content={<ShapTooltip />} cursor={{ fill: "#f1f5f9" }} isAnimationActive={false} />
                  <Bar dataKey="shap" radius={[0, 4, 4, 0]} maxBarSize={18} isAnimationActive={false}>
                    {rows.map((r) => (
                      <Cell key={r.key} fill={r.other ? OTHER : r.shap >= 0 ? RISK : PROTECT} />
                    ))}
                  </Bar>
                </BarChart>
              </ResponsiveContainer>
            </div>
          )
        ) : (
          <div className="space-y-3 px-3 py-2">
            {Array.from({ length: 8 }, (_, i) => (
              <div key={i} className="h-5 animate-pulse rounded bg-slate-100" style={{ width: `${90 - i * 8}%` }} />
            ))}
          </div>
        )}
      </div>

      <div className="flex flex-wrap items-center justify-between gap-2 border-t border-line px-5 py-2.5 text-xs text-ink-3">
        <span className="num">
          {prediction
            ? `Bars move the prediction from the model's log-odds baseline (${fmtProb(prediction.base_probability)}) to ${fmtProb(prediction.probability)} on the log-odds scale. Computed with TreeSHAP in ${prediction.latency_ms.toFixed(0)} ms.`
            : "TreeSHAP contributions on the log-odds scale."}
        </span>
        <button type="button" onClick={() => setShowTable((s) => !s)} className="font-medium text-ink-2 hover:text-ink" disabled={!prediction}>
          {showTable ? "Show chart" : "View all as table"}
        </button>
      </div>
    </div>
  );
}
