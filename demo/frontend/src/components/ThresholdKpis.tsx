import { int, pct } from "../lib/format";
import type { Metadata, ThresholdPoint } from "../types";

interface Props {
  point: ThresholdPoint | undefined;
  dataset: Metadata["dataset"] | null;
}

function Tile({ label, value, detail }: { label: string; value: string; detail: string }) {
  return (
    <div className="card px-4 py-3.5">
      <p className="eyebrow">{label}</p>
      <p className="num mt-1 text-2xl font-semibold tracking-tight text-ink">{value}</p>
      <p className="num mt-0.5 text-xs leading-snug text-ink-3">{detail}</p>
    </div>
  );
}

export default function ThresholdKpis({ point, dataset }: Props) {
  if (!point || !dataset) {
    return (
      <div className="grid grid-cols-2 gap-3 md:grid-cols-4">
        {[0, 1, 2, 3].map((i) => (
          <div key={i} className="card h-[96px] animate-pulse bg-white" />
        ))}
      </div>
    );
  }

  const positives = point.tp + point.fn;
  const flagged = point.tp + point.fp;

  return (
    <div>
      <div className="mb-2 flex flex-wrap items-baseline justify-between gap-2 px-0.5">
        <p className="eyebrow">Test-set performance at this threshold</p>
        <p className="num text-xs text-ink-3">
          Held-out set · {int(dataset.n_test)} respondents · threshold {point.threshold.toFixed(2)}
        </p>
      </div>
      <div className="grid grid-cols-2 gap-3 md:grid-cols-4">
        <Tile label="Recall" value={pct(point.recall)} detail={`${int(point.tp)} of ${int(positives)} diabetic cases detected`} />
        <Tile label="Precision" value={pct(point.precision)} detail={`${int(point.tp)} of ${int(flagged)} flagged are diabetic`} />
        <Tile label="False neg. rate" value={pct(point.false_negative_rate)} detail={`${int(point.fn)} diabetic cases missed`} />

        <div className="card px-4 py-3">
          <p className="eyebrow">Confusion matrix</p>
          <table className="num mt-1.5 w-full border-separate border-spacing-0.5 text-center text-[11px]">
            <caption className="sr-only">Confusion matrix on the test set at the current threshold</caption>
            <thead>
              <tr className="text-ink-4">
                <th scope="col" className="w-7 font-normal"><span className="sr-only">Actual</span></th>
                <th scope="col" className="whitespace-nowrap font-normal">Pred +</th>
                <th scope="col" className="whitespace-nowrap font-normal">Pred −</th>
              </tr>
            </thead>
            <tbody>
              <tr>
                <th scope="row" className="whitespace-nowrap text-left font-normal text-ink-4" title="Actual diabetic">Act +</th>
                <td className="rounded bg-slate-100 py-1 font-medium text-ink" title="True positives">{int(point.tp)}</td>
                <td className="rounded bg-risk-50 py-1 font-semibold text-risk-700" title="False negatives (missed cases)">{int(point.fn)}</td>
              </tr>
              <tr>
                <th scope="row" className="whitespace-nowrap text-left font-normal text-ink-4" title="Actual non-diabetic">Act −</th>
                <td className="rounded bg-slate-50 py-1 text-ink-2" title="False positives (false alarms)">{int(point.fp)}</td>
                <td className="rounded bg-slate-100 py-1 font-medium text-ink" title="True negatives">{int(point.tn)}</td>
              </tr>
            </tbody>
          </table>
        </div>
      </div>
    </div>
  );
}
