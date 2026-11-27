const intFormat = new Intl.NumberFormat("en-US");

export const pct = (value: number, digits = 1) => `${(value * 100).toFixed(digits)}%`;

export const int = (value: number) => intFormat.format(value);

export const fixed = (value: number | null | undefined, digits = 3) =>
  value === null || value === undefined ? "—" : value.toFixed(digits);

export const signed = (value: number, digits = 2) => `${value >= 0 ? "+" : "−"}${Math.abs(value).toFixed(digits)}`;

/** Probability with sensible precision at the extremes (e.g. "<0.1%"). */
export function probability(value: number): string {
  if (value < 0.001) return "<0.1%";
  if (value > 0.999) return ">99.9%";
  return pct(value, 1);
}
