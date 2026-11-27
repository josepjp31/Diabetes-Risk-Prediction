import type { ThresholdPoint } from "../types";

export const THRESHOLD_MIN = 0.05;
export const THRESHOLD_MAX = 0.95;
export const THRESHOLD_STEP = 0.01;

export const snapThreshold = (t: number) =>
  Math.min(THRESHOLD_MAX, Math.max(THRESHOLD_MIN, Math.round(t / THRESHOLD_STEP) * THRESHOLD_STEP));

/** The precomputed test-set operating point closest to a threshold. */
export function pointAt(curve: ThresholdPoint[], threshold: number): ThresholdPoint | undefined {
  let best: ThresholdPoint | undefined;
  for (const p of curve) {
    if (!best || Math.abs(p.threshold - threshold) < Math.abs(best.threshold - threshold)) best = p;
  }
  return best;
}

export const isHighRisk = (probability: number, threshold: number) => probability >= threshold;
