import type { Health, Metadata, PatientValues, Prediction } from "./types";

export const API_URL = (import.meta.env.VITE_API_URL || "http://localhost:7860").replace(/\/+$/, "");

export class ApiError extends Error {
  constructor(message: string, readonly status?: number) {
    super(message);
    this.name = "ApiError";
  }
}

async function request<T>(path: string, init: RequestInit = {}, timeoutMs = 90_000): Promise<T> {
  // A free Render instance can take ~30-60 s to wake up from sleep, hence the generous timeout.
  const controller = new AbortController();
  const timer = window.setTimeout(() => controller.abort(new DOMException("Timeout", "TimeoutError")), timeoutMs);
  const onAbort = () => controller.abort(init.signal?.reason);
  init.signal?.addEventListener("abort", onAbort, { once: true });

  try {
    const response = await fetch(`${API_URL}${path}`, {
      ...init,
      signal: controller.signal,
      headers: { "Content-Type": "application/json", ...init.headers },
    });
    if (!response.ok) {
      let detail = response.statusText;
      try {
        const body = await response.json();
        detail = typeof body.detail === "string" ? body.detail : JSON.stringify(body.detail ?? body);
      } catch {
        /* non-JSON error body */
      }
      throw new ApiError(`${response.status} ${detail}`, response.status);
    }
    return (await response.json()) as T;
  } finally {
    window.clearTimeout(timer);
    init.signal?.removeEventListener("abort", onAbort);
  }
}

export const api = {
  health: () => request<Health>("/health"),
  metadata: () => request<Metadata>("/metadata"),
  predict: (values: PatientValues, signal?: AbortSignal) =>
    request<Prediction>("/predict", { method: "POST", body: JSON.stringify(values), signal }),
};

export function isAbort(error: unknown): boolean {
  return error instanceof DOMException && error.name === "AbortError";
}
