import type { Quality, StatusResponse, ViewTag } from "../types";
import { createMockClient } from "./mock";

export interface ApiClient {
  submit(files: File[], quality: Quality, views?: ViewTag[]): Promise<string>;
  status(jobId: string): Promise<StatusResponse>;
  modelUrl(jobId: string): string;
}

export class ApiError extends Error {
  readonly code?: string;
  readonly status?: number;

  constructor(message: string, code?: string, status?: number) {
    super(message);
    this.name = "ApiError";
    this.code = code;
    this.status = status;
  }
}

export function createHttpClient(baseUrl: string): ApiClient {
  return {
    async submit(files, quality, views) {
      const form = new FormData();
      for (const f of files) form.append("images", f);
      form.append("quality", quality);
      for (const v of views ?? []) form.append("views", v);
      const res = await fetch(`${baseUrl}/generate`, { method: "POST", body: form });
      if (!res.ok) {
        const body = await res.json().catch(() => null);
        throw new ApiError(
          body?.detail?.message ?? `Request failed (${res.status})`,
          body?.detail?.code
        );
      }
      const data = await res.json();
      return data.job_id as string;
    },

    async status(jobId) {
      const res = await fetch(`${baseUrl}/status/${jobId}`);
      if (!res.ok) throw new ApiError(`Status check failed (${res.status})`, undefined, res.status);
      return (await res.json()) as StatusResponse;
    },

    modelUrl(jobId) {
      return `${baseUrl}/model/${jobId}.glb`;
    },
  };
}

export function createClient(): ApiClient {
  if (import.meta.env.VITE_MOCK_API === "1") return createMockClient();
  return createHttpClient(import.meta.env.VITE_API_BASE_URL ?? "http://localhost:8000");
}
