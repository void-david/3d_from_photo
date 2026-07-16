import type { ApiClient } from "./client";

const STAGES = ["queued", "GPU starting", "generating shape", "painting texture", "exporting"];

export function createMockClient(opts: { msPerStage?: number } = {}): ApiClient {
  const msPerStage = opts.msPerStage ?? 1500;
  const jobs = new Map<string, number>();
  let counter = 0;

  return {
    async submit() {
      const id = `mock-${++counter}`;
      jobs.set(id, Date.now());
      return id;
    },

    async status(jobId) {
      const start = jobs.get(jobId);
      if (start === undefined) return { state: "error", detail: "unknown job" };
      const idx = Math.floor((Date.now() - start) / msPerStage);
      if (idx >= STAGES.length) return { state: "done", stage: "done" };
      return { state: "running", stage: STAGES[idx] };
    },

    modelUrl() {
      return "/mock/sample.glb";
    },
  };
}
