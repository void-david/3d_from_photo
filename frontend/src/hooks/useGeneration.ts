import { useCallback, useEffect, useRef, useState } from "react";
import type { ApiClient } from "../api/client";
import type { Quality, ViewTag } from "../types";

export type GenerationState =
  | { phase: "idle" }
  | { phase: "submitting" }
  | { phase: "generating"; stage: string; jobId: string }
  | { phase: "done"; modelUrl: string; jobId: string }
  | { phase: "error"; message: string };

export function useGeneration(client: ApiClient, pollMs = 2000) {
  const [state, setState] = useState<GenerationState>({ phase: "idle" });
  const timer = useRef<number | undefined>(undefined);

  const stopPolling = () => {
    if (timer.current !== undefined) window.clearInterval(timer.current);
    timer.current = undefined;
  };

  const reset = useCallback(() => {
    stopPolling();
    setState({ phase: "idle" });
  }, []);

  const start = useCallback(
    async (files: File[], quality: Quality, views?: ViewTag[]) => {
      stopPolling();
      setState({ phase: "submitting" });
      let jobId: string;
      try {
        jobId = await client.submit(files, quality, views);
      } catch (e) {
        setState({ phase: "error", message: e instanceof Error ? e.message : "Submission failed" });
        return;
      }
      setState({ phase: "generating", stage: "queued", jobId });
      timer.current = window.setInterval(async () => {
        let s;
        try {
          s = await client.status(jobId);
        } catch {
          return; // transient network error — keep polling
        }
        if (s.state === "done") {
          stopPolling();
          setState({ phase: "done", jobId, modelUrl: client.modelUrl(jobId) });
        } else if (s.state === "error") {
          stopPolling();
          setState({ phase: "error", message: s.detail ?? "Generation failed" });
        } else {
          setState({ phase: "generating", stage: s.stage ?? "running", jobId });
        }
      }, pollMs);
    },
    [client, pollMs]
  );

  useEffect(() => stopPolling, []);

  return { state, start, reset };
}
