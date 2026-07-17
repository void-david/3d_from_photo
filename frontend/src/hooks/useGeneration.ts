import { useCallback, useEffect, useRef, useState } from "react";
import { ApiError } from "../api/client";
import type { ApiClient } from "../api/client";
import type { Quality, StatusResponse, ViewTag } from "../types";

export type GenerationState =
  | { phase: "idle" }
  | { phase: "submitting" }
  | { phase: "generating"; stage: string; jobId: string }
  | { phase: "done"; modelUrl: string; jobId: string }
  | { phase: "error"; message: string };

export function useGeneration(client: ApiClient, pollMs = 2000) {
  const [state, setState] = useState<GenerationState>({ phase: "idle" });
  const timer = useRef<number | undefined>(undefined);
  const run = useRef(0);

  const stopPolling = () => {
    if (timer.current !== undefined) window.clearInterval(timer.current);
    timer.current = undefined;
  };

  const reset = useCallback(() => {
    run.current++;
    stopPolling();
    setState({ phase: "idle" });
  }, []);

  const start = useCallback(
    async (files: File[], quality: Quality, views?: ViewTag[]) => {
      const myRun = ++run.current;
      stopPolling();
      setState({ phase: "submitting" });
      let jobId: string;
      try {
        jobId = await client.submit(files, quality, views);
      } catch (e) {
        if (run.current !== myRun) return;
        setState({ phase: "error", message: e instanceof Error ? e.message : "Submission failed" });
        return;
      }
      if (run.current !== myRun) return;
      setState({ phase: "generating", stage: "queued", jobId });
      timer.current = window.setInterval(async () => {
        let s: StatusResponse;
        try {
          s = await client.status(jobId);
        } catch (e) {
          if (e instanceof ApiError && e.status === 404) {
            // the job no longer exists (e.g. the server restarted mid-run)
            if (run.current !== myRun) return;
            stopPolling();
            setState({
              phase: "error",
              message: "The server no longer knows this generation (it may have restarted). Please try again.",
            });
          }
          return; // otherwise: transient network error — keep polling
        }
        if (run.current !== myRun) return;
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
