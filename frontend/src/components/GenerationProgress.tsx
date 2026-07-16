import type { GenerationState } from "../hooks/useGeneration";

const STAGE_LABELS: Record<string, string> = {
  queued: "Waiting for a GPU — the first request can take about a minute while one spins up",
  "GPU starting": "GPU starting up…",
  preprocessing: "Preparing your photos",
  "generating shape": "Generating the 3D shape",
  "painting texture": "Painting texture",
  exporting: "Exporting the model",
};

interface Props {
  state: GenerationState;
  onRetry: () => void;
}

export function GenerationProgress({ state, onRetry }: Props) {
  if (state.phase === "idle") return null;

  if (state.phase === "error") {
    return (
      <div className="progress error-box" role="alert">
        <p>{state.message}</p>
        <button onClick={onRetry}>Try again</button>
      </div>
    );
  }

  if (state.phase === "done") {
    return <p className="progress done">Model ready — drag to rotate, scroll to zoom.</p>;
  }

  const label =
    state.phase === "submitting"
      ? "Uploading photos…"
      : STAGE_LABELS[state.stage] ?? state.stage;

  return (
    <div className="progress">
      <span className="spinner" aria-hidden="true" />
      <p>{label}</p>
    </div>
  );
}
