import type { GenerationState } from "../hooks/useGeneration";

const STAGE_LABELS: Record<string, string> = {
  queued: "Queued — the first run downloads the model (~1.6GB); later runs start in seconds",
  preprocessing: "Preparing your photos",
  "generating shape": "Generating the 3D shape",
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
