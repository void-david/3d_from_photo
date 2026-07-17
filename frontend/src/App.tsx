import { useMemo, useState } from "react";
import { createClient } from "./api/client";
import { useGeneration } from "./hooks/useGeneration";
import { PhotoTips } from "./components/PhotoTips";
import { UploadPanel } from "./components/UploadPanel";
import { GenerationProgress } from "./components/GenerationProgress";
import { ViewerPanel } from "./components/ViewerPanel";
import { ProductPageMock } from "./components/ProductPageMock";
import "./App.css";

const SAMPLE_MODEL = "/mock/sample.glb";

export default function App() {
  const client = useMemo(createClient, []);
  const { state, start, reset } = useGeneration(client);
  const [tab, setTab] = useState<"generate" | "storefront">("generate");
  const modelUrl = state.phase === "done" ? state.modelUrl : null;

  return (
    <div className="app">
      <header className="app-header">
        <h1>Photo → 3D</h1>
        <nav>
          <button className={tab === "generate" ? "active" : ""} onClick={() => setTab("generate")}>
            Generator
          </button>
          <button
            className={tab === "storefront" ? "active" : ""}
            onClick={() => setTab("storefront")}
          >
            Store preview
          </button>
        </nav>
      </header>
      {tab === "generate" ? (
        <main className="generate-tab">
          <PhotoTips />
          <UploadPanel
            busy={state.phase === "submitting" || state.phase === "generating"}
            onGenerate={start}
          />
          <GenerationProgress state={state} onRetry={reset} />
          {modelUrl && <ViewerPanel modelUrl={modelUrl} />}
        </main>
      ) : (
        <ProductPageMock modelUrl={modelUrl ?? SAMPLE_MODEL} />
      )}
    </div>
  );
}
