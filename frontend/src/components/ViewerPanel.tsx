import "@google/model-viewer";

interface Props {
  modelUrl: string;
  alt?: string;
}

export function ViewerPanel({ modelUrl, alt = "Generated 3D model" }: Props) {
  return (
    <div className="viewer-panel">
      <model-viewer
        src={modelUrl}
        alt={alt}
        camera-controls
        auto-rotate
        ar
        shadow-intensity="1"
        style={{ width: "100%", height: "420px" }}
      />
      <a className="download" href={modelUrl} download="model.glb">
        Download GLB
      </a>
    </div>
  );
}
