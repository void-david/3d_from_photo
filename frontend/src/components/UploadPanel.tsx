import { useState } from "react";
import type { Quality, ViewTag } from "../types";

const VIEW_OPTIONS: ViewTag[] = ["front", "back", "left", "right"];
const ALLOWED_TYPES = ["image/jpeg", "image/png", "image/webp"];
const MAX_BYTES = 10 * 1024 * 1024;
const MAX_FILES = 4;

interface Entry {
  file: File;
  view: ViewTag;
  previewUrl: string;
}

interface Props {
  busy: boolean;
  onGenerate: (files: File[], quality: Quality, views?: ViewTag[]) => void;
}

function nextFreeView(entries: Entry[]): ViewTag {
  const used = new Set(entries.map((e) => e.view));
  return VIEW_OPTIONS.find((v) => !used.has(v)) ?? "front";
}

export function UploadPanel({ busy, onGenerate }: Props) {
  const [entries, setEntries] = useState<Entry[]>([]);
  const [quality, setQuality] = useState<Quality>("fast");
  const [error, setError] = useState<string | null>(null);

  function addFiles(list: FileList | null) {
    if (!list) return;
    const next = [...entries];
    for (const file of Array.from(list)) {
      if (next.length >= MAX_FILES) {
        setError(`At most ${MAX_FILES} photos per generation.`);
        return;
      }
      if (!ALLOWED_TYPES.includes(file.type)) {
        setError(`${file.name}: only JPEG, PNG, or WebP images are supported.`);
        return;
      }
      if (file.size > MAX_BYTES) {
        setError(`${file.name}: larger than the 10MB limit.`);
        return;
      }
      next.push({ file, view: nextFreeView(next), previewUrl: URL.createObjectURL(file) });
    }
    setError(null);
    setEntries(next);
  }

  function setView(index: number, view: ViewTag) {
    setEntries(entries.map((e, i) => (i === index ? { ...e, view } : e)));
  }

  function remove(index: number) {
    URL.revokeObjectURL(entries[index].previewUrl);
    setEntries(entries.filter((_, i) => i !== index));
  }

  const multiview = entries.length > 1;
  const views = entries.map((e) => e.view);
  const viewsValid =
    !multiview || (new Set(views).size === views.length && views.includes("front"));
  const canGenerate = entries.length > 0 && viewsValid && !busy;

  return (
    <section className="upload-panel">
      <label className="file-input">
        Add photos
        <input
          type="file"
          accept="image/jpeg,image/png,image/webp"
          multiple
          hidden
          onChange={(e) => {
            addFiles(e.target.files);
            e.target.value = "";
          }}
        />
      </label>

      <ul className="entries">
        {entries.map((entry, i) => (
          <li key={entry.previewUrl} className="entry">
            <img src={entry.previewUrl} alt={entry.file.name} />
            <span className="filename">{entry.file.name}</span>
            {multiview && (
              <select
                aria-label={`View angle for ${entry.file.name}`}
                value={entry.view}
                onChange={(e) => setView(i, e.target.value as ViewTag)}
              >
                {VIEW_OPTIONS.map((v) => (
                  <option key={v} value={v}>
                    {v}
                  </option>
                ))}
              </select>
            )}
            <button type="button" aria-label={`Remove ${entry.file.name}`} onClick={() => remove(i)}>
              ×
            </button>
          </li>
        ))}
      </ul>

      {multiview && !viewsValid && (
        <p className="hint">Give each photo a unique angle, and include a front view.</p>
      )}

      <fieldset className="quality-toggle">
        <legend>Quality</legend>
        <label>
          <input
            type="radio"
            name="quality"
            checked={quality === "fast"}
            onChange={() => setQuality("fast")}
          />
          Fast preview (~30–60s)
        </label>
        <label>
          <input
            type="radio"
            name="quality"
            checked={quality === "high"}
            onChange={() => setQuality("high")}
          />
          High quality (~2–3 min)
        </label>
      </fieldset>
      {multiview && quality === "fast" && (
        <p className="hint">
          Multi-view fast mode runs the larger multi-view model with fewer steps — a bit slower
          than single-photo fast.
        </p>
      )}

      {error && (
        <p className="error" role="alert">
          {error}
        </p>
      )}

      <button
        className="generate"
        disabled={!canGenerate}
        onClick={() =>
          onGenerate(
            entries.map((e) => e.file),
            quality,
            multiview ? views : undefined
          )
        }
      >
        Generate 3D model
      </button>
    </section>
  );
}
