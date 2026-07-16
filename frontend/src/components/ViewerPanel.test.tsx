import { render, screen } from "@testing-library/react";
import { expect, it, vi } from "vitest";

vi.mock("@google/model-viewer", () => ({})); // needs WebGL; not loadable in jsdom

import { ViewerPanel } from "./ViewerPanel";

it("renders the model and a download link", () => {
  const { container } = render(<ViewerPanel modelUrl="http://api.test/model/fc-1.glb" />);
  const viewer = container.querySelector("model-viewer");
  expect(viewer).not.toBeNull();
  expect(viewer!.getAttribute("src")).toBe("http://api.test/model/fc-1.glb");
  const link = screen.getByRole("link", { name: /download/i });
  expect(link).toHaveAttribute("href", "http://api.test/model/fc-1.glb");
  expect(link).toHaveAttribute("download");
});
