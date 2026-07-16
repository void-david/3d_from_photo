import { render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { expect, it, vi } from "vitest";
import { UploadPanel } from "./UploadPanel";

function pngFile(name = "ring.png") {
  return new File(["fake"], name, { type: "image/png" });
}

function setup(busy = false) {
  const onGenerate = vi.fn();
  render(<UploadPanel busy={busy} onGenerate={onGenerate} />);
  const input = screen.getByLabelText(/add photos/i);
  return { onGenerate, input };
}

async function upload(input: HTMLElement, files: File[]) {
  await userEvent.upload(input, files, { applyAccept: false });
}

it("enables generate after one valid image", async () => {
  const { input } = setup();
  expect(screen.getByRole("button", { name: /generate/i })).toBeDisabled();
  await upload(input, [pngFile()]);
  expect(screen.getByRole("button", { name: /generate/i })).toBeEnabled();
});

it("rejects unsupported file types", async () => {
  const { input } = setup();
  await upload(input, [new File(["x"], "doc.pdf", { type: "application/pdf" })]);
  expect(screen.getByRole("alert")).toHaveTextContent(/only JPEG, PNG, or WebP/i);
});

it("calls onGenerate without views for a single image", async () => {
  const { input, onGenerate } = setup();
  await upload(input, [pngFile()]);
  await userEvent.click(screen.getByLabelText(/high quality/i));
  await userEvent.click(screen.getByRole("button", { name: /generate/i }));
  expect(onGenerate).toHaveBeenCalledWith([expect.any(File)], "high", undefined);
});

it("assigns unique default views and passes them for multi-view", async () => {
  const { input, onGenerate } = setup();
  await upload(input, [pngFile("a.png"), pngFile("b.png")]);
  await userEvent.click(screen.getByRole("button", { name: /generate/i }));
  expect(onGenerate).toHaveBeenCalledWith(
    [expect.any(File), expect.any(File)],
    "fast",
    ["front", "back"]
  );
});

it("blocks generate when views are duplicated", async () => {
  const { input } = setup();
  await upload(input, [pngFile("a.png"), pngFile("b.png")]);
  await userEvent.selectOptions(screen.getByLabelText(/view angle for b.png/i), "front");
  expect(screen.getByRole("button", { name: /generate/i })).toBeDisabled();
  expect(screen.getByText(/unique angle/i)).toBeInTheDocument();
});

it("disables generate while busy", async () => {
  const { input } = setup(true);
  await upload(input, [pngFile()]);
  expect(screen.getByRole("button", { name: /generate/i })).toBeDisabled();
});
