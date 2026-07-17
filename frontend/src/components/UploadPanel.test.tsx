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

it("keeps valid files when one file in the batch is rejected", async () => {
  const { input } = setup();
  const oversized = pngFile("huge.png");
  Object.defineProperty(oversized, "size", { value: 11 * 1024 * 1024 });
  await upload(input, [pngFile("ok.png"), oversized]);
  expect(screen.getByRole("alert")).toHaveTextContent(/huge\.png/i);
  expect(screen.getByRole("button", { name: /generate/i })).toBeEnabled();
  expect(screen.getAllByRole("listitem")).toHaveLength(1);
});

it("caps a batch at 4 files and reports the overflow", async () => {
  const { input } = setup();
  const files = [
    pngFile("a.png"),
    pngFile("b.png"),
    pngFile("c.png"),
    pngFile("d.png"),
    pngFile("e.png"),
  ];
  await upload(input, files);
  expect(screen.getAllByRole("listitem")).toHaveLength(4);
  expect(screen.getByRole("alert")).toHaveTextContent(/At most 4 photos/i);
});
