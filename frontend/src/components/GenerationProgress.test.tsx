import { render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { expect, it, vi } from "vitest";
import { GenerationProgress } from "./GenerationProgress";

it("renders nothing when idle", () => {
  const { container } = render(<GenerationProgress state={{ phase: "idle" }} onRetry={() => {}} />);
  expect(container).toBeEmptyDOMElement();
});

it("explains the first-run download while queued", () => {
  render(
    <GenerationProgress
      state={{ phase: "generating", stage: "queued", jobId: "fc-1" }}
      onRetry={() => {}}
    />
  );
  expect(screen.getByText(/download/i)).toBeInTheDocument();
});

it("shows a friendly label for known stages", () => {
  render(
    <GenerationProgress
      state={{ phase: "generating", stage: "preprocessing", jobId: "fc-1" }}
      onRetry={() => {}}
    />
  );
  expect(screen.getByText(/preparing your photos/i)).toBeInTheDocument();
});

it("shows errors with a retry button", async () => {
  const onRetry = vi.fn();
  render(
    <GenerationProgress state={{ phase: "error", message: "CUDA out of memory" }} onRetry={onRetry} />
  );
  expect(screen.getByRole("alert")).toHaveTextContent("CUDA out of memory");
  await userEvent.click(screen.getByRole("button", { name: /try again/i }));
  expect(onRetry).toHaveBeenCalled();
});
