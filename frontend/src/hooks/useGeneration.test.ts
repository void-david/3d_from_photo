import { act, renderHook } from "@testing-library/react";
import { afterEach, beforeEach, expect, it, vi } from "vitest";
import type { ApiClient } from "../api/client";
import type { StatusResponse } from "../types";
import { useGeneration } from "./useGeneration";

beforeEach(() => vi.useFakeTimers());
afterEach(() => vi.useRealTimers());

const file = new File(["x"], "ring.png", { type: "image/png" });

function scriptedClient(statuses: StatusResponse[]): ApiClient {
  let i = 0;
  return {
    submit: vi.fn(async () => "fc-1"),
    status: vi.fn(async () => statuses[Math.min(i++, statuses.length - 1)]),
    modelUrl: (id) => `http://api.test/model/${id}.glb`,
  };
}

it("polls status until done and exposes the model url", async () => {
  const client = scriptedClient([
    { state: "running", stage: "generating shape" },
    { state: "done", stage: "done" },
  ]);
  const { result } = renderHook(() => useGeneration(client, 1000));
  await act(async () => {
    await result.current.start([file], "fast");
  });
  expect(result.current.state).toMatchObject({ phase: "generating", stage: "queued" });
  await act(async () => {
    await vi.advanceTimersByTimeAsync(1000);
  });
  expect(result.current.state).toMatchObject({ phase: "generating", stage: "generating shape" });
  await act(async () => {
    await vi.advanceTimersByTimeAsync(1000);
  });
  expect(result.current.state).toMatchObject({
    phase: "done",
    modelUrl: "http://api.test/model/fc-1.glb",
  });
});

it("reports submit failures", async () => {
  const client = scriptedClient([]);
  (client.submit as ReturnType<typeof vi.fn>).mockRejectedValue(new Error("bad image"));
  const { result } = renderHook(() => useGeneration(client, 1000));
  await act(async () => {
    await result.current.start([file], "fast");
  });
  expect(result.current.state).toEqual({ phase: "error", message: "bad image" });
});

it("reports backend generation errors and reset returns to idle", async () => {
  const client = scriptedClient([{ state: "error", detail: "CUDA out of memory" }]);
  const { result } = renderHook(() => useGeneration(client, 1000));
  await act(async () => {
    await result.current.start([file], "high");
  });
  await act(async () => {
    await vi.advanceTimersByTimeAsync(1000);
  });
  expect(result.current.state).toEqual({ phase: "error", message: "CUDA out of memory" });
  act(() => result.current.reset());
  expect(result.current.state).toEqual({ phase: "idle" });
});

it("keeps polling through transient status failures", async () => {
  const client = scriptedClient([{ state: "done", stage: "done" }]);
  (client.status as ReturnType<typeof vi.fn>)
    .mockRejectedValueOnce(new Error("network blip"))
    .mockResolvedValueOnce({ state: "done", stage: "done" });
  const { result } = renderHook(() => useGeneration(client, 1000));
  await act(async () => {
    await result.current.start([file], "fast");
  });
  await act(async () => {
    await vi.advanceTimersByTimeAsync(1000);
  });
  expect(result.current.state.phase).toBe("generating");
  await act(async () => {
    await vi.advanceTimersByTimeAsync(1000);
  });
  expect(result.current.state.phase).toBe("done");
});
