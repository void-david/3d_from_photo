import { act, renderHook } from "@testing-library/react";
import { afterEach, beforeEach, expect, it, vi } from "vitest";
import { ApiError } from "../api/client";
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

it("stops with an error when the job vanishes (404, e.g. server restart)", async () => {
  const client = scriptedClient([{ state: "running", stage: "generating shape" }]);
  (client.status as ReturnType<typeof vi.fn>).mockRejectedValue(
    new ApiError("Status check failed (404)", undefined, 404)
  );
  const { result } = renderHook(() => useGeneration(client, 1000));
  await act(async () => {
    await result.current.start([file], "fast");
  });
  await act(async () => {
    await vi.advanceTimersByTimeAsync(1000);
  });
  expect(result.current.state).toMatchObject({ phase: "error" });
  const calls = (client.status as ReturnType<typeof vi.fn>).mock.calls.length;
  await act(async () => {
    await vi.advanceTimersByTimeAsync(3000);
  });
  expect((client.status as ReturnType<typeof vi.fn>).mock.calls.length).toBe(calls);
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

function deferred<T>() {
  let resolve!: (value: T) => void;
  const promise = new Promise<T>((res) => {
    resolve = res;
  });
  return { promise, resolve };
}

it("reset during in-flight submit stays idle", async () => {
  const submit = deferred<string>();
  const client: ApiClient = {
    submit: vi.fn(() => submit.promise),
    status: vi.fn(async () => ({ state: "running", stage: "running" }) as StatusResponse),
    modelUrl: (id) => `http://api.test/model/${id}.glb`,
  };
  const { result } = renderHook(() => useGeneration(client, 1000));

  act(() => {
    void result.current.start([file], "fast");
  });
  expect(result.current.state).toEqual({ phase: "submitting" });

  act(() => {
    result.current.reset();
  });
  expect(result.current.state).toEqual({ phase: "idle" });

  submit.resolve("fc-1");
  await act(async () => {});
  expect(result.current.state).toEqual({ phase: "idle" });

  await act(async () => {
    await vi.advanceTimersByTimeAsync(1000);
  });
  expect(result.current.state).toEqual({ phase: "idle" });
  expect(client.status).not.toHaveBeenCalled();
});

it("a second start supersedes the first", async () => {
  const submit1 = deferred<string>();
  const submit2 = deferred<string>();
  const submitCalls: number[] = [];
  const client: ApiClient = {
    submit: vi.fn(() => {
      submitCalls.push(submitCalls.length);
      return submitCalls.length === 1 ? submit1.promise : submit2.promise;
    }),
    status: vi.fn(async () => ({ state: "running", stage: "running" }) as StatusResponse),
    modelUrl: (id) => `http://api.test/model/${id}.glb`,
  };
  const { result } = renderHook(() => useGeneration(client, 1000));

  act(() => {
    void result.current.start([file], "fast");
  });
  act(() => {
    void result.current.start([file], "fast");
  });

  submit1.resolve("fc-1");
  await act(async () => {});
  submit2.resolve("fc-2");
  await act(async () => {});

  expect(result.current.state).toMatchObject({ phase: "generating", jobId: "fc-2" });

  await act(async () => {
    await vi.advanceTimersByTimeAsync(1000);
  });

  expect(client.status).toHaveBeenCalledTimes(1);
  expect(client.status).toHaveBeenCalledWith("fc-2");
});
