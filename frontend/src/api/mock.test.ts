import { afterEach, beforeEach, expect, it, vi } from "vitest";
import { createMockClient } from "./mock";

beforeEach(() => vi.useFakeTimers());
afterEach(() => vi.useRealTimers());

it("progresses through stages to done", async () => {
  const client = createMockClient({ msPerStage: 1000 });
  const id = await client.submit([], "fast");
  expect((await client.status(id)).stage).toBe("queued");
  vi.advanceTimersByTime(2500);
  expect((await client.status(id)).stage).toBe("generating shape");
  vi.advanceTimersByTime(3000);
  expect((await client.status(id)).state).toBe("done");
});

it("errors on unknown job ids", async () => {
  const client = createMockClient();
  expect((await client.status("nope")).state).toBe("error");
});

it("serves the bundled sample model", () => {
  expect(createMockClient().modelUrl("anything")).toBe("/mock/sample.glb");
});
