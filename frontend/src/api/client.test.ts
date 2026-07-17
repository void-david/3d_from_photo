import { afterEach, describe, expect, it, vi } from "vitest";
import { ApiError, createHttpClient } from "./client";

const fetchMock = vi.fn();
vi.stubGlobal("fetch", fetchMock);

afterEach(() => fetchMock.mockReset());

function jsonResponse(body: unknown, status = 200) {
  return new Response(JSON.stringify(body), {
    status,
    headers: { "Content-Type": "application/json" },
  });
}

const client = createHttpClient("http://api.test");
const file = new File(["x"], "ring.png", { type: "image/png" });

describe("createHttpClient", () => {
  it("submits images and returns the job id", async () => {
    fetchMock.mockResolvedValue(jsonResponse({ job_id: "fc-1" }));
    const jobId = await client.submit([file], "fast");
    expect(jobId).toBe("fc-1");
    const [url, init] = fetchMock.mock.calls[0];
    expect(url).toBe("http://api.test/generate");
    const form = init.body as FormData;
    expect(form.getAll("images")).toHaveLength(1);
    expect(form.get("quality")).toBe("fast");
    expect(form.getAll("views")).toHaveLength(0);
  });

  it("appends view tags in image order", async () => {
    fetchMock.mockResolvedValue(jsonResponse({ job_id: "fc-2" }));
    await client.submit([file, file], "high", ["front", "back"]);
    const form = fetchMock.mock.calls[0][1].body as FormData;
    expect(form.getAll("views")).toEqual(["front", "back"]);
    expect(form.get("quality")).toBe("high");
  });

  it("throws ApiError with the backend message on 422", async () => {
    fetchMock.mockResolvedValue(
      jsonResponse({ detail: { code: "bad_type", message: "unsupported type" } }, 422)
    );
    await expect(client.submit([file], "fast")).rejects.toThrow("unsupported type");
    await expect(
      client.submit([file], "fast").catch((e) => Promise.reject(e as ApiError))
    ).rejects.toBeInstanceOf(ApiError);
  });

  it("fetches status", async () => {
    fetchMock.mockResolvedValue(
      jsonResponse({ state: "running", stage: "generating shape", detail: null })
    );
    const s = await client.status("fc-1");
    expect(fetchMock.mock.calls[0][0]).toBe("http://api.test/status/fc-1");
    expect(s).toEqual({ state: "running", stage: "generating shape", detail: null });
  });

  it("builds the model url", () => {
    expect(client.modelUrl("fc-1")).toBe("http://api.test/model/fc-1.glb");
  });
});
