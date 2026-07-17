export type Quality = "fast" | "high";
export type ViewTag = "front" | "back" | "left" | "right";
export type JobState = "running" | "done" | "error";

export interface StatusResponse {
  state: JobState;
  stage?: string | null;
  detail?: string | null;
}
