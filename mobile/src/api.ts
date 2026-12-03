/**
 * Client for the scene API: for now the laptop's `cpipe ui --phone` (D-025),
 * which has the same /api/v1/ paths as the planned Step 5 backend (docs/api.md).
 */
import type { Server } from "@/settings";

export type JobStatus =
  "none" | "running" | "succeeded" | "failed" | "waiting_for_colab" | "stopped";

export type SceneSummary = {
  id: string;
  name: string;
  updated_at: number;
  videos: number;
  heights: Label[]; // heights with a video on the laptop
  status: JobStatus;
  ready: boolean;
  thumbnail: boolean; // a picture of the room exists (pictures.thumbnail)
};

export type Step = {
  name: string;
  status: string;
  duration_s: number | null;
  error: string | null;
};

export type Job = {
  id: string;
  status: JobStatus;
  current_step: string | null;
  progress: number;
  steps: Step[];
  error: string | null;
  can_continue_partial: boolean;
  training: { step: number; total: number | null; splats: number | null } | null;
};

export type Variant = {
  id: string;
  kind: "before" | "after";
  viewer_url: string;
  size_bytes: number;
};

/** A renovated version of a room, in the same place: a renovation or a 3D edit. */
export type After = {
  id: string;
  name: string;
  kind: "renovation" | "edit";
  preview: boolean; // a before/after picture exists (pictures.after)
};

/** The phone's height while filming (docs/capture-guide.md: one video per height). */
export type Label = "bottom" | "middle" | "up";
export const LABELS: Label[] = ["bottom", "middle", "up"];
/** The heights as they stand in the room, for the screens' measuring rule. */
export const TOP_DOWN: Label[] = ["up", "middle", "bottom"];

/** Style presets of the renovation (D-032); ids as the laptop knows them. */
export type Style = "japandi" | "scandinavian" | "modern_minimalist";

/**
 * The room's renovation on the laptop (null until the room is ready). `state`:
 * null (none yet), previewing (one view being renovated), preview (waiting for
 * approval), renovating (every view), renovated (then its 3D room is trained:
 * `training`), failed. `task`: what the laptop is doing for it right now.
 */
export type Renovation = {
  state: "previewing" | "preview" | "renovating" | "renovated" | "failed" | null;
  name: string | null;
  style: Style | null;
  text: string | null;
  error: string | null;
  preview_ready: boolean;
  preview_at: string | null; // changes with every new preview
  frame_count: number;
  done: number;
  total: number | null;
  kept: number | null;
  task: "preview" | "renovate" | null;
  training: {
    status: string;
    brush: { step: number; total: number | null } | null;
  } | null;
};

export type SceneDetail = Omit<SceneSummary, "videos"> & {
  videos: { name: string; size: number; label: Label | "" }[];
  job: Job;
  afters: After[];
  renovation: Renovation | null;
};

export class ApiError extends Error {
  constructor(
    message: string,
    readonly status?: number,
  ) {
    super(message);
  }
}

export const baseUrl = (server: Server) => `http://${server.address.trim()}/api/v1`;

async function request<T>(server: Server, path: string, init: RequestInit = {}): Promise<T> {
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), 10_000);
  let response: Response;
  try {
    response = await fetch(`${baseUrl(server)}${path}`, {
      ...init,
      signal: controller.signal,
      headers: {
        Authorization: `Bearer ${server.code.trim()}`,
        ...(init.body ? { "Content-Type": "application/json" } : {}),
        ...init.headers,
      },
    });
  } catch {
    throw new ApiError(
      `Can't reach the laptop at ${server.address}. Is cpipe ui --phone running, and is the phone on the same Wi-Fi?`,
    );
  } finally {
    clearTimeout(timer);
  }
  const body = await response.json().catch(() => null);
  if (!response.ok) {
    throw new ApiError(body?.error ?? `The laptop answered ${response.status}.`, response.status);
  }
  return body as T;
}

export const api = {
  health: (server: Server) => request<{ status: string }>(server, "/health/"),
  scenes: (server: Server) => request<SceneSummary[]>(server, "/scenes/"),
  createScene: (server: Server, name: string) =>
    request<SceneSummary>(server, "/scenes/", { method: "POST", body: JSON.stringify({ name }) }),
  scene: (server: Server, id: string) =>
    request<SceneDetail>(server, `/scenes/${encodeURIComponent(id)}/`),
  /** Deletes the room and everything of it on the laptop (videos, 3D room). */
  deleteScene: (server: Server, id: string) =>
    request<{ deleted: string }>(server, `/scenes/${encodeURIComponent(id)}/`, {
      method: "DELETE",
    }),
  startJob: (server: Server, id: string) =>
    request<Job>(server, `/scenes/${encodeURIComponent(id)}/jobs/`, {
      method: "POST",
      body: JSON.stringify({ preset: "balanced" }),
    }),
  job: (server: Server, id: string) => request<Job>(server, `/jobs/${encodeURIComponent(id)}/`),
  /** Renovates one view of the room (Gemini, about 30 s): starts a new renovation. */
  previewRenovation: (server: Server, id: string, style: Style | null, text: string) =>
    request<Renovation>(server, `/scenes/${encodeURIComponent(id)}/renovation/preview/`, {
      method: "POST",
      body: JSON.stringify({ style, text }),
    }),
  /** After an approved preview: every view like it, then the renovated 3D room. */
  renovateRoom: (server: Server, id: string) =>
    request<Renovation>(server, `/scenes/${encodeURIComponent(id)}/renovation/`, {
      method: "POST",
      body: JSON.stringify({}),
    }),
  /** The room in the viewer; with `after` (an After's id), that version too, to compare. */
  variant: (server: Server, id: string, after?: string) =>
    request<Variant>(
      server,
      `/variants/${encodeURIComponent(id)}/` + (after ? `?after=${encodeURIComponent(after)}` : ""),
    ),
};

/** Image sources for <Image>: pictures from the laptop, sent with the pairing code. */
const picture = (server: Server, path: string) => ({
  uri: `${baseUrl(server)}${path}`,
  headers: { Authorization: `Bearer ${server.code.trim()}` },
});
export const pictures = {
  /** A frame of the room's video. */
  thumbnail: (server: Server, id: string) =>
    picture(server, `/scenes/${encodeURIComponent(id)}/thumbnail/`),
  /** One view of the room: left half as it is, right half renovated. */
  after: (server: Server, id: string, after: string) =>
    picture(
      server,
      `/scenes/${encodeURIComponent(id)}/afters/${after.split("/").map(encodeURIComponent).join("/")}/preview/`,
    ),
  /** The renovation's preview, half before, half after; `version` busts the cache. */
  renovationPreview: (server: Server, id: string, version: string) =>
    picture(server, `/scenes/${encodeURIComponent(id)}/renovation/preview/?v=${version}`),
};

export const statusLabel: Record<JobStatus, string> = {
  none: "Not processed",
  running: "Processing…",
  succeeded: "Ready",
  failed: "Failed",
  waiting_for_colab: "Waiting for Colab",
  stopped: "Stopped",
};
