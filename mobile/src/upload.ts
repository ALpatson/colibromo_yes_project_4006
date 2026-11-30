/**
 * Video upload to the laptop (PRD R6.2-5): the file is streamed by the phone's
 * native networking (not loaded into JavaScript), with progress, so videos of
 * several hundred MB work. Uses expo-file-system's legacy API, the one with a
 * raw-body upload and progress in SDK 58.
 */
import * as FileSystem from "expo-file-system/legacy";
import { activateKeepAwakeAsync, deactivateKeepAwake } from "expo-keep-awake";
import { useSyncExternalStore } from "react";

import { api, ApiError, baseUrl, type Label, LABELS } from "@/api";
import { forgetUploaded, loadPending, savePending } from "@/pending";
import type { Server } from "@/settings";

/** A video on the phone waiting to be uploaded. */
export type LocalVideo = { uri: string; label: Label; size: number | null };

/** File name on the laptop: the label plus the video's own extension (bottom.mov). */
export function uploadName(video: LocalVideo): string {
  const ext = video.uri.match(/\.(mp4|mov|m4v)$/i)?.[1]?.toLowerCase() ?? "mp4";
  return `${video.label}.${ext}`;
}

export function uploadVideo(
  server: Server,
  sceneId: string,
  video: LocalVideo,
  onProgress: (sent: number, total: number) => void,
) {
  const url =
    `${baseUrl(server)}/scenes/${encodeURIComponent(sceneId)}/videos/` +
    `${encodeURIComponent(uploadName(video))}?label=${video.label}`;
  const task = FileSystem.createUploadTask(
    url,
    video.uri,
    {
      httpMethod: "PUT",
      uploadType: FileSystem.FileSystemUploadType.BINARY_CONTENT,
      headers: { Authorization: `Bearer ${server.code.trim()}` },
    },
    (data) => onProgress(data.totalBytesSent, data.totalBytesExpectedToSend),
  );
  return {
    async done(): Promise<void> {
      let result;
      try {
        result = await task.uploadAsync();
      } catch {
        throw new ApiError(`Upload stopped: can't reach the laptop at ${server.address}.`);
      }
      if (!result) throw new ApiError("Upload cancelled.");
      if (result.status >= 300) {
        let message = `The laptop answered ${result.status}.`;
        try {
          message = JSON.parse(result.body).error ?? message;
        } catch {
          // not JSON: keep the status
        }
        throw new ApiError(message, result.status);
      }
    },
  };
}

/**
 * The upload in progress, kept outside the screens: leaving the room's screen
 * does not stop it, and the screen shows it again when opened. One at a time.
 */
export type UploadState = { sceneId: string; label: Label; sent: number; total: number } | null;

let current: UploadState = null;
const listeners = new Set<() => void>();
function setCurrent(next: UploadState) {
  current = next;
  listeners.forEach((listener) => listener());
}

export function useUpload(): UploadState {
  return useSyncExternalStore(
    (listener) => {
      listeners.add(listener);
      return () => listeners.delete(listener);
    },
    () => current,
  );
}

/**
 * Upload the room's waiting videos one by one (each is removed from the waiting
 * list once the laptop has it), then start the processing on the laptop.
 * Throws on the first failure; the videos not sent stay waiting for a retry.
 */
export async function uploadRoom(server: Server, sceneId: string): Promise<void> {
  if (current) throw new ApiError("Another room is uploading; wait until it has finished.");
  const waiting = await loadPending(sceneId);
  await activateKeepAwakeAsync("upload"); // the screen must not sleep during the upload
  try {
    for (const label of LABELS) {
      const video = waiting.find((v) => v.label === label);
      if (!video) continue;
      setCurrent({ sceneId, label, sent: 0, total: video.size ?? 0 });
      await uploadVideo(server, sceneId, video, (sent, total) =>
        setCurrent({ sceneId, label, sent, total }),
      ).done(); // throws unless the laptop has the whole video
      const left = await loadPending(sceneId);
      await savePending(
        sceneId,
        left.filter((v) => v.uri !== video.uri),
      );
      forgetUploaded(video);
    }
    setCurrent(null);
    await api.startJob(server, sceneId);
  } finally {
    setCurrent(null);
    deactivateKeepAwake("upload");
  }
}
