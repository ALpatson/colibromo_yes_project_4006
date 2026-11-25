/**
 * Video upload to the laptop (PRD R6.2-5): the file is streamed by the phone's
 * native networking (not loaded into JavaScript), with progress, so videos of
 * several hundred MB work. Uses expo-file-system's legacy API, the one with a
 * raw-body upload and progress in SDK 58.
 */
import * as FileSystem from "expo-file-system/legacy";

import { ApiError, baseUrl, type Label } from "@/api";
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
    cancel: () => task.cancelAsync(),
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
