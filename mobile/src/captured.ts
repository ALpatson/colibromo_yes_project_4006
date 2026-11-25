/**
 * Videos filmed on the capture screen, handed to the room screen when it is
 * shown again (screens don't return values in Expo Router). In memory only.
 */
import type { LocalVideo } from "@/upload";

const waiting = new Map<string, LocalVideo[]>();

export function addCaptured(sceneId: string, video: LocalVideo) {
  waiting.set(sceneId, [...(waiting.get(sceneId) ?? []), video]);
}

export function takeCaptured(sceneId: string): LocalVideo[] {
  const videos = waiting.get(sceneId) ?? [];
  waiting.delete(sceneId);
  return videos;
}
