/**
 * Videos chosen or filmed for a room but not uploaded yet, kept on the phone per
 * room, so leaving the room's screen or closing the app does not lose the list.
 * The videos themselves stay where they are (gallery or the app's cache).
 */
import AsyncStorage from "@react-native-async-storage/async-storage";
import { File } from "expo-file-system";

import type { LocalVideo } from "@/upload";

const key = (sceneId: string) => `pending:${sceneId}`;

/** The room's waiting videos whose files still exist. */
export async function loadPending(sceneId: string): Promise<LocalVideo[]> {
  try {
    const videos = JSON.parse((await AsyncStorage.getItem(key(sceneId))) ?? "[]") as LocalVideo[];
    return videos.filter((v) => {
      try {
        return new File(v.uri).exists;
      } catch {
        return true; // a URI the File API can't check: let the upload try
      }
    });
  } catch {
    return [];
  }
}

export async function savePending(sceneId: string, videos: LocalVideo[]) {
  if (videos.length) await AsyncStorage.setItem(key(sceneId), JSON.stringify(videos));
  else await AsyncStorage.removeItem(key(sceneId));
}

/** Add or replace the video for one height. */
export async function addPending(sceneId: string, video: LocalVideo) {
  const videos = await loadPending(sceneId);
  await savePending(sceneId, [...videos.filter((v) => v.label !== video.label), video]);
}
