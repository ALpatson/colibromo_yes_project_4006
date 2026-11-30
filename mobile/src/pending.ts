/**
 * Videos chosen or filmed for a room but not uploaded yet, kept on the phone per
 * room, so leaving the room's screen or closing the app does not lose the list.
 *
 * Gallery videos stay where they are. Videos filmed in the app are moved out of
 * the camera's cache (which the system may clear) into the app's documents, and
 * deleted only once the laptop has them.
 */
import AsyncStorage from "@react-native-async-storage/async-storage";
import { Directory, File, Paths } from "expo-file-system";

import type { LocalVideo } from "@/upload";

const PREFIX = "pending:";
const key = (sceneId: string) => `${PREFIX}${sceneId}`;
const VIDEO = /\.(mp4|mov|m4v)$/i;

const filmedDir = () => new Directory(Paths.document, "filmed");

function fileExists(uri: string): boolean {
  try {
    return new File(uri).exists;
  } catch {
    return true; // a URI the File API can't check (gallery): let the upload try
  }
}

/** The room's waiting videos whose files still exist. */
export async function loadPending(sceneId: string): Promise<LocalVideo[]> {
  try {
    const videos = JSON.parse((await AsyncStorage.getItem(key(sceneId))) ?? "[]") as LocalVideo[];
    return videos.filter((v) => fileExists(v.uri));
  } catch {
    return [];
  }
}

export async function savePending(sceneId: string, videos: LocalVideo[]) {
  if (videos.length) await AsyncStorage.setItem(key(sceneId), JSON.stringify(videos));
  else await AsyncStorage.removeItem(key(sceneId));
}

/** A video just filmed: moved to safe storage and added to the room's waiting list. */
export async function keepFilmed(sceneId: string, uri: string, label: LocalVideo["label"]) {
  const dir = filmedDir();
  dir.create({ intermediates: true, idempotent: true });
  const file = new File(uri);
  await file.move(dir); // updates file.uri
  const video: LocalVideo = { uri: file.uri, label, size: file.size || null };
  const videos = await loadPending(sceneId);
  await savePending(sceneId, [...videos.filter((v) => v.label !== label), video]);
}

/**
 * After a successful upload: free the space of the app's own copy, a video filmed
 * in the app or the copy the video picker makes in the cache (left there, it would
 * show up as "filmed in the app, not uploaded").
 */
export function forgetUploaded(video: LocalVideo) {
  const own = [filmedDir().uri, Paths.cache.uri];
  if (!own.some((dir) => video.uri.startsWith(dir))) return; // the user's own files stay
  try {
    new File(video.uri).delete();
  } catch {
    // already gone
  }
}

export type FilmedVideo = { uri: string; size: number; time: number };

/**
 * Videos filmed in the app that no room is waiting for (e.g. lost before the
 * list was kept): in the app's safe folder or still in the camera's cache.
 */
export async function findUnassigned(): Promise<FilmedVideo[]> {
  const keys = (await AsyncStorage.getAllKeys()).filter((k) => k.startsWith(PREFIX));
  const used = new Set<string>();
  for (const [, raw] of await AsyncStorage.multiGet(keys)) {
    for (const v of JSON.parse(raw ?? "[]") as LocalVideo[]) used.add(v.uri);
  }
  const found: FilmedVideo[] = [];
  const visit = (dir: Directory, depth: number) => {
    if (!dir.exists) return;
    for (const entry of dir.list()) {
      if (entry instanceof Directory) {
        if (depth > 0) visit(entry, depth - 1);
      } else if (VIDEO.test(entry.name) && !used.has(entry.uri) && entry.size > 0) {
        found.push({ uri: entry.uri, size: entry.size, time: entry.lastModified ?? 0 });
      }
    }
  };
  try {
    visit(filmedDir(), 0);
    visit(Paths.cache, 2); // expo-camera records into the cache (e.g. cache/Camera/)
  } catch {
    // unreadable folder: show what was found
  }
  return found.sort((a, b) => b.time - a.time);
}
