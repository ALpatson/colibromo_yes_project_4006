/**
 * Videos chosen or filmed for a room but not uploaded yet, kept on the phone per
 * room, so leaving the room's screen or closing the app does not lose the list.
 *
 * Gallery videos stay where they are. Videos filmed in the app are moved out of
 * the camera's cache (which the system may clear) into the app's documents as
 * `<room>~<height>~<time>.<ext>`, so even if the list is lost they go back to
 * their room and height by themselves, and are deleted only once the laptop
 * has them.
 */
import AsyncStorage from "@react-native-async-storage/async-storage";
import { Directory, File, Paths } from "expo-file-system";

import { LABELS, type Label } from "@/api";
import type { LocalVideo } from "@/upload";

const key = (sceneId: string) => `pending:${sceneId}`;

const filmedDir = () => new Directory(Paths.document, "filmed");

function fileExists(uri: string): boolean {
  try {
    return new File(uri).exists;
  } catch {
    return true; // a URI the File API can't check (gallery): let the upload try
  }
}

/** Videos filmed in the app for this room, newest per height (from their names). */
function filmedFor(sceneId: string): LocalVideo[] {
  const dir = filmedDir();
  if (!dir.exists) return [];
  const newest = new Map<Label, { file: File; time: number }>();
  for (const entry of dir.list()) {
    if (!(entry instanceof File)) continue;
    const [room, label, time] = entry.name.split("~");
    if (room !== sceneId || !LABELS.includes(label as Label)) continue;
    const t = parseInt(time, 10) || 0;
    if (t >= (newest.get(label as Label)?.time ?? -1))
      newest.set(label as Label, { file: entry, time: t });
  }
  return [...newest].map(([label, { file }]) => ({
    uri: file.uri,
    label,
    size: file.size || null,
  }));
}

/** The room's waiting videos whose files still exist, plus any filmed video of a
 * height the list has no video for (the list was lost or never saved). */
export async function loadPending(sceneId: string): Promise<LocalVideo[]> {
  let videos: LocalVideo[] = [];
  try {
    videos = JSON.parse((await AsyncStorage.getItem(key(sceneId))) ?? "[]") as LocalVideo[];
  } catch {
    // unreadable list: rebuilt from the filmed videos below
  }
  videos = videos.filter((v) => fileExists(v.uri));
  try {
    for (const filmed of filmedFor(sceneId)) {
      if (!videos.some((v) => v.label === filmed.label)) videos.push(filmed);
    }
  } catch {
    // unreadable folder: keep the list as it is
  }
  return videos;
}

export async function savePending(sceneId: string, videos: LocalVideo[]) {
  if (videos.length) await AsyncStorage.setItem(key(sceneId), JSON.stringify(videos));
  else await AsyncStorage.removeItem(key(sceneId));
}

/** A video just filmed: moved to safe storage under its room and height, and
 * added to the room's waiting list. */
export async function keepFilmed(sceneId: string, uri: string, label: Label) {
  const dir = filmedDir();
  dir.create({ intermediates: true, idempotent: true });
  const file = new File(uri);
  await file.move(dir); // updates file.uri
  file.rename(`${sceneId}~${label}~${Date.now()}.${file.extension.replace(".", "") || "mp4"}`);
  const video: LocalVideo = { uri: file.uri, label, size: file.size || null };
  const videos = await loadPending(sceneId);
  await savePending(sceneId, [...videos.filter((v) => v.label !== label), video]);
}

/** After a successful upload: free the space of a video filmed in the app. */
export function forgetUploaded(video: LocalVideo) {
  if (!video.uri.startsWith(filmedDir().uri)) return; // gallery videos are the user's
  try {
    new File(video.uri).delete();
  } catch {
    // already gone
  }
}
