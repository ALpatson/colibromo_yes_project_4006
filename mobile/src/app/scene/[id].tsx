import { activateKeepAwakeAsync, deactivateKeepAwake } from "expo-keep-awake";
import * as ImagePicker from "expo-image-picker";
import { router, Stack, useFocusEffect, useLocalSearchParams } from "expo-router";
import { useCallback, useEffect, useRef, useState } from "react";
import { ActivityIndicator, Pressable, ScrollView, StyleSheet, Text, View } from "react-native";

import { api, type Job, type Label, LABELS, type SceneDetail, statusLabel } from "@/api";
import {
  type FilmedVideo,
  findUnassigned,
  forgetUploaded,
  loadPending,
  savePending,
} from "@/pending";
import { Spacing, type Palette } from "@/constants/theme";
import { useTheme } from "@/hooks/use-theme";
import { loadServer } from "@/settings";
import { type LocalVideo, uploadVideo } from "@/upload";

const STEP_NAMES: Record<string, string> = {
  validate: "Checking the videos",
  extract_frames: "Extracting frames",
  poses: "Placing the cameras (COLMAP)",
  train: "Building the 3D room",
  export: "Saving the result",
};

const mb = (n: number) => `${(n / 1024 / 1024).toFixed(0)} MB`;

type Upload = { label: Label; sent: number; total: number };

/**
 * One room (PRD R6.2-3 to 6): its three videos (film or choose, then upload),
 * the processing on the laptop, and the button to open it in 3D.
 */
export default function SceneScreen() {
  const { id } = useLocalSearchParams<{ id: string }>();
  const theme = useTheme();
  const [scene, setScene] = useState<SceneDetail | null>(null);
  const [local, setLocalState] = useState<LocalVideo[]>([]);
  const [upload, setUpload] = useState<Upload | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [showTips, setShowTips] = useState(false);
  const [unassigned, setUnassigned] = useState<FilmedVideo[]>([]);
  const cancelUpload = useRef<(() => void) | null>(null);

  // Videos waiting to be uploaded, saved on the phone at every change.
  const setLocal = useCallback(
    (update: (videos: LocalVideo[]) => LocalVideo[]) =>
      setLocalState((videos) => {
        const next = update(videos);
        savePending(id, next).then(() => findUnassigned().then(setUnassigned));
        return next;
      }),
    [id],
  );

  const refresh = useCallback(async () => {
    try {
      const server = await loadServer();
      if (!server) throw new Error("Not connected to the laptop.");
      setScene(await api.scene(server, id));
    } catch (err) {
      setError(String(err instanceof Error ? err.message : err));
    }
  }, [id]);

  // On showing the screen: refresh, and reload the waiting videos (also those
  // just filmed on the capture screen).
  useFocusEffect(
    useCallback(() => {
      loadPending(id).then(setLocalState);
      findUnassigned().then(setUnassigned);
      refresh();
    }, [id, refresh]),
  );

  // Follow the processing every 3 s (R6.2-6); this also resumes when the app comes back.
  const running = scene?.job.status === "running";
  useEffect(() => {
    if (!running) return;
    const timer = setInterval(refresh, 3000);
    return () => clearInterval(timer);
  }, [running, refresh]);

  useEffect(() => () => cancelUpload.current?.(), []);

  async function choose(label: Label) {
    const permission = await ImagePicker.requestMediaLibraryPermissionsAsync();
    if (!permission.granted) {
      setError("The app needs access to your videos to choose one.");
      return;
    }
    const result = await ImagePicker.launchImageLibraryAsync({
      mediaTypes: ["videos"],
      // The original file, not a re-encoded copy.
      preferredAssetRepresentationMode:
        ImagePicker.UIImagePickerPreferredAssetRepresentationMode.Current,
    });
    if (result.canceled) return;
    const asset = result.assets[0];
    setLocal((videos) => [
      ...videos.filter((v) => v.label !== label),
      { uri: asset.uri, label, size: asset.fileSize ?? null },
    ]);
  }

  async function uploadAndStart() {
    const server = await loadServer();
    if (!server) return;
    setError(null);
    await activateKeepAwakeAsync("upload"); // the screen must not sleep during the upload
    try {
      for (const video of LABELS.map((l) => local.find((v) => v.label === l)).filter(
        (v): v is LocalVideo => !!v,
      )) {
        const task = uploadVideo(server, id, video, (sent, total) =>
          setUpload({ label: video.label, sent, total }),
        );
        cancelUpload.current = task.cancel;
        setUpload({ label: video.label, sent: 0, total: video.size ?? 0 });
        await task.done(); // throws unless the laptop has the whole video
        setLocal((videos) => videos.filter((v) => v !== video));
        forgetUploaded(video);
      }
      setUpload(null);
      await api.startJob(server, id);
      await refresh();
    } catch (err) {
      setUpload(null);
      await refresh(); // show what did reach the laptop
      setError(
        `${String(err instanceof Error ? err.message : err)} Check the phone is still on the ` +
          "laptop's Wi-Fi (not mobile data), then tap the button again: videos already on " +
          "the laptop are not sent twice.",
      );
    } finally {
      cancelUpload.current = null;
      deactivateKeepAwake("upload");
    }
  }

  if (!scene) {
    return (
      <View style={[styles.centre, { backgroundColor: theme.background }]}>
        {error ? (
          <Text style={{ color: theme.danger, textAlign: "center" }}>{error}</Text>
        ) : (
          <ActivityIndicator />
        )}
      </View>
    );
  }

  const onLaptop = (label: Label) => scene.videos.find((v) => v.label === label);
  const hasMiddle = !!onLaptop("middle") || local.some((v) => v.label === "middle");
  const busy = !!upload || running;
  const canStart =
    !busy &&
    hasMiddle &&
    (local.length > 0 || ["none", "failed", "stopped"].includes(scene.job.status));

  return (
    <ScrollView
      style={{ backgroundColor: theme.background }}
      contentContainerStyle={styles.content}
    >
      <Stack.Screen options={{ title: scene.name.replace(/_/g, " ") }} />

      <JobCard job={scene.job} theme={theme} sceneId={id} />

      <Text style={[styles.heading, { color: theme.text }]}>Videos</Text>
      <Text style={{ color: theme.textSecondary }}>
        One video per height, the middle one at least. Same orientation for all.
      </Text>
      {LABELS.map((label) => {
        const remote = onLaptop(label);
        const mine = local.find((v) => v.label === label);
        const uploading = upload?.label === label ? upload : null;
        return (
          <View key={label} style={[styles.card, { backgroundColor: theme.backgroundElement }]}>
            <View style={{ flex: 1, gap: 2 }}>
              <Text style={[styles.label, { color: theme.text }]}>{label}</Text>
              <Text style={{ color: theme.textSecondary }}>
                {uploading
                  ? `Uploading ${uploading.total ? Math.round((uploading.sent / uploading.total) * 100) : 0}%` +
                    (uploading.total ? ` of ${mb(uploading.total)}` : "")
                  : remote
                    ? `On the laptop (${mb(remote.size)})`
                    : mine
                      ? `Ready to upload${mine.size ? ` (${mb(mine.size)})` : ""}`
                      : "Not added"}
              </Text>
              {uploading && uploading.total > 0 && (
                <Bar value={uploading.sent / uploading.total} theme={theme} />
              )}
            </View>
            {!remote && !busy && (
              <View style={styles.actions}>
                <SmallButton
                  title="Film"
                  theme={theme}
                  onPress={() => router.push({ pathname: "/capture", params: { id, label } })}
                />
                <SmallButton title="Choose" theme={theme} onPress={() => choose(label)} />
              </View>
            )}
          </View>
        );
      })}

      {!busy && unassigned.length > 0 && (
        <View style={[styles.card, styles.job, { backgroundColor: theme.backgroundElement }]}>
          <Text style={[styles.label, { color: theme.text, textTransform: "none" }]}>
            Filmed in the app, not uploaded
          </Text>
          <Text style={{ color: theme.textSecondary }}>
            Newest first. Tap the height a video was filmed at to add it to this room.
          </Text>
          {unassigned.map((video) => (
            <View key={video.uri} style={styles.recover}>
              <Text style={{ color: theme.text, flex: 1 }}>
                {video.time ? new Date(video.time).toLocaleString() : "Unknown time"} ·{" "}
                {mb(video.size)}
              </Text>
              {LABELS.filter((l) => !onLaptop(l)).map((label) => (
                <SmallButton
                  key={label}
                  title={label}
                  theme={theme}
                  onPress={() =>
                    setLocal((videos) => [
                      ...videos.filter((v) => v.label !== label),
                      { uri: video.uri, label, size: video.size },
                    ])
                  }
                />
              ))}
            </View>
          ))}
        </View>
      )}

      {error && <Text style={{ color: theme.danger }}>{error}</Text>}

      {(local.length > 0 || canStart) && (
        <Pressable
          style={[styles.button, { backgroundColor: theme.accent, opacity: canStart ? 1 : 0.5 }]}
          onPress={uploadAndStart}
          disabled={!canStart}
        >
          <Text style={[styles.buttonText, { color: theme.accentText }]}>
            {local.length ? "Upload and start processing" : "Start processing"}
          </Text>
        </Pressable>
      )}
      {upload && (
        <Text style={{ color: theme.textSecondary, textAlign: "center" }}>
          Keep the app open until the upload finishes.
        </Text>
      )}
      {!hasMiddle && local.length > 0 && (
        <Text style={{ color: theme.warning }}>Add the middle video to start.</Text>
      )}

      <Pressable onPress={() => setShowTips((s) => !s)}>
        <Text style={[styles.heading, { color: theme.text }]}>
          {showTips ? "▾" : "▸"} How to film a room
        </Text>
      </Pressable>
      {showTips && <Tips theme={theme} />}
    </ScrollView>
  );
}

function JobCard({ job, theme, sceneId }: { job: Job; theme: Palette; sceneId: string }) {
  if (job.status === "none") return null;
  const colour =
    job.status === "succeeded"
      ? theme.accent
      : job.status === "failed"
        ? theme.danger
        : theme.warning;
  return (
    <View style={[styles.card, styles.job, { backgroundColor: theme.backgroundElement }]}>
      <Text style={[styles.label, { color: colour }]}>{statusLabel[job.status]}</Text>
      {job.status === "running" && (
        <>
          <Text style={{ color: theme.text }}>
            {job.current_step ? (STEP_NAMES[job.current_step] ?? job.current_step) : "Starting"}
            {job.training?.total
              ? ` · step ${job.training.step.toLocaleString()} of ${job.training.total.toLocaleString()}`
              : ""}
          </Text>
          <Bar value={job.progress} theme={theme} />
          <Text style={{ color: theme.textSecondary }}>
            This runs on the laptop and can take a while; you can close the app and come back.
          </Text>
        </>
      )}
      {job.status === "failed" && job.error && (
        <Text style={{ color: theme.text }}>{job.error}</Text>
      )}
      {job.status === "waiting_for_colab" && (
        <Text style={{ color: theme.text }}>Train it on Colab, then import it on the laptop.</Text>
      )}
      {job.status === "stopped" && (
        <Text style={{ color: theme.text }}>
          The processing stopped before the end. Start it again to continue.
        </Text>
      )}
      {job.status === "succeeded" && (
        <Pressable
          style={[styles.button, { backgroundColor: theme.accent }]}
          onPress={() => router.push({ pathname: "/viewer/[id]", params: { id: sceneId } })}
        >
          <Text style={[styles.buttonText, { color: theme.accentText }]}>Open in 3D</Text>
        </Pressable>
      )}
    </View>
  );
}

function Bar({ value, theme }: { value: number; theme: Palette }) {
  return (
    <View style={[styles.track, { backgroundColor: theme.border }]}>
      <View
        style={[
          styles.fill,
          { backgroundColor: theme.accent, width: `${Math.min(1, Math.max(0, value)) * 100}%` },
        ]}
      />
    </View>
  );
}

function SmallButton({
  title,
  theme,
  onPress,
}: {
  title: string;
  theme: Palette;
  onPress: () => void;
}) {
  return (
    <Pressable
      onPress={onPress}
      style={({ pressed }) => [
        styles.small,
        { borderColor: theme.accent, opacity: pressed ? 0.6 : 1 },
      ]}
    >
      <Text style={{ color: theme.accent, fontWeight: "600" }}>{title}</Text>
    </Pressable>
  );
}

/** The short version of docs/capture-guide.md (PRD R6.2-3). */
function Tips({ theme }: { theme: Palette }) {
  const tips = [
    "Lights on, and nobody moving in the room.",
    "Three videos, one per height: bottom (knee to hip), middle (chest), up (arms raised).",
    "Walk slowly along the walls, facing into the room, all the way round. Don't spin in the middle.",
    "Turn slowly at corners; quick turns make blurry frames.",
    "About 1–1.5 minutes per video. Finish where you started.",
    "Hold the phone the same way for all three (landscape recommended).",
    "Avoid mirrors and filming straight into bright windows.",
  ];
  return (
    <View style={{ gap: Spacing.two }}>
      {tips.map((tip) => (
        <Text key={tip} style={{ color: theme.text, lineHeight: 21 }}>
          • {tip}
        </Text>
      ))}
    </View>
  );
}

const styles = StyleSheet.create({
  centre: { flex: 1, alignItems: "center", justifyContent: "center", padding: Spacing.four },
  content: { padding: Spacing.three, gap: Spacing.two, paddingBottom: Spacing.five * 2 },
  heading: { fontSize: 18, fontWeight: "700", marginTop: Spacing.three },
  card: {
    flexDirection: "row",
    alignItems: "center",
    gap: Spacing.three,
    padding: Spacing.three,
    borderRadius: 12,
  },
  job: { flexDirection: "column", alignItems: "stretch", gap: Spacing.two },
  label: { fontSize: 17, fontWeight: "600", textTransform: "capitalize" },
  actions: { flexDirection: "row", gap: Spacing.two },
  recover: { flexDirection: "row", alignItems: "center", gap: Spacing.one, flexWrap: "wrap" },
  small: { borderWidth: 1.5, borderRadius: 8, paddingVertical: 6, paddingHorizontal: 12 },
  button: { marginTop: Spacing.two, borderRadius: 10, paddingVertical: 14, alignItems: "center" },
  buttonText: { fontSize: 17, fontWeight: "600" },
  track: { height: 6, borderRadius: 3, overflow: "hidden", marginTop: Spacing.one },
  fill: { height: 6, borderRadius: 3 },
});
