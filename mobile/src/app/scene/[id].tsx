import * as ImagePicker from "expo-image-picker";
import { router, Stack, useFocusEffect, useLocalSearchParams } from "expo-router";
import { useCallback, useEffect, useState } from "react";
import {
  ActivityIndicator,
  Alert,
  Pressable,
  ScrollView,
  StyleSheet,
  Text,
  View,
} from "react-native";
import { useSafeAreaInsets } from "react-native-safe-area-context";

import { api, type Job, type Label, type SceneDetail, statusLabel, TOP_DOWN } from "@/api";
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
import { type LocalVideo, uploadRoom, useUpload } from "@/upload";

const STEP_NAMES: Record<string, string> = {
  validate: "Checking the videos",
  extract_frames: "Extracting frames",
  poses: "Placing the cameras (COLMAP)",
  train: "Building the 3D room",
  export: "Saving the result",
};

/** How to hold the phone at each height (docs/capture-guide.md). */
const HEIGHTS: Record<Label, { where: string; aim: string }> = {
  up: { where: "arms raised", aim: "Aim slightly down" },
  middle: { where: "chest height", aim: "Aim level" },
  bottom: { where: "knee height", aim: "Aim level or slightly up" },
};

const mb = (n: number) => `${(n / 1024 / 1024).toFixed(0)} MB`;

/**
 * One room (PRD R6.2-3 to 6): its three heights on a measuring rule (film or
 * choose each video), the upload, the processing on the laptop, and the 3D room.
 */
export default function SceneScreen() {
  const { id } = useLocalSearchParams<{ id: string }>();
  const theme = useTheme();
  const insets = useSafeAreaInsets();
  const [scene, setScene] = useState<SceneDetail | null>(null);
  const [local, setLocalState] = useState<LocalVideo[]>([]);
  const [error, setError] = useState<string | null>(null);
  const [showTips, setShowTips] = useState(false);
  const [unassigned, setUnassigned] = useState<FilmedVideo[]>([]);
  const anyUpload = useUpload(); // runs on even when this screen is closed
  const upload = anyUpload?.sceneId === id ? anyUpload : null;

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

  // Each time a video is done (or the upload ends): show what the laptop now has.
  const uploadingLabel = upload?.label;
  useEffect(() => {
    loadPending(id).then(setLocalState);
    refresh();
  }, [uploadingLabel, id, refresh]);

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
    try {
      await uploadRoom(server, id); // keeps going if this screen is closed
    } catch (err) {
      setError(
        `${String(err instanceof Error ? err.message : err)} Check the phone is still on the ` +
          "laptop's Wi-Fi (not mobile data), then tap the button again: videos already on " +
          "the laptop are not sent twice.",
      );
    }
    await refresh(); // show what did reach the laptop
  }

  function confirmDelete(name: string) {
    Alert.alert(
      `Delete ${name}?`,
      "Its videos and its 3D room are removed from the laptop. This can't be undone.",
      [
        { text: "Cancel", style: "cancel" },
        { text: "Delete", style: "destructive", onPress: deleteRoom },
      ],
    );
  }

  async function deleteRoom() {
    try {
      const server = await loadServer();
      if (!server) throw new Error("Not connected to the laptop.");
      await api.deleteScene(server, id);
      // Videos filmed for it in the app and not sent: gone with the room.
      local.forEach(forgetUploaded);
      await savePending(id, []);
      router.back();
    } catch (err) {
      setError(String(err instanceof Error ? err.message : err));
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
  const busy = !!anyUpload || running; // one upload at a time, whichever room
  const canStart =
    !busy &&
    hasMiddle &&
    (local.length > 0 || ["none", "failed", "stopped"].includes(scene.job.status));
  const ready = scene.job.status === "succeeded" && local.length === 0;
  const missing = TOP_DOWN.filter((l) => !onLaptop(l) && !local.some((v) => v.label === l));

  // The one line above the main button: what is going on, or what is missing.
  const hint = upload
    ? "You can leave this screen: the upload goes on, and the processing starts when it ends."
    : anyUpload
      ? "Another room is uploading; this one can upload once it has finished."
      : !hasMiddle
        ? "Film the middle height to send the room."
        : missing.length && canStart
          ? `You can send now; filming ${missing.join(" and ")} too gives a better 3D room.`
          : null;

  return (
    <View style={{ flex: 1, backgroundColor: theme.background }}>
      <Stack.Screen options={{ title: "" }} />
      {/* "automatic": starts below the see-through top bar (iOS 26), not under it */}
      <ScrollView contentContainerStyle={styles.content} contentInsetAdjustmentBehavior="automatic">
        <Text style={[styles.title, { color: theme.text }]}>{scene.name.replace(/_/g, " ")}</Text>
        <Text style={[styles.sub, { color: theme.textSecondary }]}>
          Film slowly, all the way round, once at each height.
        </Text>

        <JobPanel job={scene.job} theme={theme} />

        {scene.afters.length > 0 && (
          <View>
            <Text style={[styles.section, { color: theme.text }]}>Renovations</Text>
            <Text style={[styles.note, { color: theme.textSecondary }]}>
              This room with changes, in the same place. Compare to switch between before and after.
            </Text>
            {scene.afters.map((after) => (
              <Pressable
                key={after.id}
                onPress={() =>
                  router.push({
                    pathname: "/viewer/[id]",
                    params: { id, after: after.id, name: after.name },
                  })
                }
                accessibilityRole="button"
                style={({ pressed }) => [
                  styles.afterRow,
                  { borderColor: theme.border, opacity: pressed ? 0.6 : 1 },
                ]}
              >
                {/* Half plaster, half blue: "before | after" */}
                <View style={[styles.swatch, { backgroundColor: theme.field }]}>
                  <View style={[styles.swatchAfter, { backgroundColor: theme.accent }]} />
                </View>
                <View style={{ flex: 1, gap: 2 }}>
                  <Text style={[styles.afterName, { color: theme.text }]} numberOfLines={2}>
                    {after.name[0].toUpperCase() + after.name.slice(1)}
                  </Text>
                  <Text style={{ color: theme.textSecondary, fontSize: 14 }}>
                    {after.kind === "renovation" ? "Renovation" : "3D edit"}
                  </Text>
                </View>
                <Text style={[styles.compare, { color: theme.accent }]}>Compare</Text>
              </Pressable>
            ))}
          </View>
        )}

        <View style={styles.rule}>
          <Ruler theme={theme} />
          {TOP_DOWN.map((label) => (
            <Station
              key={label}
              label={label}
              theme={theme}
              remote={!!onLaptop(label)}
              mine={local.find((v) => v.label === label)}
              uploading={upload?.label === label ? upload : null}
              busy={busy}
              onFilm={() => router.push({ pathname: "/capture", params: { id, label } })}
              onChoose={() => choose(label)}
            />
          ))}
        </View>

        {!busy && unassigned.length > 0 && (
          <View style={[styles.panel, { backgroundColor: theme.backgroundElement }]}>
            <Text style={[styles.panelTitle, { color: theme.text }]}>
              Filmed in the app, not sent yet
            </Text>
            <Text style={{ color: theme.textSecondary }}>
              Newest first. Tap the height a video was filmed at to add it to this room.
            </Text>
            {unassigned.map((video) => (
              <View key={video.uri} style={styles.recover}>
                <Text style={{ color: theme.text, flex: 1 }}>
                  {video.time ? new Date(video.time).toLocaleString() : "Unknown time"},{" "}
                  {mb(video.size)}
                </Text>
                {TOP_DOWN.filter((l) => !onLaptop(l)).map((label) => (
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

        {error && <Text style={{ color: theme.danger, lineHeight: 21 }}>{error}</Text>}

        <Pressable onPress={() => setShowTips((s) => !s)} accessibilityRole="button">
          <Text style={[styles.tipsToggle, { color: theme.accent }]}>
            {showTips ? "Hide filming tips" : "Filming tips"}
          </Text>
        </Pressable>
        {showTips && <Tips theme={theme} />}

        {!busy && (
          <Pressable
            onPress={() => confirmDelete(scene.name.replace(/_/g, " "))}
            accessibilityRole="button"
            style={styles.delete}
          >
            <Text style={[styles.deleteText, { color: theme.danger }]}>Delete room</Text>
          </Pressable>
        )}
      </ScrollView>

      <View
        style={[
          styles.footer,
          { paddingBottom: insets.bottom + Spacing.three, backgroundColor: theme.background },
        ]}
      >
        {hint && <Text style={[styles.hint, { color: theme.textSecondary }]}>{hint}</Text>}
        {ready ? (
          <Primary
            title="Open in 3D"
            theme={theme}
            onPress={() => router.push({ pathname: "/viewer/[id]", params: { id } })}
          />
        ) : (
          (local.length > 0 || canStart || !!upload) && (
            <Primary
              title={local.length || upload ? "Send to the laptop" : "Start processing"}
              theme={theme}
              disabled={!canStart}
              onPress={uploadAndStart}
            />
          )
        )}
      </View>
    </View>
  );
}

/** The measuring rule's line and tick marks, behind the three stations. */
function Ruler({ theme }: { theme: Palette }) {
  return (
    <View style={[styles.ruler, { borderColor: theme.text }]} pointerEvents="none">
      {Array.from({ length: 31 }, (_, i) => (
        <View
          key={i}
          style={{ height: 1.5, width: i % 5 === 0 ? 14 : 7, backgroundColor: theme.text }}
        />
      ))}
    </View>
  );
}

function Station({
  label,
  theme,
  remote,
  mine,
  uploading,
  busy,
  onFilm,
  onChoose,
}: {
  label: Label;
  theme: Palette;
  remote: boolean;
  mine: LocalVideo | undefined;
  uploading: { sent: number; total: number } | null;
  busy: boolean;
  onFilm: () => void;
  onChoose: () => void;
}) {
  const done = remote || !!mine;
  const percent =
    uploading && uploading.total ? Math.round((uploading.sent / uploading.total) * 100) : 0;
  return (
    <View style={styles.station}>
      <View
        style={[
          styles.mark,
          done
            ? { backgroundColor: theme.doneMark, height: 5, top: 9 }
            : { backgroundColor: theme.text },
        ]}
      />
      <Text style={[styles.height, { color: theme.text }]}>
        {label[0].toUpperCase() + label.slice(1)}
        <Text style={[styles.where, { color: theme.textSecondary }]}>
          {"  "}
          {HEIGHTS[label].where}
        </Text>
      </Text>
      <Text style={[styles.aim, { color: theme.textSecondary }]}>{HEIGHTS[label].aim}</Text>
      {uploading ? (
        <>
          <Text style={[styles.state, { color: theme.accent }]}>
            Sending {percent}%{uploading.total ? ` of ${mb(uploading.total)}` : ""}
          </Text>
          <Bar value={uploading.total ? uploading.sent / uploading.total : 0} theme={theme} />
        </>
      ) : remote ? (
        <Text style={[styles.state, { color: theme.done }]}>On the laptop</Text>
      ) : mine ? (
        <View style={styles.inline}>
          <Text style={[styles.state, { color: theme.done }]}>
            Filmed{mine.size ? `, ${mb(mine.size)}` : ""}
          </Text>
          {!busy && (
            <>
              <TextButton title="Redo" theme={theme} onPress={onFilm} />
              <TextButton title="Choose another" theme={theme} onPress={onChoose} />
            </>
          )}
        </View>
      ) : (
        !busy && (
          <View style={styles.actions}>
            <SmallButton title="Film" theme={theme} filled onPress={onFilm} />
            <SmallButton title="From gallery" theme={theme} onPress={onChoose} />
          </View>
        )
      )}
    </View>
  );
}

function JobPanel({ job, theme }: { job: Job; theme: Palette }) {
  if (job.status === "none") return null;
  const colour =
    job.status === "succeeded"
      ? theme.accent
      : job.status === "failed"
        ? theme.danger
        : theme.warning;
  return (
    <View style={[styles.panel, { backgroundColor: theme.backgroundElement }]}>
      <Text style={[styles.panelTitle, { color: colour }]}>
        {job.status === "succeeded" ? "Ready to walk through" : statusLabel[job.status]}
      </Text>
      {job.status === "running" && (
        <>
          <Text style={{ color: theme.text }}>
            {job.current_step ? (STEP_NAMES[job.current_step] ?? job.current_step) : "Starting"}
            {job.training?.total
              ? `, step ${job.training.step.toLocaleString()} of ${job.training.total.toLocaleString()}`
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

function Primary({
  title,
  theme,
  onPress,
  disabled = false,
}: {
  title: string;
  theme: Palette;
  onPress: () => void;
  disabled?: boolean;
}) {
  return (
    <Pressable
      onPress={onPress}
      disabled={disabled}
      accessibilityRole="button"
      accessibilityState={{ disabled }}
      style={({ pressed }) => [
        styles.primary,
        { backgroundColor: theme.accent, opacity: disabled ? 0.4 : pressed ? 0.85 : 1 },
      ]}
    >
      <Text style={[styles.primaryText, { color: theme.accentText }]}>{title}</Text>
    </Pressable>
  );
}

function SmallButton({
  title,
  theme,
  onPress,
  filled = false,
}: {
  title: string;
  theme: Palette;
  onPress: () => void;
  filled?: boolean;
}) {
  return (
    <Pressable
      onPress={onPress}
      accessibilityRole="button"
      style={({ pressed }) => [
        styles.small,
        {
          borderColor: theme.accent,
          backgroundColor: filled ? theme.accent : "transparent",
          opacity: pressed ? 0.7 : 1,
        },
      ]}
    >
      <Text
        style={{
          color: filled ? theme.accentText : theme.accent,
          fontWeight: "600",
          fontSize: 15,
          textTransform: "capitalize",
        }}
      >
        {title}
      </Text>
    </Pressable>
  );
}

function TextButton({
  title,
  theme,
  onPress,
}: {
  title: string;
  theme: Palette;
  onPress: () => void;
}) {
  return (
    <Pressable onPress={onPress} hitSlop={10} accessibilityRole="button">
      <Text style={{ color: theme.accent, fontSize: 15, fontWeight: "500" }}>{title}</Text>
    </Pressable>
  );
}

/** The short version of docs/capture-guide.md (PRD R6.2-3). */
function Tips({ theme }: { theme: Palette }) {
  const tips = [
    "Lights on, and nobody moving in the room.",
    "Walk slowly along the walls, facing into the room, all the way round. Don't spin in the middle.",
    "Turn slowly at corners; quick turns make blurry frames.",
    "About 1 to 1.5 minutes per height. Finish where you started.",
    "Hold the phone the same way for all three (landscape recommended).",
    "Avoid mirrors and filming straight into bright windows.",
  ];
  return (
    <View style={{ gap: Spacing.two }}>
      {tips.map((tip) => (
        <Text key={tip} style={{ color: theme.text, lineHeight: 21 }}>
          {"•"} {tip}
        </Text>
      ))}
    </View>
  );
}

const RULE_LEFT = 46; // room for the rule and its marks, left of the stations

const styles = StyleSheet.create({
  centre: { flex: 1, alignItems: "center", justifyContent: "center", padding: Spacing.four },
  content: { paddingHorizontal: 22, gap: Spacing.three, paddingBottom: 160 },
  title: { fontSize: 32, fontWeight: "800", letterSpacing: -0.5 },
  sub: { fontSize: 15, marginTop: -Spacing.two },
  rule: { paddingLeft: RULE_LEFT, marginTop: Spacing.two },
  ruler: {
    position: "absolute",
    left: 14,
    top: 6,
    bottom: 6,
    borderLeftWidth: 2,
    justifyContent: "space-between",
  },
  station: { paddingBottom: Spacing.five, gap: 3 },
  mark: { position: "absolute", left: 14 - RULE_LEFT, top: 10, width: 22, height: 3 },
  height: { fontSize: 19, fontWeight: "700" },
  where: { fontSize: 14, fontWeight: "400" },
  aim: { fontSize: 15, marginBottom: Spacing.one },
  state: { fontSize: 15, fontWeight: "600" },
  inline: { flexDirection: "row", alignItems: "center", gap: Spacing.three, flexWrap: "wrap" },
  actions: { flexDirection: "row", gap: Spacing.two, marginTop: 2 },
  small: { borderWidth: 1.5, borderRadius: 10, paddingVertical: 8, paddingHorizontal: 16 },
  panel: { borderRadius: 12, padding: Spacing.three, gap: Spacing.two },
  panelTitle: { fontSize: 17, fontWeight: "700" },
  recover: { flexDirection: "row", alignItems: "center", gap: Spacing.one, flexWrap: "wrap" },
  tipsToggle: { fontSize: 16, fontWeight: "600" },
  section: { fontSize: 19, fontWeight: "700" },
  note: { fontSize: 14, lineHeight: 19, marginTop: 2, marginBottom: Spacing.two },
  afterRow: {
    flexDirection: "row",
    alignItems: "center",
    gap: 14,
    paddingVertical: 14,
    borderBottomWidth: StyleSheet.hairlineWidth,
  },
  swatch: { width: 44, height: 44, borderRadius: 10, overflow: "hidden" },
  swatchAfter: { position: "absolute", top: 0, bottom: 0, left: 22, right: 0 },
  afterName: { fontSize: 17, fontWeight: "600" },
  compare: { fontSize: 15, fontWeight: "700" },
  delete: { marginTop: Spacing.five, alignSelf: "center", padding: Spacing.two },
  deleteText: { fontSize: 16, fontWeight: "600" },
  footer: { position: "absolute", left: 0, right: 0, bottom: 0, paddingHorizontal: 22, gap: 10 },
  hint: { fontSize: 14, textAlign: "center", lineHeight: 19 },
  primary: { borderRadius: 14, paddingVertical: 16, alignItems: "center" },
  primaryText: { fontSize: 17, fontWeight: "700" },
  track: { height: 4, borderRadius: 2, overflow: "hidden", marginTop: Spacing.one },
  fill: { height: 4, borderRadius: 2 },
});
