import * as ImagePicker from "expo-image-picker";
import { router, Stack, useFocusEffect, useLocalSearchParams } from "expo-router";
import { useCallback, useEffect, useState } from "react";
import {
  ActivityIndicator,
  Alert,
  Image,
  Pressable,
  ScrollView,
  StyleSheet,
  Text,
  View,
} from "react-native";
import { useSafeAreaInsets } from "react-native-safe-area-context";

import {
  type After,
  api,
  type Job,
  type Label,
  pictures,
  type Renovation,
  type SceneDetail,
  statusLabel,
  TOP_DOWN,
} from "@/api";
import { MiniHeights } from "@/components/mini-heights";
import {
  type FilmedVideo,
  findUnassigned,
  forgetUploaded,
  loadPending,
  savePending,
} from "@/pending";
import { Spacing, type Palette } from "@/constants/theme";
import { useTheme } from "@/hooks/use-theme";
import { loadServer, type Server } from "@/settings";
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
  const [showVideos, setShowVideos] = useState(false);
  const [server, setServer] = useState<Server | null>(null); // for the pictures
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
      setServer(server);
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

  // Follow the processing (R6.2-6) or a renovation every 3 s; this also resumes
  // when the app comes back.
  const running = scene?.job.status === "running";
  const renovating = !!scene?.renovation?.task;
  useEffect(() => {
    if (!running && !renovating) return;
    const timer = setInterval(refresh, 3000);
    return () => clearInterval(timer);
  }, [running, renovating, refresh]);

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

  const openRenovate = () => router.push({ pathname: "/renovate/[id]", params: { id } });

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
  const filmed = TOP_DOWN.filter((l) => !missing.includes(l));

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
        {ready ? (
          <>
            <View style={styles.titleRow}>
              <Text style={[styles.title, { color: theme.text, flexShrink: 1 }]}>
                {scene.name.replace(/_/g, " ")}
              </Text>
              <Text style={[styles.readyChip, { color: theme.success }]}>Ready</Text>
            </View>

            <Pressable
              onPress={() => router.push({ pathname: "/viewer/[id]", params: { id } })}
              accessibilityRole="button"
              accessibilityLabel="Walk through the room in 3D"
              style={[styles.hero, { backgroundColor: theme.backgroundElement }]}
            >
              {server && scene.thumbnail && (
                <Image source={pictures.thumbnail(server, id)} style={StyleSheet.absoluteFill} />
              )}
              <View style={styles.heroShade} />
              <View style={styles.heroBar}>
                <Text style={styles.heroText}>The room in 3D</Text>
                <Text style={[styles.heroButton, { color: theme.accent }]}>Walk through</Text>
              </View>
            </Pressable>

            <View style={styles.sectionRow}>
              <Text style={[styles.section, { color: theme.text }]}>Renovations</Text>
              {!renovating && (
                <Pressable
                  onPress={openRenovate}
                  accessibilityRole="button"
                  style={({ pressed }) => [
                    styles.renovateButton,
                    { backgroundColor: theme.accent, opacity: pressed ? 0.85 : 1 },
                  ]}
                >
                  <Text style={{ color: theme.accentText, fontWeight: "700", fontSize: 15 }}>
                    ✦ Renovate
                  </Text>
                </Pressable>
              )}
            </View>
            {scene.renovation && (
              <RenovationProgress
                renovation={scene.renovation}
                sceneId={id}
                server={server}
                theme={theme}
                onOpen={openRenovate}
              />
            )}
            {scene.afters.map((after) => (
              <AfterCard key={after.id} after={after} sceneId={id} server={server} theme={theme} />
            ))}
            {!scene.afters.length && !inProgress(scene.renovation) && (
              <Pressable onPress={openRenovate} accessibilityRole="button">
                <Text
                  style={[styles.empty, { color: theme.textSecondary, borderColor: theme.border }]}
                >
                  No renovation yet. Tap Renovate, pick a style or describe your ideas, and see the
                  room renovated in 3D.
                </Text>
              </Pressable>
            )}

            <Pressable
              onPress={() => setShowVideos((s) => !s)}
              accessibilityRole="button"
              style={[styles.videosRow, { borderColor: theme.border }]}
            >
              <MiniHeights filmed={filmed} theme={theme} />
              <Text style={{ color: theme.textSecondary, fontSize: 15, flex: 1 }}>
                {filmed.length === 3
                  ? "All three heights filmed"
                  : `${filmed.length} of 3 heights filmed`}
              </Text>
              <Text style={{ color: theme.textSecondary, fontSize: 20 }}>
                {showVideos ? "⌄" : "›"}
              </Text>
            </Pressable>
          </>
        ) : (
          <>
            <Text style={[styles.title, { color: theme.text }]}>
              {scene.name.replace(/_/g, " ")}
            </Text>
            <Text style={[styles.sub, { color: theme.textSecondary }]}>
              Film slowly, all the way round, once at each height.
            </Text>
            <JobPanel job={scene.job} theme={theme} />
          </>
        )}

        {(!ready || showVideos) && (
          <>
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

            <Pressable onPress={() => setShowTips((s) => !s)} accessibilityRole="button">
              <Text style={[styles.tipsToggle, { color: theme.accent }]}>
                {showTips ? "Hide filming tips" : "Filming tips"}
              </Text>
            </Pressable>
            {showTips && <Tips theme={theme} />}
          </>
        )}

        {error && <Text style={{ color: theme.danger, lineHeight: 21 }}>{error}</Text>}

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

      {/* A ready room needs no bottom button: "Walk through" is on its picture. */}
      {!ready && (
        <View
          style={[
            styles.footer,
            { paddingBottom: insets.bottom + Spacing.three, backgroundColor: theme.background },
          ]}
        >
          {hint && <Text style={[styles.hint, { color: theme.textSecondary }]}>{hint}</Text>}
          {(local.length > 0 || canStart || !!upload) && (
            <Primary
              title={local.length || upload ? "Send to the laptop" : "Start processing"}
              theme={theme}
              disabled={!canStart}
              onPress={uploadAndStart}
            />
          )}
        </View>
      )}
    </View>
  );
}

/** A renovation as a card: one view half before, half after, and Compare in 3D. */
function AfterCard({
  after,
  sceneId,
  server,
  theme,
}: {
  after: After;
  sceneId: string;
  server: Server | null;
  theme: Palette;
}) {
  const compare = () =>
    router.push({
      pathname: "/viewer/[id]",
      params: { id: sceneId, after: after.id, name: after.name },
    });
  return (
    <View style={[styles.card, { backgroundColor: theme.field, borderColor: theme.border }]}>
      <Pressable onPress={compare} accessibilityLabel={`Compare ${after.name} in 3D`}>
        <View style={[styles.split, { backgroundColor: theme.backgroundElement }]}>
          {server && after.preview && (
            <Image
              source={pictures.after(server, sceneId, after.id)}
              style={StyleSheet.absoluteFill}
            />
          )}
          <View style={styles.splitLine} />
          <Text style={[styles.tag, styles.tagBefore]}>Before</Text>
          <Text style={[styles.tag, styles.tagAfter, { backgroundColor: theme.accent }]}>
            After
          </Text>
        </View>
      </Pressable>
      <View style={styles.cardBody}>
        <Text style={[styles.afterName, { color: theme.text }]}>
          {after.name[0].toUpperCase() + after.name.slice(1)}
        </Text>
        <Text style={{ color: theme.textSecondary, fontSize: 14, marginBottom: Spacing.three }}>
          {after.kind === "renovation" ? "Renovation" : "3D edit"}
        </Text>
        <Primary title="Compare in 3D" theme={theme} onPress={compare} />
      </View>
    </View>
  );
}

/** A renovation that is not a 3D room yet (or failed): shown above the finished ones. */
const inProgress = (r: Renovation | null) =>
  !!r &&
  (!!r.task ||
    r.state === "previewing" ||
    r.state === "preview" ||
    r.state === "renovating" ||
    r.state === "failed" ||
    (r.state === "renovated" && r.training?.status !== "succeeded"));

/** Where the room's renovation is: preview to review, views, then the 3D room. */
function RenovationProgress({
  renovation: r,
  sceneId,
  server,
  theme,
  onOpen,
}: {
  renovation: Renovation;
  sceneId: string;
  server: Server | null;
  theme: Palette;
  onOpen: () => void;
}) {
  if (!inProgress(r)) return null;
  const brush = r.training?.brush;
  let title: string;
  let detail: string;
  let value: number | null = null;
  if (r.state === "failed") {
    title = "The renovation did not work";
    detail = r.error ?? "";
  } else if (r.state === "previewing" || r.task === "preview") {
    title = "Renovating one view…";
    detail = "About 30 seconds.";
  } else if (r.state === "preview") {
    title = "Your preview is ready";
    detail = "Check it, then renovate the whole room.";
  } else if (r.state === "renovating") {
    title = `Renovating the views: ${r.done} of ${r.total ?? r.frame_count}`;
    detail = "Each view of the room, like the preview. You can close the app.";
    value = r.total ? r.done / r.total : 0;
  } else {
    title = "Building the renovated 3D room";
    detail = brush?.total
      ? `Step ${brush.step.toLocaleString()} of ${brush.total.toLocaleString()}. You can close the app.`
      : "Starting… You can close the app.";
    value = brush?.total ? brush.step / brush.total : 0;
  }
  const tappable = r.state === "preview" || r.state === "failed";
  return (
    <Pressable
      onPress={tappable ? onOpen : undefined}
      disabled={!tappable}
      accessibilityRole={tappable ? "button" : undefined}
      style={[styles.card, { backgroundColor: theme.field, borderColor: theme.border }]}
    >
      {r.state === "preview" && server && r.preview_ready && (
        <View style={[styles.split, { backgroundColor: theme.backgroundElement }]}>
          <Image
            source={pictures.renovationPreview(server, sceneId, r.preview_at ?? "")}
            style={StyleSheet.absoluteFill}
          />
          <View style={styles.splitLine} />
        </View>
      )}
      <View style={styles.cardBody}>
        {r.name && (
          <Text style={{ color: theme.textSecondary, fontSize: 14, marginBottom: 2 }}>
            {r.name}
          </Text>
        )}
        <Text
          style={[styles.afterName, { color: r.state === "failed" ? theme.danger : theme.text }]}
        >
          {title}
        </Text>
        <Text style={{ color: theme.textSecondary, fontSize: 14, marginTop: 2 }}>{detail}</Text>
        {value !== null && <Bar value={value} theme={theme} />}
        {tappable && (
          <View style={{ marginTop: Spacing.three }}>
            <Primary
              title={r.state === "preview" ? "Review the preview" : "Try again"}
              theme={theme}
              onPress={onOpen}
            />
          </View>
        )}
      </View>
    </Pressable>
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
    "Up to 2 minutes per height (the app stops at 2:00). Finish where you started.",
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
  titleRow: { flexDirection: "row", alignItems: "center", gap: 10 },
  readyChip: {
    fontSize: 13,
    fontWeight: "700",
    backgroundColor: "#E2F1E8",
    paddingHorizontal: 10,
    paddingVertical: 4,
    borderRadius: 12,
    overflow: "hidden",
  },
  hero: { height: 200, borderRadius: 18, overflow: "hidden", justifyContent: "flex-end" },
  heroShade: { ...StyleSheet.absoluteFill, backgroundColor: "rgba(0,0,0,0.25)" },
  heroBar: {
    flexDirection: "row",
    alignItems: "center",
    justifyContent: "space-between",
    padding: 14,
  },
  heroText: { color: "#fff", fontSize: 18, fontWeight: "700" },
  heroButton: {
    backgroundColor: "#fff",
    fontSize: 15,
    fontWeight: "700",
    paddingHorizontal: 14,
    paddingVertical: 10,
    borderRadius: 12,
    overflow: "hidden",
  },
  section: { fontSize: 21, fontWeight: "700" },
  sectionRow: {
    flexDirection: "row",
    alignItems: "center",
    justifyContent: "space-between",
    marginTop: Spacing.three,
  },
  renovateButton: { paddingHorizontal: 16, paddingVertical: 10, borderRadius: 12 },
  empty: {
    fontSize: 15,
    lineHeight: 21,
    textAlign: "center",
    padding: 18,
    borderWidth: 1.5,
    borderStyle: "dashed",
    borderRadius: 18,
  },
  card: { borderRadius: 18, overflow: "hidden", borderWidth: StyleSheet.hairlineWidth },
  split: { height: 190 },
  splitLine: {
    position: "absolute",
    top: 0,
    bottom: 0,
    left: "50%",
    width: 3,
    marginLeft: -1.5,
    backgroundColor: "#fff",
  },
  tag: {
    position: "absolute",
    top: 10,
    color: "#fff",
    fontSize: 12,
    fontWeight: "700",
    paddingHorizontal: 9,
    paddingVertical: 4,
    borderRadius: 9,
    overflow: "hidden",
  },
  tagBefore: { left: 10, backgroundColor: "rgba(35,38,43,0.75)" },
  tagAfter: { right: 10 },
  cardBody: { padding: Spacing.three },
  afterName: { fontSize: 17, fontWeight: "700" },
  videosRow: {
    flexDirection: "row",
    alignItems: "center",
    gap: 12,
    paddingVertical: 14,
    marginTop: Spacing.three,
    borderTopWidth: StyleSheet.hairlineWidth,
    borderBottomWidth: StyleSheet.hairlineWidth,
  },
  delete: { marginTop: Spacing.five, alignSelf: "center", padding: Spacing.two },
  deleteText: { fontSize: 16, fontWeight: "600" },
  footer: { position: "absolute", left: 0, right: 0, bottom: 0, paddingHorizontal: 22, gap: 10 },
  hint: { fontSize: 14, textAlign: "center", lineHeight: 19 },
  primary: { borderRadius: 14, paddingVertical: 16, alignItems: "center" },
  primaryText: { fontSize: 17, fontWeight: "700" },
  track: { height: 4, borderRadius: 2, overflow: "hidden", marginTop: Spacing.one },
  fill: { height: 4, borderRadius: 2 },
});
