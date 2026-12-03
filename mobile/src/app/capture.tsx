import { CameraView, useCameraPermissions, useMicrophonePermissions } from "expo-camera";
import { router, useLocalSearchParams } from "expo-router";
import { Gyroscope } from "expo-sensors";
import { StatusBar } from "expo-status-bar";
import { useEffect, useRef, useState } from "react";
import { Platform, Pressable, StyleSheet, Text, View } from "react-native";
import { useSafeAreaInsets } from "react-native-safe-area-context";

import { type Label, TOP_DOWN } from "@/api";
import { keepFilmed } from "@/pending";
import { Spacing } from "@/constants/theme";

const HINTS: Record<Label, string> = {
  bottom: "Knee to hip height, aim level or slightly up",
  middle: "Chest or eye height, aim level",
  up: "Arms raised above your head, aim slightly down",
};

const MAX_SECONDS = 120; // longest video per height
const clock = (s: number) => `${Math.floor(s / 60)}:${String(s % 60).padStart(2, "0")}`;

// Turning faster than this blurs frames and leaves too little overlap between them.
// shortcut: 1 rad/s (about 57 degrees a second) is a first guess; tune it on real rooms.
const TOO_FAST_RAD_S = 1.0;

/** Capture (PRD R6.2-4): film one height of the room. */
export default function CaptureScreen() {
  const { id, label } = useLocalSearchParams<{ id: string; label: Label }>();
  const insets = useSafeAreaInsets();
  const camera = useRef<CameraView>(null);
  const [cameraPerm, requestCamera] = useCameraPermissions();
  const [micPerm, requestMic] = useMicrophonePermissions();
  const [ready, setReady] = useState(false);
  const [recording, setRecording] = useState(false);
  const [seconds, setSeconds] = useState(0);
  const [error, setError] = useState<string | null>(null);
  const [tooFast, setTooFast] = useState(false);

  useEffect(() => {
    if (!recording) return;
    const start = Date.now();
    const timer = setInterval(() => setSeconds(Math.floor((Date.now() - start) / 1000)), 500);
    return () => clearInterval(timer);
  }, [recording]);

  // While filming: warn when the phone turns too fast (no gyroscope: no warning).
  useEffect(() => {
    if (!recording) return;
    let speed = 0;
    Gyroscope.setUpdateInterval(100);
    const subscription = Gyroscope.addListener(({ x, y, z }) => {
      speed = 0.7 * speed + 0.3 * Math.hypot(x, y, z); // smoothed, so hand shake doesn't count
      setTooFast(speed > TOO_FAST_RAD_S);
    });
    return () => {
      subscription.remove();
      setTooFast(false);
    };
  }, [recording]);

  if (!cameraPerm || !micPerm) return <View style={styles.root} />;
  if (!cameraPerm.granted || !micPerm.granted) {
    return (
      <View style={[styles.root, styles.centre]}>
        <Text style={styles.text}>The app needs the camera and microphone to film the room.</Text>
        <Pressable
          style={styles.permButton}
          onPress={async () => {
            await requestCamera();
            await requestMic();
          }}
        >
          <Text style={styles.permText}>Allow</Text>
        </Pressable>
        <Pressable onPress={() => router.back()}>
          <Text style={styles.text}>Cancel</Text>
        </Pressable>
      </View>
    );
  }

  async function toggle() {
    if (!camera.current) return;
    if (recording) {
      camera.current.stopRecording();
      return;
    }
    setError(null);
    setSeconds(0);
    setRecording(true);
    try {
      // H.264 on iOS: HEVC makes frame extraction several times slower (capture guide).
      // At most 2 minutes per height: the recording stops by itself (team choice).
      const video = await camera.current.recordAsync({
        maxDuration: MAX_SECONDS,
        ...(Platform.OS === "ios" ? { codec: "avc1" as const } : {}),
      });
      if (video?.uri) {
        await keepFilmed(id, video.uri, label);
        router.back();
      }
    } catch (err) {
      setError(String(err instanceof Error ? err.message : err));
    } finally {
      setRecording(false);
    }
  }

  return (
    <View style={styles.root}>
      <StatusBar hidden />
      <CameraView
        ref={camera}
        style={StyleSheet.absoluteFill}
        facing="back"
        mode="video"
        videoQuality="1080p"
        onCameraReady={() => setReady(true)}
      />
      <View style={[styles.top, { paddingTop: insets.top + Spacing.two }]}>
        <View style={styles.where}>
          <View style={styles.miniRule}>
            {TOP_DOWN.map((l) => (
              <View key={l} style={l === label ? styles.miniOn : styles.miniTick} />
            ))}
          </View>
          <View style={{ flex: 1 }}>
            <Text style={styles.title}>{label}</Text>
            <Text style={styles.hintText}>{HINTS[label]}</Text>
          </View>
        </View>
        {!recording && (
          <Text style={styles.small}>
            Hold the phone the same way for all three videos (landscape recommended). Walk slowly
            along the walls facing into the room, all the way round.
          </Text>
        )}
      </View>
      {tooFast && (
        <View style={styles.tooFast} pointerEvents="none">
          <Text style={styles.tooFastText}>Too fast: turn slower</Text>
        </View>
      )}
      <View style={[styles.bottom, { paddingBottom: insets.bottom + Spacing.three }]}>
        {recording ? (
          <Text style={styles.timer}>
            {clock(seconds)}
            {seconds > 0 && seconds < 60 ? "  · keep going, up to 2 min" : ""}
            {seconds >= 60 && seconds < MAX_SECONDS - 15
              ? "  · stop when you're back at the start"
              : ""}
            {seconds >= MAX_SECONDS - 15 ? `  · stops by itself at ${clock(MAX_SECONDS)}` : ""}
          </Text>
        ) : (
          <Text style={styles.small}>
            Up to 2 minutes (it stops by itself). Move slowly, turn slowly.
          </Text>
        )}
        {error && <Text style={styles.error}>{error}</Text>}
        <View style={styles.controls}>
          <Pressable onPress={() => router.back()} disabled={recording} hitSlop={12}>
            <Text style={[styles.text, { opacity: recording ? 0.3 : 1 }]}>Cancel</Text>
          </Pressable>
          <Pressable
            onPress={toggle}
            disabled={!ready}
            style={[styles.record, { opacity: ready ? 1 : 0.4 }]}
          >
            <View style={recording ? styles.stopIcon : styles.recordIcon} />
          </Pressable>
          <View style={{ width: 60 }} />
        </View>
      </View>
    </View>
  );
}

const styles = StyleSheet.create({
  root: { flex: 1, backgroundColor: "#000" },
  centre: { alignItems: "center", justifyContent: "center", gap: Spacing.four, padding: 32 },
  top: {
    position: "absolute",
    top: 0,
    left: 0,
    right: 0,
    paddingHorizontal: Spacing.three,
    paddingBottom: Spacing.three,
    gap: Spacing.one,
    backgroundColor: "rgba(0,0,0,0.45)",
  },
  bottom: {
    position: "absolute",
    bottom: 0,
    left: 0,
    right: 0,
    alignItems: "center",
    gap: Spacing.two,
    paddingTop: Spacing.three,
    backgroundColor: "rgba(0,0,0,0.45)",
  },
  title: { color: "#fff", fontSize: 20, fontWeight: "700", textTransform: "capitalize" },
  where: { flexDirection: "row", alignItems: "center", gap: Spacing.three },
  miniRule: {
    height: 64,
    borderLeftWidth: 2,
    borderColor: "#fff",
    justifyContent: "space-between",
    paddingVertical: 2,
  },
  miniTick: { width: 12, height: 3, backgroundColor: "rgba(255,255,255,0.55)" },
  miniOn: { width: 18, height: 5, backgroundColor: "#C8935A" }, // oak: the height being filmed
  hintText: { color: "#fff", fontSize: 15 },
  text: { color: "#fff", fontSize: 16, textAlign: "center" },
  small: { color: "#ddd", fontSize: 14, textAlign: "center", paddingHorizontal: Spacing.three },
  timer: { color: "#fff", fontSize: 18, fontVariant: ["tabular-nums"] },
  error: { color: "#FF8A80", fontSize: 14, textAlign: "center" },
  tooFast: {
    position: "absolute",
    top: "42%",
    alignSelf: "center",
    backgroundColor: "rgba(229,57,53,0.9)",
    borderRadius: 12,
    paddingVertical: 12,
    paddingHorizontal: 24,
  },
  tooFastText: { color: "#fff", fontSize: 22, fontWeight: "700" },
  controls: {
    flexDirection: "row",
    alignItems: "center",
    justifyContent: "space-between",
    alignSelf: "stretch",
    paddingHorizontal: Spacing.five,
  },
  record: {
    width: 76,
    height: 76,
    borderRadius: 38,
    borderWidth: 4,
    borderColor: "#fff",
    alignItems: "center",
    justifyContent: "center",
  },
  recordIcon: { width: 58, height: 58, borderRadius: 29, backgroundColor: "#E53935" },
  stopIcon: { width: 28, height: 28, borderRadius: 4, backgroundColor: "#E53935" },
  permButton: {
    backgroundColor: "#fff",
    borderRadius: 10,
    paddingVertical: 12,
    paddingHorizontal: 32,
  },
  permText: { color: "#000", fontSize: 17, fontWeight: "600" },
});
