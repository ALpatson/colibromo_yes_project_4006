import { router, useLocalSearchParams } from "expo-router";
import { StatusBar } from "expo-status-bar";
import { useEffect, useRef, useState } from "react";
import { ActivityIndicator, Pressable, StyleSheet, Text, View } from "react-native";
import { useSafeAreaInsets } from "react-native-safe-area-context";
import { WebView, type WebViewMessageEvent } from "react-native-webview";

import { api } from "@/api";
import { Colors, Spacing } from "@/constants/theme";
import { loadServer } from "@/settings";

/** Messages from the web viewer (viewer/src/embed.ts, docs/viewer.md). */
type ViewerEvent =
  | { type: "progress"; stage: "download" | "decode"; loaded: number; total: number }
  | { type: "loaded" }
  | { type: "error"; message: string };

type Version = "before" | "after";

const mb = (n: number) => (n / 1024 / 1024).toFixed(0);
const palette = Colors.light;

/**
 * The 3D room (PRD R6.2-7): the web viewer full screen in a WebView. With
 * `after` (one of the room's renovated versions), both are loaded in the same
 * place and a Before / After switch flips between them where you stand.
 */
export default function ViewerScreen() {
  const { id, after, name } = useLocalSearchParams<{ id: string; after?: string; name?: string }>();
  const insets = useSafeAreaInsets();
  // <object>: react-native-webview's default type parameter (undefined) would make its props `never`.
  const web = useRef<WebView<object>>(null);
  const [url, setUrl] = useState<string | null>(null);
  const [status, setStatus] = useState("Preparing the room on the laptop…");
  const [error, setError] = useState<string | null>(null);
  const [loaded, setLoaded] = useState(false);
  const [version, setVersion] = useState<Version>("before");

  useEffect(() => {
    (async () => {
      try {
        const server = await loadServer();
        if (!server) throw new Error("Not connected to the laptop.");
        const variant = await api.variant(server, id, after);
        setStatus(`Downloading the room (${mb(variant.size_bytes)} MB)…`);
        setUrl(variant.viewer_url);
      } catch (err) {
        setError(String(err instanceof Error ? err.message : err));
      }
    })();
  }, [id, after]);

  /** Show the room before or after in the viewer (it keeps where you stand). */
  function show(next: Version) {
    setVersion(next);
    web.current?.injectJavaScript(
      `window.roomViewer && window.roomViewer.setVersion("${next}"); true;`,
    );
  }

  function onMessage(event: WebViewMessageEvent) {
    let message: ViewerEvent;
    try {
      message = JSON.parse(event.nativeEvent.data);
    } catch {
      return;
    }
    if (message.type === "loaded") {
      setLoaded(true);
      if (after) show(version); // the viewer opens on "after"; start where the switch says
    } else if (message.type === "error") setError(message.message);
    else if (message.stage === "decode") setStatus("Preparing the 3D view…");
    else if (message.total > 0)
      setStatus(
        `Downloading ${mb(message.loaded)} / ${mb(message.total)} MB (${Math.round((message.loaded / message.total) * 100)}%)`,
      );
  }

  return (
    <View style={styles.root}>
      <StatusBar hidden={loaded} style="dark" />
      {url && (
        <WebView
          ref={web}
          source={{ uri: url }}
          style={styles.web}
          onMessage={onMessage}
          onError={(e) =>
            setError(
              `The viewer did not open (${e.nativeEvent.description}). Is npm run dev running in viewer/ on the laptop?`,
            )
          }
          originWhitelist={["*"]}
          allowsInlineMediaPlayback
          setSupportMultipleWindows={false}
          overScrollMode="never"
          bounces={false}
        />
      )}
      {!loaded && (
        <View style={styles.overlay}>
          {error ? (
            <Text style={styles.error}>{error}</Text>
          ) : (
            <>
              <ActivityIndicator color={palette.accent} size="large" />
              <Text style={styles.status}>{status}</Text>
            </>
          )}
        </View>
      )}

      <View
        style={[
          styles.topBar,
          { top: insets.top + Spacing.two, left: insets.left + Spacing.three },
        ]}
        pointerEvents="box-none"
      >
        <Pressable onPress={() => router.back()} hitSlop={12} style={styles.pill}>
          <Text style={styles.pillText}>‹ Back</Text>
        </Pressable>
        {after && name && (
          <View style={[styles.pill, styles.name]}>
            <Text style={styles.pillText} numberOfLines={1}>
              {name[0].toUpperCase() + name.slice(1)}
            </Text>
          </View>
        )}
      </View>

      {after && loaded && (
        <View style={[styles.switch, { top: insets.top + 64 }]} accessibilityRole="tablist">
          {(["before", "after"] as const).map((v) => (
            <Pressable
              key={v}
              onPress={() => show(v)}
              accessibilityRole="tab"
              accessibilityState={{ selected: version === v }}
              style={[styles.option, version === v && { backgroundColor: palette.accent }]}
            >
              <Text style={[styles.optionText, { color: version === v ? "#fff" : palette.text }]}>
                {v === "before" ? "Before" : "After"}
              </Text>
            </Pressable>
          ))}
        </View>
      )}
    </View>
  );
}

const styles = StyleSheet.create({
  root: { flex: 1, backgroundColor: "#000" },
  web: { flex: 1, backgroundColor: "#000" },
  overlay: {
    position: "absolute",
    top: 0,
    right: 0,
    bottom: 0,
    left: 0,
    alignItems: "center",
    justifyContent: "center",
    gap: Spacing.three,
    padding: Spacing.four,
    backgroundColor: palette.background, // light while loading; the 3D room is dark
  },
  status: { color: palette.text, fontSize: 16, textAlign: "center" },
  error: { color: palette.danger, fontSize: 16, textAlign: "center", lineHeight: 22 },
  topBar: { position: "absolute", right: Spacing.three, flexDirection: "row", gap: Spacing.two },
  pill: {
    paddingHorizontal: 14,
    paddingVertical: 8,
    borderRadius: 18,
    backgroundColor: "rgba(255,255,255,0.92)",
  },
  name: { flexShrink: 1, marginLeft: "auto" },
  pillText: { color: palette.text, fontSize: 15, fontWeight: "600" },
  switch: {
    position: "absolute",
    alignSelf: "center",
    flexDirection: "row",
    gap: 4,
    padding: 4,
    borderRadius: 14,
    backgroundColor: "rgba(255,255,255,0.92)",
  },
  option: { paddingVertical: 11, paddingHorizontal: 26, borderRadius: 11 },
  optionText: { fontSize: 16, fontWeight: "700" },
});
