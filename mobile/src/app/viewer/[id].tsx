import { router, useLocalSearchParams } from "expo-router";
import { StatusBar } from "expo-status-bar";
import { useEffect, useState } from "react";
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

const mb = (n: number) => (n / 1024 / 1024).toFixed(0);

/** The 3D room (PRD R6.2-7): the web viewer full screen in a WebView. */
export default function ViewerScreen() {
  const { id } = useLocalSearchParams<{ id: string }>();
  const insets = useSafeAreaInsets();
  const [url, setUrl] = useState<string | null>(null);
  const [status, setStatus] = useState("Preparing the room on the laptop…");
  const [error, setError] = useState<string | null>(null);
  const [loaded, setLoaded] = useState(false);

  useEffect(() => {
    (async () => {
      try {
        const server = await loadServer();
        if (!server) throw new Error("Not connected to the laptop.");
        const variant = await api.variant(server, id);
        setStatus(`Downloading the room (${mb(variant.size_bytes)} MB)…`);
        setUrl(variant.viewer_url);
      } catch (err) {
        setError(String(err instanceof Error ? err.message : err));
      }
    })();
  }, [id]);

  function onMessage(event: WebViewMessageEvent) {
    let message: ViewerEvent;
    try {
      message = JSON.parse(event.nativeEvent.data);
    } catch {
      return;
    }
    if (message.type === "loaded") setLoaded(true);
    else if (message.type === "error") setError(message.message);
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
              <ActivityIndicator color={Colors.light.accent} size="large" />
              <Text style={styles.status}>{status}</Text>
            </>
          )}
        </View>
      )}
      <Pressable
        onPress={() => router.back()}
        hitSlop={12}
        style={[styles.back, { top: insets.top + Spacing.two, left: insets.left + Spacing.three }]}
      >
        <Text style={styles.backText}>‹ Rooms</Text>
      </Pressable>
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
    backgroundColor: Colors.light.background, // light while loading; the 3D room is dark
  },
  status: { color: Colors.light.text, fontSize: 16, textAlign: "center" },
  error: { color: Colors.light.danger, fontSize: 16, textAlign: "center", lineHeight: 22 },
  back: {
    position: "absolute",
    paddingHorizontal: 12,
    paddingVertical: 6,
    borderRadius: 16,
    backgroundColor: "rgba(0,0,0,0.5)",
  },
  backText: { color: "#fff", fontSize: 16, fontWeight: "600" },
});
