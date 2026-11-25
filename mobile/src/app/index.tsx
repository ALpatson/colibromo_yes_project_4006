import { router, Stack, useFocusEffect } from "expo-router";
import { useCallback, useState } from "react";
import { FlatList, Pressable, RefreshControl, StyleSheet, Text, View } from "react-native";

import { api, type SceneSummary, statusLabel } from "@/api";
import { Spacing, type Palette } from "@/constants/theme";
import { useTheme } from "@/hooks/use-theme";
import { loadServer } from "@/settings";

/** Home (PRD R6.2-1): the rooms on the laptop and their status. */
export default function RoomsScreen() {
  const theme = useTheme();
  const [scenes, setScenes] = useState<SceneSummary[]>([]);
  const [error, setError] = useState<string | null>(null);
  const [needsServer, setNeedsServer] = useState(false);
  const [refreshing, setRefreshing] = useState(false);

  const refresh = useCallback(async () => {
    setRefreshing(true);
    try {
      const server = await loadServer();
      setNeedsServer(!server);
      if (!server) return;
      setScenes(await api.scenes(server));
      setError(null);
    } catch (err) {
      setError(String(err instanceof Error ? err.message : err));
    } finally {
      setRefreshing(false);
    }
  }, []);

  // Also after coming back from the settings or the viewer.
  useFocusEffect(
    useCallback(() => {
      refresh();
    }, [refresh]),
  );

  return (
    <View style={{ flex: 1, backgroundColor: theme.background }}>
      <Stack.Screen
        options={{
          headerLeft: () => (
            <Pressable onPress={() => router.push("/settings")} hitSlop={12}>
              <Text style={{ color: theme.accent, fontSize: 17 }}>Laptop</Text>
            </Pressable>
          ),
          headerRight: () =>
            needsServer ? undefined : (
              <Pressable onPress={() => router.push("/new")} hitSlop={12}>
                <Text style={{ color: theme.accent, fontSize: 17, fontWeight: "600" }}>
                  + New room
                </Text>
              </Pressable>
            ),
        }}
      />
      <FlatList
        data={scenes}
        keyExtractor={(s) => s.id}
        contentContainerStyle={styles.list}
        refreshControl={<RefreshControl refreshing={refreshing} onRefresh={refresh} />}
        ListHeaderComponent={
          error ? <Text style={[styles.error, { color: theme.danger }]}>{error}</Text> : undefined
        }
        ListEmptyComponent={
          refreshing ? undefined : (
            <Empty theme={theme} needsServer={needsServer} hasError={!!error} />
          )
        }
        renderItem={({ item }) => <SceneRow scene={item} theme={theme} />}
      />
    </View>
  );
}

function SceneRow({ scene, theme }: { scene: SceneSummary; theme: Palette }) {
  const colour =
    scene.status === "succeeded"
      ? theme.accent
      : scene.status === "failed"
        ? theme.danger
        : scene.status === "running"
          ? theme.warning
          : theme.textSecondary;
  return (
    <Pressable
      onPress={() => router.push({ pathname: "/scene/[id]", params: { id: scene.id } })}
      style={({ pressed }) => [
        styles.row,
        { backgroundColor: theme.backgroundElement, opacity: pressed ? 0.7 : 1 },
      ]}
    >
      <View style={{ flex: 1, gap: 2 }}>
        <Text style={[styles.name, { color: theme.text }]}>{scene.name.replace(/_/g, " ")}</Text>
        <Text style={{ color: theme.textSecondary }}>
          {scene.videos} video{scene.videos === 1 ? "" : "s"}
        </Text>
      </View>
      <Text style={{ color: colour, fontWeight: "600" }}>{statusLabel[scene.status]}</Text>
      <Text style={[styles.chevron, { color: theme.textSecondary }]}>›</Text>
    </Pressable>
  );
}

function Empty({
  theme,
  needsServer,
  hasError,
}: {
  theme: Palette;
  needsServer: boolean;
  hasError: boolean;
}) {
  if (hasError) return null;
  return (
    <View style={styles.empty}>
      <Text style={[styles.emptyText, { color: theme.textSecondary }]}>
        {needsServer
          ? "Connect to the laptop that runs the pipeline to see its rooms."
          : "No rooms on the laptop yet. Tap + New room to scan one."}
      </Text>
      {needsServer && (
        <Pressable
          style={[styles.button, { backgroundColor: theme.accent }]}
          onPress={() => router.push("/settings")}
        >
          <Text style={[styles.buttonText, { color: theme.accentText }]}>Connect</Text>
        </Pressable>
      )}
    </View>
  );
}

const styles = StyleSheet.create({
  list: { padding: Spacing.three, gap: Spacing.two, flexGrow: 1 },
  row: {
    flexDirection: "row",
    alignItems: "center",
    gap: Spacing.three,
    padding: Spacing.three,
    borderRadius: 12,
  },
  name: { fontSize: 17, fontWeight: "600" },
  chevron: { fontSize: 24, marginLeft: -Spacing.two },
  error: { marginBottom: Spacing.two, fontSize: 15 },
  empty: { flex: 1, alignItems: "center", justifyContent: "center", gap: Spacing.three },
  emptyText: { fontSize: 16, textAlign: "center", paddingHorizontal: Spacing.four },
  button: { borderRadius: 10, paddingVertical: 12, paddingHorizontal: Spacing.five },
  buttonText: { fontSize: 17, fontWeight: "600" },
});
