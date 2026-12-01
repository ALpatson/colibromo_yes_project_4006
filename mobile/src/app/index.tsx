import { router, useFocusEffect } from "expo-router";
import { useCallback, useState } from "react";
import { FlatList, Image, Pressable, RefreshControl, StyleSheet, Text, View } from "react-native";
import { useSafeAreaInsets } from "react-native-safe-area-context";

import { api, type Label, pictures, type SceneSummary } from "@/api";
import { MiniHeights } from "@/components/mini-heights";
import { Spacing, type Palette } from "@/constants/theme";
import { useTheme } from "@/hooks/use-theme";
import { loadPending } from "@/pending";
import { loadServer, type Server } from "@/settings";

type Row = SceneSummary & { filmed: Label[] };

/** Home (PRD R6.2-1): the rooms on the laptop, each with its three heights and status. */
export default function RoomsScreen() {
  const theme = useTheme();
  const insets = useSafeAreaInsets();
  const [rooms, setRooms] = useState<Row[]>([]);
  const [error, setError] = useState<string | null>(null);
  const [needsServer, setNeedsServer] = useState(false);
  const [refreshing, setRefreshing] = useState(false);
  const [server, setServer] = useState<Server | null>(null); // for the room pictures

  const refresh = useCallback(async () => {
    setRefreshing(true);
    try {
      const server = await loadServer();
      setNeedsServer(!server);
      setServer(server);
      if (!server) return;
      const scenes = await api.scenes(server);
      // A height counts as filmed when it is on the laptop or waiting on this phone.
      const waiting = await Promise.all(scenes.map((s) => loadPending(s.id)));
      setRooms(
        scenes.map((s, i) => ({
          ...s,
          filmed: [...new Set([...s.heights, ...waiting[i].map((v) => v.label)])],
        })),
      );
      setError(null);
    } catch (err) {
      setError(String(err instanceof Error ? err.message : err));
    } finally {
      setRefreshing(false);
    }
  }, []);

  // Also after coming back from the settings, a room or the viewer.
  useFocusEffect(
    useCallback(() => {
      refresh();
    }, [refresh]),
  );

  const connected = !needsServer && !error;
  return (
    <View style={{ flex: 1, backgroundColor: theme.background, paddingTop: insets.top }}>
      <FlatList
        data={rooms}
        keyExtractor={(s) => s.id}
        contentContainerStyle={styles.list}
        refreshControl={<RefreshControl refreshing={refreshing} onRefresh={refresh} />}
        ListHeaderComponent={
          <View style={styles.header}>
            <Pressable
              onPress={() => router.push("/settings")}
              hitSlop={12}
              style={styles.chip}
              accessibilityRole="button"
            >
              <View
                style={[
                  styles.dot,
                  { backgroundColor: connected ? theme.success : theme.textSecondary },
                ]}
              />
              <Text style={{ color: theme.text, fontSize: 13 }}>
                {connected ? "Laptop connected" : "Not connected"}
              </Text>
            </Pressable>
            <Text style={[styles.title, { color: theme.text }]}>Rooms</Text>
            <Text style={[styles.sub, { color: theme.textSecondary }]}>
              Filmed rooms, turned into 3D on your laptop.
            </Text>
            {error && <Text style={[styles.error, { color: theme.danger }]}>{error}</Text>}
          </View>
        }
        ListEmptyComponent={
          refreshing ? undefined : (
            <Empty theme={theme} needsServer={needsServer} hasError={!!error} />
          )
        }
        renderItem={({ item }) => <RoomRow room={item} server={server} theme={theme} />}
      />
      <View style={[styles.footer, { paddingBottom: insets.bottom + Spacing.three }]}>
        <Pressable
          style={({ pressed }) => [
            styles.primary,
            { backgroundColor: theme.accent, opacity: pressed ? 0.85 : 1 },
          ]}
          onPress={() => router.push(needsServer ? "/settings" : "/new")}
        >
          <Text style={[styles.primaryText, { color: theme.accentText }]}>
            {needsServer ? "Connect to the laptop" : "Scan a new room"}
          </Text>
        </Pressable>
      </View>
    </View>
  );
}

function RoomRow({ room, server, theme }: { room: Row; server: Server | null; theme: Palette }) {
  const { text, colour } = describe(room, theme);
  return (
    <Pressable
      onPress={() => router.push({ pathname: "/scene/[id]", params: { id: room.id } })}
      style={({ pressed }) => [
        styles.row,
        { borderColor: theme.border, opacity: pressed ? 0.6 : 1 },
      ]}
    >
      {/* A picture once the room has frames; before that, its three heights. */}
      {server && room.thumbnail ? (
        <Image
          source={pictures.thumbnail(server, room.id)}
          style={[styles.picture, { backgroundColor: theme.backgroundElement }]}
        />
      ) : (
        <MiniHeights filmed={room.filmed} theme={theme} />
      )}
      <View style={{ flex: 1, gap: 2 }}>
        <Text style={[styles.name, { color: theme.text }]}>{room.name.replace(/_/g, " ")}</Text>
        <Text style={{ color: colour, fontSize: 14, fontWeight: room.ready ? "600" : "400" }}>
          {text}
        </Text>
      </View>
      <Text style={[styles.chevron, { color: theme.textSecondary }]}>›</Text>
    </Pressable>
  );
}

/** What the room's row says: the next thing to know or do. */
function describe(room: Row, theme: Palette): { text: string; colour: string } {
  switch (room.status) {
    case "succeeded":
      return { text: "Ready to walk through", colour: theme.accent };
    case "running":
      return { text: "Building the 3D room…", colour: theme.textSecondary };
    case "failed":
      return { text: "Failed: open to see why", colour: theme.danger };
    case "waiting_for_colab":
      return { text: "Waiting for Colab", colour: theme.warning };
    case "stopped":
      return { text: "Stopped: open to start again", colour: theme.warning };
    default:
      return { text: `${room.filmed.length} of 3 heights filmed`, colour: theme.textSecondary };
  }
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
  const steps = needsServer
    ? [
        "On the laptop, run cpipe ui --phone.",
        "Tap Connect to the laptop, then enter the address and code it shows.",
      ]
    : [
        "Film the room at three heights, walking slowly along the walls.",
        "Send the videos to the laptop; it builds the 3D room.",
        "Walk through the room on your phone.",
      ];
  return (
    <View style={styles.empty}>
      <Text style={[styles.emptyTitle, { color: theme.text }]}>
        {needsServer ? "Connect to your laptop first" : "No rooms yet"}
      </Text>
      {steps.map((step, i) => (
        <View key={step} style={styles.step}>
          <Text style={[styles.stepNumber, { color: theme.accent }]}>{i + 1}</Text>
          <Text style={[styles.stepText, { color: theme.textSecondary }]}>{step}</Text>
        </View>
      ))}
    </View>
  );
}

const styles = StyleSheet.create({
  list: { paddingHorizontal: 22, paddingBottom: 120, flexGrow: 1 },
  header: { paddingTop: Spacing.two, paddingBottom: Spacing.three },
  chip: { flexDirection: "row", alignItems: "center", gap: 6, alignSelf: "flex-end" },
  dot: { width: 8, height: 8, borderRadius: 4 },
  title: { fontSize: 34, fontWeight: "800", letterSpacing: -0.5, marginTop: Spacing.one },
  sub: { fontSize: 15, marginTop: 2 },
  error: { fontSize: 15, marginTop: Spacing.three, lineHeight: 21 },
  row: {
    flexDirection: "row",
    alignItems: "center",
    gap: 14,
    paddingVertical: Spacing.three,
    borderBottomWidth: StyleSheet.hairlineWidth,
  },
  name: { fontSize: 17, fontWeight: "600" },
  picture: { width: 64, height: 48, borderRadius: 8 },
  chevron: { fontSize: 24 },
  empty: { paddingTop: Spacing.four, gap: Spacing.three },
  emptyTitle: { fontSize: 20, fontWeight: "700" },
  step: { flexDirection: "row", gap: Spacing.three, alignItems: "flex-start" },
  stepNumber: { fontSize: 17, fontWeight: "800", width: 16 },
  stepText: { fontSize: 16, lineHeight: 22, flex: 1 },
  footer: { position: "absolute", left: 22, right: 22, bottom: 0 },
  primary: { borderRadius: 14, paddingVertical: 16, alignItems: "center" },
  primaryText: { fontSize: 17, fontWeight: "700" },
});
