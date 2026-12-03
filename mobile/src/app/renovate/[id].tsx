import { router, Stack, useFocusEffect, useLocalSearchParams } from "expo-router";
import { useCallback, useEffect, useState } from "react";
import {
  ActivityIndicator,
  Alert,
  Image,
  type ImageSourcePropType,
  Pressable,
  ScrollView,
  StyleSheet,
  Text,
  TextInput,
  View,
} from "react-native";
import { useSafeAreaInsets } from "react-native-safe-area-context";

import { api, pictures, type Renovation, type Style } from "@/api";
import japandiImage from "@/assets/images/styles/japandi.jpg";
import minimalistImage from "@/assets/images/styles/modern_minimalist.jpg";
import scandinavianImage from "@/assets/images/styles/scandinavian.jpg";
import { Spacing, type Palette } from "@/constants/theme";
import { useTheme } from "@/hooks/use-theme";
import { loadServer, type Server } from "@/settings";

/** The style presets (D-032), each with one view of a test room in that style. */
const STYLES: { id: Style; name: string; line: string; image: ImageSourcePropType }[] = [
  {
    id: "scandinavian",
    name: "Scandinavian",
    line: "White walls, light wood, soft and bright",
    image: scandinavianImage,
  },
  {
    id: "japandi",
    name: "Japandi",
    line: "Warm oak, natural fibres, calm and simple",
    image: japandiImage,
  },
  {
    id: "modern_minimalist",
    name: "Modern minimalist",
    line: "Clean lines, neutral tones, nothing extra",
    image: minimalistImage,
  },
];

/**
 * Renovate a ready room: choose a style and/or describe the changes, see one view
 * renovated (half before, half after), then renovate the whole room on the laptop.
 */
export default function RenovateScreen() {
  const { id } = useLocalSearchParams<{ id: string }>();
  const theme = useTheme();
  const insets = useSafeAreaInsets();
  const [server, setServer] = useState<Server | null>(null);
  const [renovation, setRenovation] = useState<Renovation | null>(null);
  const [style, setStyle] = useState<Style | null>(null);
  const [text, setText] = useState("");
  const [choosing, setChoosing] = useState(true); // false: show the preview
  const [sending, setSending] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const refresh = useCallback(async () => {
    try {
      const server = await loadServer();
      if (!server) throw new Error("Not connected to the laptop.");
      setServer(server);
      setRenovation((await api.scene(server, id)).renovation);
    } catch (err) {
      setError(String(err instanceof Error ? err.message : err));
    }
  }, [id]);

  useFocusEffect(
    useCallback(() => {
      refresh();
    }, [refresh]),
  );

  // While the laptop renovates the preview view: check every 2 s.
  const previewing = renovation?.task === "preview" || renovation?.state === "previewing";
  useEffect(() => {
    if (!previewing) return;
    const timer = setInterval(refresh, 2000);
    return () => clearInterval(timer);
  }, [previewing, refresh]);

  // A preview waiting for approval (also one made earlier): show it.
  const hasPreview = renovation?.state === "preview" && renovation.preview_ready;
  useEffect(() => {
    if (hasPreview || previewing) setChoosing(false);
  }, [hasPreview, previewing]);

  const replacing =
    renovation?.state === "renovated" || renovation?.state === "renovating" || hasPreview;

  async function preview() {
    if (!server) return;
    setSending(true);
    setError(null);
    try {
      setRenovation(await api.previewRenovation(server, id, style, text.trim()));
      setChoosing(false);
    } catch (err) {
      setError(String(err instanceof Error ? err.message : err));
    } finally {
      setSending(false);
    }
  }

  function confirmWholeRoom() {
    const views = renovation?.frame_count ?? 0;
    Alert.alert(
      "Renovate the whole room?",
      `The laptop renovates all ${views} views like this preview (about ` +
        `${Math.max(5, Math.round(views / 8))} min), then builds the renovated 3D room ` +
        "(about an hour). You can close the app meanwhile.",
      [
        { text: "Not now", style: "cancel" },
        { text: "Renovate", onPress: wholeRoom },
      ],
    );
  }

  async function wholeRoom() {
    if (!server) return;
    setSending(true);
    setError(null);
    try {
      await api.renovateRoom(server, id);
      router.back(); // the room's screen shows the progress
    } catch (err) {
      setError(String(err instanceof Error ? err.message : err));
    } finally {
      setSending(false);
    }
  }

  const canPreview = !!style || text.trim().length >= 3;

  return (
    <View style={{ flex: 1, backgroundColor: theme.background }}>
      <Stack.Screen options={{ title: "Renovate" }} />
      <ScrollView
        contentContainerStyle={[styles.content, { paddingBottom: insets.bottom + 140 }]}
        contentInsetAdjustmentBehavior="automatic"
        keyboardShouldPersistTaps="handled"
      >
        {choosing ? (
          <>
            <Text style={[styles.title, { color: theme.text }]}>Choose a style</Text>
            <Text style={[styles.help, { color: theme.textSecondary }]}>
              Every piece of furniture is restyled where it stands; walls, doors and windows stay
              where they are.
            </Text>
            {STYLES.map((s) => (
              <StyleCard
                key={s.id}
                style={s}
                selected={style === s.id}
                theme={theme}
                onPress={() => setStyle((current) => (current === s.id ? null : s.id))}
              />
            ))}

            <Text style={[styles.label, { color: theme.text }]}>
              {style ? "Anything else? (optional)" : "Or describe your renovation"}
            </Text>
            <TextInput
              style={[
                styles.input,
                { color: theme.text, borderColor: theme.border, backgroundColor: theme.field },
              ]}
              value={text}
              onChangeText={setText}
              placeholder="e.g. blue table, oak floor, glass door"
              placeholderTextColor={theme.textSecondary}
              multiline
              maxLength={300}
            />
            <Text style={[styles.help, { color: theme.textSecondary }]}>
              One view is renovated first so you can check it (about 30 s). The room&apos;s pictures
              are sent to Google&apos;s Gemini to renovate them.
              {replacing ? " This replaces the room's current renovation." : ""}
            </Text>
          </>
        ) : previewing || sending ? (
          <View style={[styles.waiting, { backgroundColor: theme.backgroundElement }]}>
            <ActivityIndicator size="large" color={theme.accent} />
            <Text style={[styles.waitingTitle, { color: theme.text }]}>Renovating one view…</Text>
            <Text style={{ color: theme.textSecondary, textAlign: "center" }}>
              About 30 seconds. The laptop asks Gemini for the best-quality picture.
            </Text>
          </View>
        ) : hasPreview && server ? (
          <>
            <Text style={[styles.title, { color: theme.text }]}>Your preview</Text>
            <Text style={[styles.help, { color: theme.textSecondary }]}>
              {renovation?.name}. Left: the room today. Right: renovated.
            </Text>
            <View style={[styles.split, { backgroundColor: theme.backgroundElement }]}>
              <Image
                source={pictures.renovationPreview(server, id, renovation?.preview_at ?? "")}
                style={StyleSheet.absoluteFill}
                resizeMode="cover"
              />
              <View style={styles.splitLine} />
              <Text style={[styles.tag, styles.tagBefore]}>Before</Text>
              <Text style={[styles.tag, styles.tagAfter, { backgroundColor: theme.accent }]}>
                After
              </Text>
            </View>
            <Text style={[styles.help, { color: theme.textSecondary }]}>
              Happy with it? The whole room is then renovated the same way, view by view, and you
              can walk through it in 3D with a Before / After switch.
            </Text>
          </>
        ) : renovation?.state === "failed" ? (
          <View style={[styles.waiting, { backgroundColor: theme.backgroundElement }]}>
            <Text style={[styles.waitingTitle, { color: theme.danger }]}>
              The renovation did not work
            </Text>
            <Text style={{ color: theme.text, textAlign: "center" }}>{renovation.error}</Text>
          </View>
        ) : (
          <ActivityIndicator />
        )}
        {error && <Text style={{ color: theme.danger, lineHeight: 21 }}>{error}</Text>}
      </ScrollView>

      <View
        style={[
          styles.footer,
          { paddingBottom: insets.bottom + Spacing.three, backgroundColor: theme.background },
        ]}
      >
        {choosing ? (
          <Button
            title="Preview"
            theme={theme}
            busy={sending}
            disabled={!canPreview || !server}
            onPress={preview}
          />
        ) : hasPreview && !sending ? (
          <View style={styles.row}>
            <Button title="Try another" theme={theme} soft onPress={() => setChoosing(true)} />
            <Button title="Renovate the room" theme={theme} onPress={confirmWholeRoom} />
          </View>
        ) : renovation?.state === "failed" ? (
          <Button title="Try again" theme={theme} onPress={() => setChoosing(true)} />
        ) : null}
      </View>
    </View>
  );
}

function StyleCard({
  style,
  selected,
  theme,
  onPress,
}: {
  style: (typeof STYLES)[number];
  selected: boolean;
  theme: Palette;
  onPress: () => void;
}) {
  return (
    <Pressable
      onPress={onPress}
      accessibilityRole="radio"
      accessibilityState={{ selected }}
      accessibilityLabel={`${style.name}: ${style.line}`}
      style={[
        styles.card,
        {
          backgroundColor: theme.field,
          borderColor: selected ? theme.accent : theme.border,
          borderWidth: selected ? 3 : StyleSheet.hairlineWidth,
        },
      ]}
    >
      <Image source={style.image} style={styles.cardImage} resizeMode="cover" />
      <View style={styles.cardBody}>
        <View style={{ flex: 1 }}>
          <Text style={[styles.cardName, { color: theme.text }]}>{style.name}</Text>
          <Text style={{ color: theme.textSecondary, fontSize: 14 }}>{style.line}</Text>
        </View>
        <View
          style={[
            styles.check,
            {
              borderColor: selected ? theme.accent : theme.border,
              backgroundColor: selected ? theme.accent : "transparent",
            },
          ]}
        >
          {selected && <Text style={{ color: theme.accentText, fontWeight: "800" }}>✓</Text>}
        </View>
      </View>
    </Pressable>
  );
}

function Button({
  title,
  theme,
  onPress,
  busy = false,
  disabled = false,
  soft = false,
}: {
  title: string;
  theme: Palette;
  onPress: () => void;
  busy?: boolean;
  disabled?: boolean;
  soft?: boolean;
}) {
  return (
    <Pressable
      onPress={onPress}
      disabled={disabled || busy}
      accessibilityRole="button"
      accessibilityState={{ disabled: disabled || busy, busy }}
      style={({ pressed }) => [
        styles.button,
        {
          backgroundColor: soft ? theme.accentSoft : theme.accent,
          opacity: disabled || busy ? 0.45 : pressed ? 0.85 : 1,
        },
      ]}
    >
      {busy ? (
        <ActivityIndicator color={soft ? theme.accent : theme.accentText} />
      ) : (
        <Text style={[styles.buttonText, { color: soft ? theme.accent : theme.accentText }]}>
          {title}
        </Text>
      )}
    </Pressable>
  );
}

const styles = StyleSheet.create({
  content: { paddingHorizontal: 22, gap: Spacing.three },
  title: { fontSize: 28, fontWeight: "800", letterSpacing: -0.4 },
  help: { fontSize: 15, lineHeight: 21 },
  label: { fontSize: 17, fontWeight: "700", marginTop: Spacing.two },
  input: {
    borderWidth: 1,
    borderRadius: 14,
    paddingHorizontal: Spacing.three,
    paddingTop: 14,
    paddingBottom: 14,
    fontSize: 17,
    minHeight: 80,
    textAlignVertical: "top",
  },
  card: { borderRadius: 18, overflow: "hidden" },
  cardImage: { width: "100%", height: 150 },
  cardBody: { flexDirection: "row", alignItems: "center", padding: 14, gap: 12 },
  cardName: { fontSize: 18, fontWeight: "700" },
  check: {
    width: 28,
    height: 28,
    borderRadius: 14,
    borderWidth: 2,
    alignItems: "center",
    justifyContent: "center",
  },
  waiting: {
    borderRadius: 18,
    padding: Spacing.five,
    alignItems: "center",
    gap: Spacing.two,
    marginTop: Spacing.four,
  },
  waitingTitle: { fontSize: 19, fontWeight: "700", textAlign: "center" },
  split: { height: 240, borderRadius: 18, overflow: "hidden" },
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
  footer: { position: "absolute", left: 0, right: 0, bottom: 0, paddingHorizontal: 22 },
  row: { flexDirection: "row", gap: 12 },
  button: { flex: 1, borderRadius: 14, paddingVertical: 17, alignItems: "center" },
  buttonText: { fontSize: 17, fontWeight: "700" },
});
