import { router } from "expo-router";
import { useState } from "react";
import { ActivityIndicator, Pressable, StyleSheet, Text, TextInput, View } from "react-native";

import { api } from "@/api";
import { Spacing } from "@/constants/theme";
import { useTheme } from "@/hooks/use-theme";
import { loadServer } from "@/settings";

/** New scan (PRD R6.2-2): the room's name. */
export default function NewRoomScreen() {
  const theme = useTheme();
  const [name, setName] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);

  async function create() {
    setBusy(true);
    setError(null);
    try {
      const server = await loadServer();
      if (!server) throw new Error("Not connected to the laptop.");
      const scene = await api.createScene(server, name.trim());
      router.replace({ pathname: "/scene/[id]", params: { id: scene.id } });
    } catch (err) {
      setError(String(err instanceof Error ? err.message : err));
    } finally {
      setBusy(false);
    }
  }

  return (
    <View style={[styles.root, { backgroundColor: theme.background }]}>
      <Text style={[styles.label, { color: theme.text }]}>Room name</Text>
      <TextInput
        style={[styles.input, { color: theme.text, borderColor: theme.border }]}
        value={name}
        onChangeText={setName}
        placeholder="e.g. Kitchen"
        placeholderTextColor={theme.textSecondary}
        autoFocus
        maxLength={64}
        returnKeyType="next"
        onSubmitEditing={create}
      />
      <Text style={{ color: theme.textSecondary }}>
        Letters, digits, spaces, - and _. You will film or choose the videos next.
      </Text>
      <Pressable
        style={[
          styles.button,
          { backgroundColor: theme.accent, opacity: busy || !name.trim() ? 0.5 : 1 },
        ]}
        onPress={create}
        disabled={busy || !name.trim()}
      >
        {busy ? (
          <ActivityIndicator color={theme.accentText} />
        ) : (
          <Text style={[styles.buttonText, { color: theme.accentText }]}>Create room</Text>
        )}
      </Pressable>
      {error && <Text style={{ color: theme.danger }}>{error}</Text>}
    </View>
  );
}

const styles = StyleSheet.create({
  root: { flex: 1, padding: Spacing.three, gap: Spacing.two },
  label: { fontSize: 15, fontWeight: "600" },
  input: {
    borderWidth: 1,
    borderRadius: 10,
    paddingHorizontal: Spacing.three,
    paddingVertical: 12,
    fontSize: 17,
  },
  button: { marginTop: Spacing.three, borderRadius: 10, paddingVertical: 14, alignItems: "center" },
  buttonText: { fontSize: 17, fontWeight: "600" },
});
