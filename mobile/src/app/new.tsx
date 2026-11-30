import { router } from "expo-router";
import { useState } from "react";
import { Text, TextInput, View } from "react-native";

import { api } from "@/api";
import { SheetButtons, sheetStyles as styles } from "@/components/sheet";
import { useTheme } from "@/hooks/use-theme";
import { loadServer } from "@/settings";

/** New scan (PRD R6.2-2): the room's name, in a sheet from the bottom. */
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
    <View style={[styles.sheet, { backgroundColor: theme.background }]}>
      <Text style={[styles.title, { color: theme.text }]}>New room</Text>
      <Text style={[styles.label, { color: theme.text }]}>Room name</Text>
      <TextInput
        style={[
          styles.input,
          { color: theme.text, borderColor: theme.border, backgroundColor: theme.field },
        ]}
        value={name}
        onChangeText={setName}
        placeholder="e.g. Kitchen"
        placeholderTextColor={theme.textSecondary}
        autoFocus
        maxLength={64}
        returnKeyType="done"
        onSubmitEditing={create}
      />
      <Text style={[styles.help, { color: theme.textSecondary }]}>
        Letters, digits, spaces, - and _. You film the room next.
      </Text>
      {error && <Text style={{ color: theme.danger }}>{error}</Text>}
      <SheetButtons
        theme={theme}
        action="Create room"
        busy={busy}
        disabled={!name.trim()}
        onAction={create}
      />
    </View>
  );
}
