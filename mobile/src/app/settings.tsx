import { router } from "expo-router";
import { useEffect, useState } from "react";
import { Platform, StyleSheet, Text, TextInput, View } from "react-native";

import { api, ApiError } from "@/api";
import { SheetButtons, sheetStyles as styles } from "@/components/sheet";
import { useTheme } from "@/hooks/use-theme";
import { loadServer, saveServer } from "@/settings";

/** Where the laptop is (PRD R6.3): its address and pairing code from `cpipe ui --phone`. */
export default function SettingsScreen() {
  const theme = useTheme();
  const [address, setAddress] = useState("");
  const [code, setCode] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    loadServer().then((server) => {
      if (server) {
        setAddress(server.address);
        setCode(server.code);
      }
    });
  }, []);

  async function connect() {
    const server = { address: address.trim(), code: code.trim().toUpperCase() };
    if (!server.address.includes(":")) {
      setError("Add the port, e.g. 192.168.1.20:8766.");
      return;
    }
    setBusy(true);
    setError(null);
    try {
      await api.scenes(server); // checks the address and the code
      await saveServer(server);
      router.back();
    } catch (err) {
      setError(
        err instanceof ApiError && err.status === 401
          ? "The laptop refused the pairing code. Check it in the cpipe ui window."
          : String(err instanceof Error ? err.message : err),
      );
    } finally {
      setBusy(false);
    }
  }

  const input = [
    styles.input,
    { color: theme.text, borderColor: theme.border, backgroundColor: theme.field },
  ];
  return (
    <View style={[styles.sheet, { backgroundColor: theme.background }]}>
      <Text style={[styles.title, { color: theme.text }]}>Laptop connection</Text>
      <Text style={[styles.help, { color: theme.textSecondary }]}>
        On the laptop, run <Text style={local.mono}>cpipe ui --phone</Text>. It shows the address
        and code to enter here. The phone must be on the same Wi-Fi.
      </Text>

      <Text style={[styles.label, { color: theme.text }]}>Laptop address</Text>
      <TextInput
        style={input}
        value={address}
        onChangeText={setAddress}
        placeholder="192.168.1.20:8766"
        placeholderTextColor={theme.textSecondary}
        autoCapitalize="none"
        autoCorrect={false}
        keyboardType="url"
      />

      <Text style={[styles.label, { color: theme.text }]}>Pairing code</Text>
      <TextInput
        style={[input, local.mono]}
        value={code}
        onChangeText={setCode}
        placeholder="ABCD2345"
        placeholderTextColor={theme.textSecondary}
        autoCapitalize="characters"
        autoCorrect={false}
        maxLength={8}
        onSubmitEditing={connect}
      />

      {error && <Text style={{ color: theme.danger }}>{error}</Text>}
      <SheetButtons theme={theme} action="Connect" busy={busy} onAction={connect} />
    </View>
  );
}

const local = StyleSheet.create({
  mono: { fontFamily: Platform.select({ ios: "Menlo", default: "monospace" }) },
});
