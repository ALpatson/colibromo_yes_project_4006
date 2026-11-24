import { router } from "expo-router";
import { useEffect, useState } from "react";
import {
  ActivityIndicator,
  KeyboardAvoidingView,
  Platform,
  Pressable,
  ScrollView,
  StyleSheet,
  Text,
  TextInput,
} from "react-native";

import { api, ApiError } from "@/api";
import { Spacing } from "@/constants/theme";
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

  const input = [styles.input, { color: theme.text, borderColor: theme.border }];
  return (
    <KeyboardAvoidingView
      style={{ flex: 1, backgroundColor: theme.background }}
      behavior={Platform.OS === "ios" ? "padding" : undefined}
    >
      <ScrollView contentContainerStyle={styles.content} keyboardShouldPersistTaps="handled">
        <Text style={[styles.help, { color: theme.textSecondary }]}>
          On the laptop, run <Text style={styles.mono}>cpipe ui --phone</Text>. It prints the
          address and pairing code to enter here. The phone must be on the same Wi-Fi.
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
          style={[input, styles.mono]}
          value={code}
          onChangeText={setCode}
          placeholder="ABCD2345"
          placeholderTextColor={theme.textSecondary}
          autoCapitalize="characters"
          autoCorrect={false}
          maxLength={8}
          onSubmitEditing={connect}
        />

        <Pressable
          style={[styles.button, { backgroundColor: theme.accent, opacity: busy ? 0.6 : 1 }]}
          onPress={connect}
          disabled={busy}
        >
          {busy ? (
            <ActivityIndicator color={theme.accentText} />
          ) : (
            <Text style={[styles.buttonText, { color: theme.accentText }]}>Connect</Text>
          )}
        </Pressable>

        {error && <Text style={{ color: theme.danger }}>{error}</Text>}
      </ScrollView>
    </KeyboardAvoidingView>
  );
}

const styles = StyleSheet.create({
  content: { padding: Spacing.three, gap: Spacing.two },
  help: { fontSize: 15, lineHeight: 21, marginBottom: Spacing.two },
  label: { fontSize: 15, fontWeight: "600", marginTop: Spacing.two },
  input: {
    borderWidth: 1,
    borderRadius: 10,
    paddingHorizontal: Spacing.three,
    paddingVertical: 12,
    fontSize: 17,
  },
  mono: { fontFamily: Platform.select({ ios: "Menlo", default: "monospace" }) },
  button: {
    marginTop: Spacing.three,
    borderRadius: 10,
    paddingVertical: 14,
    alignItems: "center",
  },
  buttonText: { fontSize: 17, fontWeight: "600" },
});
