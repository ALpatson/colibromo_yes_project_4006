import { router } from "expo-router";
import { ActivityIndicator, Pressable, StyleSheet, Text, View } from "react-native";

import { Spacing, type Palette } from "@/constants/theme";

/** Cancel (closes the sheet) and the sheet's action, side by side at its bottom. */
export function SheetButtons({
  theme,
  action,
  onAction,
  busy = false,
  disabled = false,
}: {
  theme: Palette;
  action: string;
  onAction: () => void;
  busy?: boolean;
  disabled?: boolean;
}) {
  return (
    <View style={sheetStyles.buttons}>
      <Pressable
        style={({ pressed }) => [
          sheetStyles.button,
          { backgroundColor: theme.accentSoft, opacity: pressed ? 0.7 : 1 },
        ]}
        onPress={() => router.back()}
        accessibilityRole="button"
      >
        <Text style={[sheetStyles.buttonText, { color: theme.accent }]}>Cancel</Text>
      </Pressable>
      <Pressable
        style={({ pressed }) => [
          sheetStyles.button,
          {
            backgroundColor: theme.accent,
            opacity: disabled || busy ? 0.5 : pressed ? 0.85 : 1,
          },
        ]}
        onPress={onAction}
        disabled={disabled || busy}
        accessibilityRole="button"
        accessibilityState={{ disabled: disabled || busy, busy }}
      >
        {busy ? (
          <ActivityIndicator color={theme.accentText} />
        ) : (
          <Text style={[sheetStyles.buttonText, { color: theme.accentText }]}>{action}</Text>
        )}
      </Pressable>
    </View>
  );
}

/** Layout shared by the bottom sheets (new room, laptop connection). */
export const sheetStyles = StyleSheet.create({
  sheet: { paddingHorizontal: 22, paddingTop: Spacing.five, paddingBottom: Spacing.four, gap: 10 },
  title: { fontSize: 24, fontWeight: "800", marginBottom: Spacing.two },
  label: { fontSize: 15, fontWeight: "600", marginTop: Spacing.one },
  input: {
    borderWidth: 1,
    borderRadius: 14,
    paddingHorizontal: Spacing.three,
    paddingVertical: 15,
    fontSize: 17,
  },
  help: { fontSize: 14, lineHeight: 19 },
  buttons: { flexDirection: "row", gap: 12, marginTop: Spacing.three },
  button: { flex: 1, borderRadius: 14, paddingVertical: 17, alignItems: "center" },
  buttonText: { fontSize: 17, fontWeight: "700" },
});
