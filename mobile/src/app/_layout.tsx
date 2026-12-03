import { DefaultTheme, Stack, ThemeProvider } from "expo-router";

import { Colors } from "@/constants/theme";

const palette = Colors.light;

// The navigation bars and screen backgrounds in the app's own colours.
const theme = {
  ...DefaultTheme,
  colors: {
    ...DefaultTheme.colors,
    primary: palette.accent,
    background: palette.background,
    card: palette.background,
    text: palette.text,
    border: palette.border,
  },
};

// Short forms (new room, laptop connection) slide up from the bottom, sized to their content.
const sheet = {
  presentation: "formSheet",
  sheetAllowedDetents: "fitToContents",
  sheetGrabberVisible: true,
  sheetCornerRadius: 24,
  headerShown: false,
} as const;

export default function RootLayout() {
  return (
    <ThemeProvider value={theme}>
      <Stack screenOptions={{ headerShadowVisible: false, headerBackTitle: "Rooms" }}>
        <Stack.Screen name="index" options={{ headerShown: false, title: "Rooms" }} />
        <Stack.Screen name="settings" options={sheet} />
        <Stack.Screen name="new" options={sheet} />
        <Stack.Screen name="scene/[id]" options={{ title: "" }} />
        <Stack.Screen
          name="renovate/[id]"
          options={{ title: "Renovate", headerBackTitle: "Room" }}
        />
        <Stack.Screen name="capture" options={{ headerShown: false, gestureEnabled: false }} />
        <Stack.Screen name="viewer/[id]" options={{ headerShown: false }} />
      </Stack>
    </ThemeProvider>
  );
}
