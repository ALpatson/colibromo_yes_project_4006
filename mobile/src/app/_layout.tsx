import { DarkTheme, DefaultTheme, Stack, ThemeProvider } from "expo-router";
import { useColorScheme } from "react-native";

import { Colors } from "@/constants/theme";

export default function RootLayout() {
  const scheme = useColorScheme() === "dark" ? "dark" : "light";
  const base = scheme === "dark" ? DarkTheme : DefaultTheme;
  const palette = Colors[scheme];
  // The navigation bars and screen backgrounds in the app's own colours.
  const theme = {
    ...base,
    colors: {
      ...base.colors,
      primary: palette.accent,
      background: palette.background,
      card: palette.background,
      text: palette.text,
      border: palette.border,
    },
  };
  return (
    <ThemeProvider value={theme}>
      <Stack screenOptions={{ headerShadowVisible: false, headerBackTitle: "Rooms" }}>
        <Stack.Screen name="index" options={{ headerShown: false, title: "Rooms" }} />
        <Stack.Screen
          name="settings"
          options={{ title: "Laptop connection", presentation: "modal" }}
        />
        <Stack.Screen name="new" options={{ title: "New room" }} />
        <Stack.Screen name="scene/[id]" options={{ title: "" }} />
        <Stack.Screen name="capture" options={{ headerShown: false, gestureEnabled: false }} />
        <Stack.Screen name="viewer/[id]" options={{ headerShown: false }} />
      </Stack>
    </ThemeProvider>
  );
}
