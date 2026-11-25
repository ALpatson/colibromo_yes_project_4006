import { DarkTheme, DefaultTheme, Stack, ThemeProvider } from "expo-router";
import { useColorScheme } from "react-native";

export default function RootLayout() {
  const colorScheme = useColorScheme();
  return (
    <ThemeProvider value={colorScheme === "dark" ? DarkTheme : DefaultTheme}>
      <Stack>
        <Stack.Screen name="index" options={{ title: "Rooms" }} />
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
