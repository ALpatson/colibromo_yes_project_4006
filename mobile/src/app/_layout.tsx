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
        <Stack.Screen name="viewer/[id]" options={{ headerShown: false }} />
      </Stack>
    </ThemeProvider>
  );
}
