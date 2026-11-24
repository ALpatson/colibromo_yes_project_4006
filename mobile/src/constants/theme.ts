/** Colours (light and dark) and spacing used across the app. */

export const Colors = {
  light: {
    text: "#11181C",
    textSecondary: "#60646C",
    background: "#FFFFFF",
    backgroundElement: "#F0F0F3",
    border: "#E0E1E6",
    accent: "#1F7A5C",
    accentText: "#FFFFFF",
    danger: "#C62828",
    warning: "#A15C00",
  },
  dark: {
    text: "#ECEDEE",
    textSecondary: "#B0B4BA",
    background: "#000000",
    backgroundElement: "#1C1D20",
    border: "#2E3135",
    accent: "#3DBB8A",
    accentText: "#00150D",
    danger: "#FF6B6B",
    warning: "#F0A040",
  },
} as const;

export type Palette = (typeof Colors)["light" | "dark"];

export const Spacing = {
  one: 4,
  two: 8,
  three: 16,
  four: 24,
  five: 32,
} as const;
