/**
 * Colours (light and dark) and spacing used across the app. The palette comes
 * from a renovation site: plaster walls, graphite pencil, chalk-line blue for
 * actions, oak for what is done, signal red for warnings.
 */

export const Colors = {
  light: {
    text: "#23262B", // graphite
    textSecondary: "#6B7078", // pencil
    background: "#F3F4F1", // plaster
    backgroundElement: "#E8EAE5",
    border: "#DDDFDA",
    accent: "#2E5BBA", // chalk-line blue
    accentText: "#FFFFFF",
    done: "#A86F35", // oak, readable on plaster
    doneMark: "#C8935A", // oak, for the rule's marks
    danger: "#C8361C", // signal red
    warning: "#A15C00",
    success: "#2F8F5B",
  },
  dark: {
    text: "#ECEDEA",
    textSecondary: "#A3A8AF",
    background: "#1A1C20",
    backgroundElement: "#25282D",
    border: "#33373D",
    accent: "#7FA2F0",
    accentText: "#0E1A33",
    done: "#D9A673",
    doneMark: "#C8935A",
    danger: "#FF7A61",
    warning: "#F0A040",
    success: "#5CC48C",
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
