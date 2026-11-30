/**
 * Colours and spacing used across the app. The palette comes from a renovation
 * site: plaster walls, graphite pencil, chalk-line blue for actions, oak for what
 * is done, signal red for warnings. Light only, also when the phone is in dark
 * mode (the team preferred it; app.json userInterfaceStyle "light").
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
    field: "#FFFFFF", // text boxes, on the plaster background
    accentSoft: "#E1E8F5", // secondary buttons (Cancel)
  },
} as const;

export type Palette = (typeof Colors)["light"];

export const Spacing = {
  one: 4,
  two: 8,
  three: 16,
  four: 24,
  five: 32,
} as const;
