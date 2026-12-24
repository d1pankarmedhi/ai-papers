export const theme = {
  paper: "#faf7ef",
  panel: "#fffdf7",
  ink: "#1c1a16",
  ink2: "#3f3a31",
  muted: "#665f52",
  rule: "#e4ddcb",
  ruleStrong: "#c9c0a9",
  accent: "#1e3a6e",
  accentSoft: "#e8edf7",
  warm: "#8f411d",
  warmSoft: "#f7ece1",
  green: "#2c5a34",
  greenSoft: "#e8f1e6",
  code: "#f1ecdd",
} as const;

export const sans =
  '"Segoe UI", ui-sans-serif, system-ui, -apple-system, Roboto, Helvetica, Arial, sans-serif';
export const serif =
  '"Palatino Linotype", Palatino, "Book Antiqua", Georgia, "Times New Roman", serif';
export const mono =
  'Consolas, ui-monospace, SFMono-Regular, Menlo, "Liberation Mono", monospace';

export const WIDTH = 1920;
export const HEIGHT = 1080;
export const FPS = 30;

export const clamp = {
  extrapolateLeft: "clamp",
  extrapolateRight: "clamp",
} as const;
