// Neutral tokens (bg/surface/border/text) track the current theme via CSS
// custom properties (see index.css [data-theme]) — no JS involvement needed.
// Accent colors stay as plain hex so the `${COLORS.accentX}NN` alpha-blend
// pattern used throughout the app keeps working; instead, DARK_ACCENTS /
// LIGHT_ACCENTS below hold theme-tuned hex values, and applyColorTheme()
// mutates this same COLORS object in place so every existing import keeps
// resolving to it without refactoring call sites.
const DARK_ACCENTS = {
  accent: "#00d4aa",
  accentDim: "#00d4aa33",
  accentBlue: "#3b82f6",
  accentPurple: "#8b5cf6",
  accentOrange: "#f59e0b",
  accentRed: "#ef4444",
  accentPink: "#ec4899",
};

// Deeper variants of the same hues, tuned for >=4.5:1 contrast against a
// white/near-white background (the originals read ~1.9-4.2:1 on light bg).
const LIGHT_ACCENTS = {
  accent: "#0f766e",
  accentDim: "#0f766e33",
  accentBlue: "#1d4ed8",
  accentPurple: "#6d28d9",
  accentOrange: "#b45309",
  accentRed: "#b91c1c",
  accentPink: "#be185d",
};

export const COLORS = {
  bg: "var(--wc-bg)",
  surface: "var(--wc-surface)",
  surfaceLight: "var(--wc-surface-light)",
  border: "var(--wc-border)",
  text: "var(--wc-text)",
  textDim: "var(--wc-text-dim)",
  textMuted: "var(--wc-text-muted)",
  white: "var(--wc-white)",
  ...DARK_ACCENTS,
};

export function applyColorTheme(theme) {
  Object.assign(COLORS, theme === "light" ? LIGHT_ACCENTS : DARK_ACCENTS);
}
