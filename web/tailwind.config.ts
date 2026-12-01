import type { Config } from "tailwindcss";

const config: Config = {
  content: [
    "./src/pages/**/*.{js,ts,jsx,tsx,mdx}",
    "./src/components/**/*.{js,ts,jsx,tsx,mdx}",
    "./src/app/**/*.{js,ts,jsx,tsx,mdx}",
  ],
  darkMode: "class",
  theme: {
    extend: {
      colors: {
        background: "var(--background)",
        foreground: "var(--foreground)",
        canvas: "#0D141C",
        panel: "#17212C",
        elevated: "#1D2936",
        hairline: "#263545",
        ink: "#E7EDF3",
        muted: "#8D9BA8",
        accent: {
          DEFAULT: "#4CA6A2",
          hover: "#5CB8B4",
          muted: "#2E6F6C",
        },
        data: {
          observed: "#6EA8CE",
          predicted: "#4CA6A2",
          truth: "#D99B4E",
          alert: "#D96B6B",
        },
        cyclone: {
          td: "#6EA8CE",   // Tropical Depression
          ts: "#4CA6A2",   // Tropical Storm
          cat1: "#D9C359", // Cat 1
          cat2: "#E09A4F", // Cat 2
          cat3: "#DE6B5B", // Cat 3
          cat4: "#C94A6A", // Cat 4
          cat5: "#A855B8", // Cat 5 / Super Typhoon
        },
      },
      fontFamily: {
        mono: ["ui-monospace", "SFMono-Regular", "Menlo", "Monaco", "Consolas", "monospace"],
      },
    },
  },
  plugins: [],
};
export default config;

