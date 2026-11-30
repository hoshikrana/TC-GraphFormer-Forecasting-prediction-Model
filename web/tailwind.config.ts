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
        midnight: {
          950: "#060913",
          900: "#0b1120",
          800: "#0f172a",
          700: "#1e293b",
          600: "#334155",
        },
        atmospheric: {
          cyan: "#38bdf8",
          electric: "#0ea5e9",
          deep: "#0284c7",
          glow: "rgba(56, 189, 248, 0.15)",
        },
        cyclone: {
          td: "#38bdf8",   // Tropical Depression: Cyan
          ts: "#34d399",   // Tropical Storm: Emerald
          cat1: "#facc15", // Cat 1: Yellow
          cat2: "#fb923c", // Cat 2: Orange
          cat3: "#f87171", // Cat 3: Red
          cat4: "#e11d48", // Cat 4: Rose
          cat5: "#c026d3", // Cat 5 / Super Typhoon: Fuchsia
        }
      },
      fontFamily: {
        mono: ["ui-monospace", "SFMono-Regular", "Menlo", "Monaco", "Consolas", "monospace"],
      },
      boxShadow: {
        glow: "0 0 20px -5px rgba(56, 189, 248, 0.3)",
        "glow-lg": "0 0 35px -5px rgba(56, 189, 248, 0.4)",
      }
    },
  },
  plugins: [],
};
export default config;

