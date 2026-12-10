import { defineConfig } from "vitest/config";

// Served from https://<user>.github.io/video-melt/ on GitHub Pages; override with VITE_BASE.
export default defineConfig({
  base: process.env.VITE_BASE ?? "./",
  build: { target: "es2022", sourcemap: true },
  worker: { format: "es" },
  test: { environment: "node", include: ["test/**/*.test.ts"] },
});
