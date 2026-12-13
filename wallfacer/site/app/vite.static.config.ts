// Static export for a plain file host (a Hugging Face static Space): two HTML pages with relative asset paths, no
// server and no router. `bun run build:static` builds into dist-static/ and prerenders both pages into it.
import { resolve } from "node:path";
import tailwindcss from "@tailwindcss/vite";
import react from "@vitejs/plugin-react";
import { defineConfig } from "vite";

export default defineConfig({
  root: resolve(__dirname, "static"),
  base: "./",
  publicDir: resolve(__dirname, "public"),
  plugins: [react(), tailwindcss()],
  resolve: { alias: { "@": resolve(__dirname, "src") } },
  build: {
    outDir: resolve(__dirname, "dist-static"),
    emptyOutDir: true,
    rollupOptions: {
      input: { index: resolve(__dirname, "static/index.html"), attacks: resolve(__dirname, "static/attacks.html") },
    },
  },
});
