import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

const api = `http://127.0.0.1:${process.env.EHRC_PORT ?? 8787}`;

export default defineConfig({
  plugins: [react()],
  server: { host: "127.0.0.1", port: 5183, strictPort: true, proxy: { "/api": { target: api, changeOrigin: false } } },
  build: { outDir: "dist", emptyOutDir: true },
});
