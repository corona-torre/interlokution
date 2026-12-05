import { resolve } from "node:path";
import { defineConfig } from "vite";

// `npm run dev` proxies the API to a runtime on localhost:7860.
export default defineConfig({
  server: {
    port: 5173,
    proxy: { "/api": "http://localhost:7860" },
  },
  build: {
    chunkSizeWarningLimit: 1000,
    rolldownOptions: {
      input: {
        call: resolve(import.meta.dirname, "index.html"),
        studio: resolve(import.meta.dirname, "studio.html"),
      },
    },
  },
});
