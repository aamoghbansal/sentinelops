import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";
export default defineConfig({
  plugins: [react()],
  server: {
    port: 5173,
    proxy: {
      "/models": "http://127.0.0.1:8000",
      "/projects": "http://127.0.0.1:8000",
      "/monitoring": "http://127.0.0.1:8000",
      "/api": "http://127.0.0.1:8000",
      "/agent": "http://127.0.0.1:8000",
    },
  },
});
