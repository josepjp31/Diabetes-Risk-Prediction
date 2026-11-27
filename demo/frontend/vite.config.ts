import tailwindcss from "@tailwindcss/vite";
import react from "@vitejs/plugin-react";
import { defineConfig } from "vite";

export default defineConfig({
  plugins: [react(), tailwindcss()],
  server: { port: 5173 },
  preview: { port: 4173 },
  build: {
    rollupOptions: {
      output: {
        // Long-lived vendor chunks: charting (recharts + d3) and React change far less often than app code.
        manualChunks(id: string) {
          if (!id.includes("node_modules")) return undefined;
          if (/[\/](recharts|d3-[^\/]+|victory-vendor|es-toolkit|decimal\.js-light|@reduxjs|immer|reselect|redux)[\/]/.test(id)) return "charts";
          if (/[\/](react|react-dom|scheduler)[\/]/.test(id)) return "react";
          return "vendor";
        },
      },
    },
  },
});
