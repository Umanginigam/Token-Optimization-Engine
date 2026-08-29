import { defineConfig } from 'vite';
import react from '@vitejs/plugin-react';

// Dev server proxies /api to server.py so the SAME python engine backs both
// `npm run dev` (hot reload) and the built `python server.py` (production).
export default defineConfig({
  plugins: [react()],
  server: {
    port: 5173,
    proxy: {
      '/api': 'http://127.0.0.1:8000',
    },
  },
  build: {
    outDir: 'dist',
    emptyOutDir: true,
  },
});
