import { defineConfig } from 'vite';

export default defineConfig({
  base: './',
  build: {
    assetsInlineLimit: 0,
    sourcemap: false,
    rollupOptions: {output: {
      onlyExplicitManualChunks: true,
      manualChunks(id) {
        if (id.includes('/three/build/three.core.js')) return 'geometry';
        if (id.includes('/three/build/three.module.js')) return 'renderer';
      },
    }},
  },
});
