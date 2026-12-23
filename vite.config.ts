import { defineConfig } from 'vite';
import { resolve } from 'path';

export default defineConfig({
  build: {
    lib: {
      entry: {
        index: resolve(import.meta.dirname, 'src/index.ts'),
        'math/index': resolve(import.meta.dirname, 'src/math/index.ts'),
        'shaders/index': resolve(import.meta.dirname, 'src/shaders/index.ts'),
        'runtime/index': resolve(import.meta.dirname, 'src/runtime/index.ts')
      },
      formats: ['es', 'cjs'],
      fileName: (format, entryName) => `${entryName}.${format === 'es' ? 'mjs' : 'js'}`
    },
    rollupOptions: {
      external: []
    }
  }
});
