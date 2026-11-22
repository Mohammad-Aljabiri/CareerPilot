import { build } from 'vite';
import react from '@vitejs/plugin-react';
import tailwindcss from '@tailwindcss/vite';

async function run() {
  try {
    await build({
      configFile: false,
      base: './',
      root: 'D:/M7md/My_Projects/CareerPilot/frontend',
      plugins: [react(), tailwindcss()],
      build: {
        outDir: 'C:/Users/user/.gemini/antigravity-cli/brain/656557c9-9b51-4892-bf96-64988b3bb3cd/scratch/dist',
        emptyOutDir: true,
      }
    });
    console.log('BUILD_SUCCESS');
  } catch (e) {
    console.error('BUILD_ERROR:', e);
  }
}
run();
