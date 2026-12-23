/// <reference types="vitest/config" />
import react from '@vitejs/plugin-react'
import { defineConfig, loadEnv } from 'vite'
import { site } from './site.ts'

export default defineConfig(({ mode }) => ({
  plugins: [react(), site(loadEnv(mode, process.cwd(), 'VITE_').VITE_SITE_URL)],
  // Cloudflare Pages serves 404.html, with status 404, for every unknown address.
  build: { rolldownOptions: { input: ['index.html', '404.html'] } },
  test: {
    environment: 'jsdom',
    env: { VITE_API_URL: 'http://api.test' },
  },
}))
