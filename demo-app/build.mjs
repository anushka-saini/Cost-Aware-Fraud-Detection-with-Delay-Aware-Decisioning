// Copies the demo app into dist/ for a static host, with config.js pointing at
// the deployed API. Vercel runs it (vercel.json); by hand:
//
//     DEMO_API_URL=https://your-api.onrender.com node build.mjs
//
// Locally the app needs no build: config.js already points at localhost.

import { copyFileSync, mkdirSync, rmSync, writeFileSync } from 'node:fs'
import { dirname, join } from 'node:path'
import { fileURLToPath } from 'node:url'

const HERE = dirname(fileURLToPath(import.meta.url))
const OUT = join(HERE, 'dist')
const FILES = ['index.html', 'app.js', 'styles.css', 'presets.json']
// The public demo key: the API accepts it only in development and in demo mode.
const DEMO_KEY = 'fdk_demo_payments-app-local-key'

const apiUrl = (process.env.DEMO_API_URL || '').trim().replace(/\/+$/, '')
if (!/^https?:\/\//.test(apiUrl)) {
  console.error('Set DEMO_API_URL to the API address, for example https://fraud-api.onrender.com')
  process.exit(1)
}
const apiKey = process.env.DEMO_API_KEY || DEMO_KEY

rmSync(OUT, { recursive: true, force: true })
mkdirSync(OUT)
for (const file of FILES) copyFileSync(join(HERE, file), join(OUT, file))

const config = { apiUrl, apiKey }
writeFileSync(join(OUT, 'config.js'), `window.DEMO_CONFIG = ${JSON.stringify(config, null, 2)}\n`)
console.log(`Built ${OUT} for ${apiUrl}`)
