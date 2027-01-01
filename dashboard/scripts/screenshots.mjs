// Take a screenshot of every dashboard page into docs/screenshots/, and a
// window-sized copy of the pages the README shows into docs/media/.
//
// Needs the API on port 8000 and the dashboard on port 5173, and an installed
// Chromium-based browser (Edge by default; set BROWSER_PATH to use another).
//
//     node scripts/screenshots.mjs
//
// It signs in as the admin, replays some of the live feed so the pages have
// data, makes a few review decisions, sends the demo payments through the
// decisions API, and captures each page and the demo payments app. The
// IEEE-CIS pages are captured as the public demo shows them: summary results,
// and the note in place of the replay (Kaggle's rules keep its rows local).
//
// Start the API in demo mode, so the login page shows the demo accounts:
//     FRAUD_DEMO_MODE=true uvicorn fraud.service.app:app --port 8000
// and the demo app on port 5174:
//     python -m http.server 5174 --bind 127.0.0.1 --directory demo-app

import { mkdirSync, readFileSync } from 'node:fs'
import { dirname, resolve } from 'node:path'
import { fileURLToPath } from 'node:url'
import puppeteer from 'puppeteer-core'

const BASE = process.env.DASHBOARD_URL || 'http://localhost:5173'
const BROWSER = process.env.BROWSER_PATH || 'C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe'
const OUT = resolve(dirname(fileURLToPath(import.meta.url)), '../../docs/screenshots')
const MEDIA = resolve(dirname(fileURLToPath(import.meta.url)), '../../docs/media')
const STREAM_ROWS = Number(process.env.STREAM_ROWS || 700)
const DEMO_APP = process.env.DEMO_APP_URL || 'http://127.0.0.1:5174'
const API_KEY = process.env.FRAUD_DEMO_API_KEY || 'fdk_demo_payments-app-local-key'
const PRESETS = JSON.parse(readFileSync(resolve(dirname(fileURLToPath(import.meta.url)), '../../demo-app/presets.json'), 'utf8')).presets
const wait = (ms) => new Promise((r) => setTimeout(r, ms))

mkdirSync(OUT, { recursive: true })
mkdirSync(MEDIA, { recursive: true })
const browser = await puppeteer.launch({ executablePath: BROWSER, headless: true, defaultViewport: { width: 1440, height: 900 } })
const page = await browser.newPage()
await page.emulateMediaFeatures([{ name: 'prefers-color-scheme', value: 'light' }])   // light by default; dark is toggled below
const errors = []
page.on('pageerror', (e) => errors.push(`page error: ${e.message}`))
page.on('console', (m) => { if (m.type() === 'error') errors.push(`console: ${m.text()}`) })

const shot = async (name, fullPage = true) => {
  await wait(700)
  await page.screenshot({ path: `${OUT}/${name}.png`, fullPage })
  console.log('saved', `${name}.png`)
}
// The top of the page at window size, so the README's images are all the same shape.
const readmeShot = async (name) => {
  await page.evaluate(() => window.scrollTo(0, 0))
  await wait(300)
  await page.screenshot({ path: `${MEDIA}/${name}.png` })
  console.log('saved', `media/${name}.png`)
}
const go = async (path, selector) => {
  await page.goto(BASE + path, { waitUntil: 'networkidle0' })
  if (selector) await page.waitForSelector(selector, { timeout: 30000 })
}
const clickText = async (text, tag = 'button') => {
  const handle = await page.evaluateHandle((t, g) => [...document.querySelectorAll(g)].find((el) => el.textContent.trim().includes(t)), text, tag)
  const element = handle.asElement()
  if (!element) throw new Error(`No ${tag} containing "${text}"`)
  await element.click()
}
const api = (path, token, body) => page.evaluate(async (p, t, b) => {
  const r = await fetch('/api' + p, { method: b ? 'POST' : 'GET', headers: { Authorization: `Bearer ${t}`, 'Content-Type': 'application/json' }, body: b ? JSON.stringify(b) : undefined })
  return r.json()
}, path, token, body)

// 1. Login
await go('/')
await page.waitForSelector('#username')
await shot('01-login', false)
await clickText('Admin')
await clickText('Sign in')
await page.waitForSelector('nav[aria-label="Main"]')
const token = await page.evaluate(() => localStorage.getItem('fraud.token'))

// 2. Live feed: replay some transactions
await go('/live', 'select[aria-label="Replay speed"]')
await page.select('select[aria-label="Replay speed"]', '60')
await clickText('Restart')
await page.waitForFunction((n) => {
  const tile = [...document.querySelectorAll('div')].find((d) => d.textContent === 'Scored in this session')
  return tile && Number(tile.nextElementSibling.textContent.replace(/,/g, '')) >= n
}, { timeout: 600000, polling: 1000 }, STREAM_ROWS)
await clickText('Pause')
await shot('03-live-feed', false)
await readmeShot('live-feed')
await clickText('Stop')

// A few decisions so the queue, audit log and similar cases have content.
const open = (await api('/ops/cases?status=open&sort=risk&limit=50', token)).cases
for (const [i, c] of open.slice(0, 6).entries()) {
  const action = i % 3 === 2 ? 'approve' : i === 4 ? 'escalate' : 'decline'
  await api(`/ops/cases/${c.id}/decision`, token, { action, note: action === 'decline' ? 'Recipient emptied the account immediately; customer confirmed they did not make it.' : action === 'approve' ? 'Known supplier payout, matches earlier pattern.' : 'Large amount and unclear recipient: needs a second opinion.' })
}

// Payments through the decisions API, so the business figures have data: each
// ready-made demo payment once, and the step-up one answered with its code.
const pay = (body, key) => page.evaluate(async (b, k, apiKey) => {
  const r = await fetch('/api/v1/decisions', { method: 'POST', headers: { 'X-API-Key': apiKey, 'Idempotency-Key': k, 'Content-Type': 'application/json' }, body: JSON.stringify(b) })
  return r.json()
}, body, key, API_KEY)
for (const [i, preset] of PRESETS.entries()) {
  const answer = await pay({ transaction: preset.transaction, client_reference: `screenshot-${i}` }, `screenshot-${i}`)
  if (answer.step_up?.simulated_code) {
    await page.evaluate(async (url, code, apiKey) => {
      await fetch('/api' + url, { method: 'POST', headers: { 'X-API-Key': apiKey, 'Content-Type': 'application/json' }, body: JSON.stringify({ code }) })
    }, answer.step_up.verify_url, answer.step_up.simulated_code, API_KEY)
  }
}

// A policy change waiting for a second admin, and one scored batch file.
const policy = (await api('/ops/policy', token)).active.policy
for (const rule of policy.rules) if (rule.id === 'whole_balance_drained') rule.enabled = true
await api('/ops/policy/proposals', token, { policy, summary: 'Step up transfers and cash-outs that empty the account' })
const columns = ['step', 'type', 'amount', 'nameOrig', 'nameDest', 'oldbalanceOrg', 'newbalanceOrig', 'oldbalanceDest', 'newbalanceDest']
const csv = [[...columns, 'isFraud'].join(','), ...PRESETS.map((p) => [...columns.map((c) => p.transaction[c]), p.actual_fraud].join(','))].join('\n')
await page.evaluate(async (body, t) => {
  await fetch('/api/ops/batch?filename=demo_payments.csv', { method: 'POST', headers: { Authorization: `Bearer ${t}`, 'Content-Type': 'text/csv' }, body })
}, csv, token)

// 3. Pages
await go('/', 'h1')
await shot('02-overview')
await readmeShot('overview')
await go('/queue', 'tbody tr')
await shot('04-review-queue', false)
const remaining = (await api('/ops/cases?status=open&sort=risk&limit=5', token)).cases
await go(`/cases/${remaining[0].id}`, '[aria-label="Feature contributions"]')
await shot('05-case-detail')
await readmeShot('case-detail')
await go('/simulator', '[aria-label="Review threshold"]')
await shot('06-threshold-simulator')
await readmeShot('threshold-simulator')
await clickText('Held-out')
await page.waitForSelector('[aria-label="Review threshold"]')
await shot('06b-threshold-simulator-held-out')
await go('/monitoring', 'table')
await shot('07-monitoring')
await go('/models', 'table')
await shot('08-model-lab')
await readmeShot('model-lab')
await go('/results', 'table')
await page.waitForSelector('.recharts-line')
await shot('21-results')
await readmeShot('results')
await go('/settings?tab=audit', 'tbody tr')
await shot('09-audit-log', false)
await go('/live?view=scenarios&scenario=wrongful_block', '[aria-label="Feature contributions"]')
await shot('13-explainability')
await go('/settings?tab=status', 'h1')
await shot('14-status', false)
await go('/settings?tab=about', 'table')
await shot('15-about')
await go('/settings?tab=policy', 'table')
await page.waitForFunction(() => document.body.innerText.includes('replayed transactions'), { timeout: 120000 })
await shot('16-policy')
await go('/live?view=batch', 'table')
await clickText('Open')
await page.waitForFunction(() => document.body.innerText.includes('Results CSV'), { timeout: 30000 })
await shot('17-batch-scoring')
await go('/reports/paysim/REPORT', 'nav[aria-label="Reports"]')
await page.waitForFunction(() => document.querySelectorAll('main table').length > 0, { timeout: 30000 })
await shot('18-reports', false)
await go('/settings?tab=keys', 'table')
await shot('19-api-keys', false)

// IEEE-CIS, chosen in the top bar.
await clickText('IEEE-CIS')
await go('/', '.recharts-bar')
await shot('22-ieee-cis-overview')
await go('/models', 'table')
await shot('23-ieee-cis-model-lab')
await go('/monitoring', 'table')
await shot('24-ieee-cis-monitoring')
await go('/live', 'h1, [role=alert], .text-sm')
await page.waitForFunction(() => document.body.innerText.includes('Not available here'), { timeout: 30000 })
await shot('25-ieee-cis-live-feed-public-demo', false)
await clickText('PaySim')

// The demo payments app, at phone size: a step-up from the customer's side.
const phone = await browser.newPage()
await phone.setViewport({ width: 480, height: 900 })
await phone.goto(DEMO_APP, { waitUntil: 'networkidle0' })
await phone.waitForSelector('.preset')
await phone.evaluate(() => [...document.querySelectorAll('.preset')].find((b) => b.textContent.includes('verify')).click())
await phone.click('#send-button')
await phone.waitForFunction(() => !document.getElementById('screen-otp').classList.contains('hidden'), { timeout: 60000 })
await wait(500)
await phone.screenshot({ path: `${OUT}/20-demo-app-step-up.png` })
console.log('saved', '20-demo-app-step-up.png')
await phone.close()

// Dark mode, two representative pages
await page.click('button[aria-label="Switch to dark mode"]')
await go('/simulator', '[aria-label="Review threshold"]')
await shot('10-dark-threshold-simulator', false)
await go(`/cases/${remaining[0].id}`, '[aria-label="Feature contributions"]')
await shot('11-dark-case-detail', false)
await page.click('button[aria-label="Switch to light mode"]')

// Analyst view: different navigation
await page.click('button[aria-label="Sign out"]')
await page.waitForSelector('#username')
await clickText('Analyst')
await clickText('Sign in')
await page.waitForSelector('nav[aria-label="Main"]')
await go('/queue', 'h1')
await shot('12-analyst-navigation', false)

await browser.close()
if (errors.length) {
  console.log(`\n${errors.length} browser errors:`)
  for (const e of [...new Set(errors)].slice(0, 20)) console.log(' -', e)
  process.exitCode = 1
} else console.log('\nNo browser errors.')
