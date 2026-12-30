// Record docs/media/step-up-to-review-queue.gif for the README: a payment in the
// demo payments app gets STEP_UP, the customer cancels the check, and the case
// appears in the dashboard's review queue.
//
// Needs the same running services as screenshots.mjs (the API in demo mode on
// port 8000, the dashboard on 5173, the demo app on 5174) and an installed
// Chromium-based browser (Edge by default; set BROWSER_PATH to use another).
//
//     node scripts/record_readme_gif.mjs
//
// Frames are captured with Playwright after each step and held for a set time,
// so the GIF shows every state without the waits in between.

import { mkdirSync, statSync, writeFileSync } from 'node:fs'
import { dirname, resolve } from 'node:path'
import { fileURLToPath } from 'node:url'
import gifenc from 'gifenc'
import pngjs from 'pngjs'
import { chromium } from 'playwright-core'

const { GIFEncoder, quantize, applyPalette } = gifenc
const { PNG } = pngjs

const DASHBOARD = process.env.DASHBOARD_URL || 'http://localhost:5173'
const DEMO_APP = process.env.DEMO_APP_URL || 'http://127.0.0.1:5174'
const BROWSER = process.env.BROWSER_PATH || 'C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe'
const MEDIA = resolve(dirname(fileURLToPath(import.meta.url)), '../../docs/media')
const OUT = `${MEDIA}/step-up-to-review-queue.gif`
const WIDTH = 1100
const HEIGHT = 700
const POINTER_STEPS = 6

const gif = GIFEncoder()
let previous = null
let pending = null
let totalMs = 0

function writePending() {
  if (!pending) return
  gif.writeFrame(pending.index, WIDTH, HEIGHT, pending.options)
  pending = null
}

function sameColour(a, b, offset) {
  return a[offset] === b[offset] && a[offset + 1] === b[offset + 1] && a[offset + 2] === b[offset + 2]
}

// Each frame after the first stores only the pixels that changed; the rest are
// transparent and show the frame before (dispose 1 keeps it on screen).
function addFrame(rgba, delay) {
  totalMs += delay
  if (!previous) {
    const palette = quantize(rgba, 256)
    pending = { index: applyPalette(rgba, palette), options: { palette, delay } }
    previous = rgba
    return
  }
  let changed = 0
  for (let offset = 0; offset < rgba.length; offset += 4) {
    if (!sameColour(rgba, previous, offset)) changed++
  }
  if (changed === 0) {
    pending.options.delay += delay
    return
  }
  writePending()
  const palette = quantize(rgba, 255)
  const index = applyPalette(rgba, palette)
  const transparentIndex = palette.length
  palette.push([0, 0, 0])
  for (let pixel = 0; pixel < index.length; pixel++) {
    if (sameColour(rgba, previous, pixel * 4)) index[pixel] = transparentIndex
  }
  pending = { index, options: { palette, delay, transparent: true, transparentIndex, dispose: 1 } }
  previous = rgba
}

async function capture(page, delay) {
  const png = PNG.sync.read(await page.screenshot())
  addFrame(png.data, delay)
}

// A small dot drawn into the page, so the GIF shows where each click lands.
async function movePointer(page, x, y) {
  await page.evaluate(([left, top]) => {
    let dot = document.getElementById('readme-pointer')
    if (!dot) {
      dot = document.createElement('div')
      dot.id = 'readme-pointer'
      const look = 'position:fixed;z-index:99999;width:22px;height:22px;margin:-11px 0 0 -11px;'
        + 'border-radius:50%;background:rgba(37,99,235,0.35);border:2px solid rgba(37,99,235,0.9);pointer-events:none'
      dot.style.cssText = look
      document.body.appendChild(dot)
    }
    dot.style.left = `${left}px`
    dot.style.top = `${top}px`
  }, [x, y])
}

async function pointAndClick(page, locator, start) {
  await locator.scrollIntoViewIfNeeded()
  const box = await locator.boundingBox()
  const target = { x: box.x + box.width / 2, y: box.y + box.height / 2 }
  for (let step = 1; step <= POINTER_STEPS; step++) {
    const share = step / POINTER_STEPS
    await movePointer(page, start.x + (target.x - start.x) * share, start.y + (target.y - start.y) * share)
    await capture(page, 60)
  }
  await capture(page, 250)
  await locator.click()
  await page.evaluate(() => document.getElementById('readme-pointer')?.remove())
  return target
}

async function showTop(page) {
  await page.waitForTimeout(400)
  await page.evaluate(() => window.scrollTo(0, 0))
}

// Runs in the page, so it takes the screen's id as an argument.
function isShown(id) {
  return !document.getElementById(id).classList.contains('hidden')
}

mkdirSync(MEDIA, { recursive: true })
const browser = await chromium.launch({ executablePath: BROWSER, headless: true })
const context = await browser.newContext({ viewport: { width: WIDTH, height: HEIGHT }, colorScheme: 'light' })

// Sign in to the dashboard first, off camera.
const dashboard = await context.newPage()
await dashboard.goto(DASHBOARD)
await dashboard.locator('button', { hasText: 'Analyst' }).first().click()
await dashboard.locator('button', { hasText: 'Sign in' }).click()
await dashboard.waitForSelector('nav[aria-label="Main"]')

// The customer's side.
const phone = await context.newPage()
await phone.goto(DEMO_APP, { waitUntil: 'networkidle' })
await phone.waitForSelector('.preset')
await capture(phone, 1200)
let pointer = { x: WIDTH - 120, y: HEIGHT - 80 }
const preset = phone.locator('.preset', { hasText: 'Unusual transfer' })
pointer = await pointAndClick(phone, preset, pointer)
await capture(phone, 900)
pointer = await pointAndClick(phone, phone.locator('#send-button'), pointer)
await capture(phone, 400)
await phone.waitForFunction(isShown, 'screen-otp', { timeout: 60000 })
await showTop(phone)
await capture(phone, 2600)
pointer = await pointAndClick(phone, phone.locator('#otp-cancel'), pointer)
await phone.waitForFunction(isShown, 'screen-result', { timeout: 60000 })
await showTop(phone)
await capture(phone, 2400)

// The analyst's side: the held payment is now a case in the review queue.
await dashboard.bringToFront()
await dashboard.goto(`${DASHBOARD}/queue`)
await dashboard.waitForSelector('tbody tr')
await dashboard.selectOption('select[aria-label="Sort"]', 'newest')
await dashboard.waitForTimeout(1500)
await capture(dashboard, 1800)
const newest = dashboard.locator('tbody tr').first()
pointer = await pointAndClick(dashboard, newest, { x: WIDTH / 2, y: HEIGHT - 60 })
await dashboard.waitForSelector('[aria-label="Feature contributions"]', { timeout: 30000 })
await dashboard.waitForTimeout(800)
await capture(dashboard, 3000)

writePending()
gif.finish()
writeFileSync(OUT, gif.bytes())
await browser.close()

const megabytes = statSync(OUT).size / 1024 / 1024
console.log(`saved ${OUT}: ${(totalMs / 1000).toFixed(1)} s, ${megabytes.toFixed(2)} MB`)
