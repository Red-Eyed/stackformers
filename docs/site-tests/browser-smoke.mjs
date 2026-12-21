import assert from 'node:assert/strict'
import { once } from 'node:events'
import { readdir, readFile } from 'node:fs/promises'
import { createServer } from 'node:http'
import { extname, relative, resolve } from 'node:path'
import { fileURLToPath } from 'node:url'
import { chromium } from 'playwright-core'

const base = '/stackformers/'
const dist = fileURLToPath(new URL('../.vitepress/dist/', import.meta.url))
const mimeTypes = {
  '.html': 'text/html',
  '.css': 'text/css',
  '.js': 'text/javascript',
  '.json': 'application/json',
  '.svg': 'image/svg+xml',
  '.woff2': 'font/woff2',
}

const server = createServer(async (request, response) => {
  const { pathname } = new URL(request.url, 'http://localhost')
  if (!pathname.startsWith(base)) return response.writeHead(404).end()
  const suffix = pathname.endsWith('/') ? 'index.html' : ''
  const file = resolve(dist, pathname.slice(base.length) + suffix)
  if (relative(dist, file).startsWith('..')) return response.writeHead(404).end()
  try {
    const content = await readFile(file)
    response.writeHead(200, { 'Content-Type': mimeTypes[extname(file)] ?? 'application/octet-stream' })
    response.end(content)
  } catch (error) {
    response.writeHead(error.code === 'ENOENT' ? 404 : 500).end()
  }
})

server.listen(0, '127.0.0.1')
await once(server, 'listening')
const site = new URL(base, 'http://127.0.0.1:' + server.address().port)
let browser

try {
  browser = await chromium.launch(process.env.CHROME_BIN
    ? { executablePath: process.env.CHROME_BIN }
    : { channel: 'chrome' })
  const page = await browser.newPage()
  const errors = []
  page.on('pageerror', error => errors.push(error.message))
  page.on('response', response => {
    if (response.url().startsWith(site.href) && response.status() >= 400) {
      errors.push(response.status() + ' ' + response.url())
    }
  })
  const visit = async (path = '') => {
    const response = await page.goto(new URL(path, site).href)
    assert.ok(response?.ok(), 'Page must load: ' + path)
  }
  const summary = () => page.locator('.demo-summary').first().innerText()
  const slider = name => page.getByRole('slider', { name, exact: true })

  await page.setViewportSize({ width: 390, height: 900 })
  await visit()
  const homepage = page.getByRole('main')
  await homepage.getByRole('heading', { name: 'Experimental comparisons' }).waitFor()
  assert.ok(await page.evaluate(() => document.documentElement.scrollWidth <= window.innerWidth),
    'The research homepage fits a narrow viewport')
  await homepage.getByRole('link', { name: 'research checklist', exact: true }).click()
  await page.getByRole('heading', { name: 'Design an operator ablation' }).waitFor()
  await visit()
  await homepage.getByRole('link', { name: 'Visual concept guide', exact: true }).click()
  await page.getByRole('heading', { name: 'Visual concept guide' }).waitFor()
  await page.getByRole('heading', { name: 'Live walkthroughs' }).waitFor()
  await page.setViewportSize({ width: 1280, height: 800 })

  const pages = (await readdir(dist + 'concepts')).filter(name => name.endsWith('.html') && name !== 'index.html')
  assert.ok(pages.length > 0, 'The build must contain concept pages')
  for (const file of pages) {
    await visit('concepts/' + file)
    await page.locator('main h1').waitFor()
    assert.ok(await page.locator('main .demo').count(), 'Missing visualization on ' + file)
  }

  await page.setViewportSize({ width: 390, height: 900 })
  await visit('concepts/sequence-packing.html')
  assert.match(await summary(), /6 of 9 slots/)
  await slider('Sequence B').press('ArrowRight')
  assert.match(await summary(), /7 of 9 slots/)
  await page.getByRole('button', { name: 'Reset' }).click()
  assert.match(await summary(), /6 of 9 slots/)
  const fits = await page.evaluate(() => document.documentElement.scrollWidth <= window.innerWidth)
  assert.ok(fits, 'The packing page fits a narrow viewport')

  await visit('concepts/attention-masks.html')
  assert.match(await summary(), /15 visible pairs/)
  await page.getByRole('combobox', { name: 'Visibility' }).selectOption('bidirectional')
  assert.match(await summary(), /25 visible pairs/)

  await visit('concepts/grouped-query-attention.html')
  await page.getByRole('combobox', { name: 'Query heads' }).selectOption('12')
  await page.getByRole('combobox', { name: 'K/V heads' }).selectOption('3')
  assert.match(await summary(), /4 queries per K\/V head.*3 of 12/)
  await page.getByRole('button', { name: 'Reset' }).click()
  assert.match(await summary(), /2 of 8/)

  await visit('concepts/directional-rope.html')
  await slider('Δx').press('Home')
  await slider('Δx').press('ArrowRight')
  assert.match(await summary(), /at \(-2, 1\)/)

  await visit('concepts/normalization.html')
  await slider('Shared offset').press('ArrowRight')
  assert.match(await page.getByRole('row', { name: 'Input' }).first().innerText(), /-1.50/)

  await visit('concepts/dyt-derf.html')
  const alpha = await page.locator('canvas').evaluate(canvas => canvas.getContext('2d').getImageData(0, 0, 1, 1).data[3])
  assert.equal(alpha, 255)
  await slider('Scale α').press('ArrowRight')
  assert.match(await summary(), /DyT\(1\) = 0.800/)

  await visit('concepts/kv-cache.html')
  await page.getByRole('button', { name: 'Decode one token' }).click()
  assert.match(await summary(), /1 of 5 slots valid/)
  await page.getByRole('combobox', { name: 'Cache layout' }).selectOption('growing')
  assert.match(await summary(), /1 of 1 slots valid/)

  await visit('concepts/spatial-pooling.html')
  assert.match(await summary(), /Aligned 4 × 6.*Output 2 × 2/s)
  await slider('Query columns per window').press('ArrowRight')
  assert.match(await summary(), /Output 2 × 4/)

  await visit('concepts/morton-order.html')
  assert.match(await summary(), /0, 1, 2, 3/)
  await page.getByRole('combobox', { name: 'Storage order' }).selectOption('row')
  assert.match(await summary(), /0, 1, 4, 5/)

  await visit('concepts/attention-sinks.html')
  await slider('Sink logit').press('End')
  assert.match(await summary(), /11.9%/)

  await visit('concepts/output-gates.html')
  await slider('Gate logit').press('End')
  assert.match(await summary(), /98.2%/)

  await visit('concepts/attention-residuals.html')
  await slider('Branch 1 logit').press('Home')
  await slider('Branch 2 logit').press('Home')
  assert.match(await summary(), /-0.920/)

  assert.deepEqual(errors, [])
  console.log('Browser smoke passed for ' + pages.length + ' visual concept pages.')
} finally {
  await browser?.close()
  server.close()
}
