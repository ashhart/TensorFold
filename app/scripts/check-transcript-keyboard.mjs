import assert from 'node:assert/strict'
import { createRequire } from 'node:module'

// Run against Studio's browser demo with a locally installed Playwright and Chromium.
const [url = 'http://127.0.0.1:5173/', playwright = 'playwright', executablePath] = process.argv.slice(2)
const origin = new URL(url)
assert.ok(['127.0.0.1', 'localhost'].includes(origin.hostname), 'Use a loopback Studio demo URL')
let chromium
try {
  ({ chromium } = createRequire(import.meta.url)(playwright))
} catch (error) {
  throw new Error('Could not load Playwright. Pass the absolute path to its module as the second argument. See app/README.md.', { cause: error })
}
const browser = await chromium.launch({ executablePath })

try {
  const page = await browser.newPage({ viewport: { width: 1280, height: 900 } })
  await page.route('**/*', route => new URL(route.request().url()).origin === origin.origin ? route.continue() : route.abort())
  await page.goto(origin.href, { waitUntil: 'domcontentloaded', timeout: 90_000 })
  const fixture = count => page.evaluate(async ({ count, chat }) => {
    const { useStore } = await import('/src/lib/store.ts')
    const state = useStore.getState()
    const timeline = Array.from({ length: count }, (_, index) => ({
      id: `keyboard-fixture-${index}`, kind: 'notice', text: `Synthetic transcript line ${index}`, createdAt: index + 1,
    }))
    useStore.setState({ threads: [{ ...chat, incognito: true, timeline }, ...state.threads.filter(row => row.id !== chat.id)] })
  }, { count, chat })

  const scroller = page.locator('div.scroll-thin.overflow-y-auto.select-text')
  const exportButton = page.getByRole('button', { name: 'Export readable text', exact: true })
  const composer = page.getByRole('textbox', { name: 'Message composer', exact: true })
  await page.locator('#root > *').first().waitFor({ state: 'attached' })
  const chat = await page.evaluate(async () => {
    const { useStore } = await import('/src/lib/store.ts')
    await useStore.getState().newChat()
    const { threads, view } = useStore.getState()
    const thread = threads.find(thread => thread.id === view.id)
    if (!thread) throw new Error('Studio demo did not create the chat')
    useStore.setState({ threads: threads.filter(row => row.id !== thread.id) })
    return thread
  })
  await page.getByRole('heading', { name: 'Conversation unavailable' }).waitFor()
  await fixture(35)
  await page.getByText('Synthetic transcript line 0', { exact: true }).waitFor()
  assert.ok(await scroller.evaluate(node => node.scrollHeight > node.clientHeight), 'The long fixture must overflow')
  assert.equal(await scroller.getAttribute('tabindex'), '0', 'The scroller must have an explicit tab stop')
  await exportButton.focus()
  await page.keyboard.press('Tab')
  assert.equal(await scroller.evaluate(node => node === document.activeElement), true, 'Tab reaches the transcript')
  assert.equal(await scroller.evaluate(node => getComputedStyle(node).outlineStyle), 'solid', 'Keyboard focus has a visible outline')
  await page.keyboard.press('Home')
  await page.waitForFunction(() => document.activeElement.scrollTop === 0)
  await page.keyboard.press('PageDown')
  await page.waitForFunction(() => document.activeElement.scrollTop > 0)
  await page.keyboard.press('Tab')
  assert.equal(await composer.evaluate(node => node === document.activeElement), true, 'Tab continues to the composer')

  await fixture(0)
  await page.getByText('Synthetic transcript line 0', { exact: true }).waitFor({ state: 'hidden' })
  assert.ok(await scroller.evaluate(node => node.scrollHeight <= node.clientHeight), 'The empty fixture must fit')
  await scroller.and(page.locator('[tabindex="-1"]')).waitFor()
  await exportButton.focus()
  await page.keyboard.press('Tab')
  assert.equal(await scroller.evaluate(node => !node.contains(document.activeElement)), true, 'Tab skips the empty transcript')
  console.log('Desktop transcript keyboard check passed for overflowing and empty conversations')
} finally {
  await browser.close()
}
