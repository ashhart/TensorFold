/** Runs in the page: uses its controls for what the check asks and posts what the page showed. */

export const LANES = ['wasm', 'webgpu', 'native', 'relay']
export const CHECKS = ['arithmetic', 'rows', 'state', 'wasm', 'webgpu', 'relay']

const pause = () => new Promise((resolve) => setTimeout(resolve, 20))

export async function drive({ document, location, fetch, navigator }) {
  const at = (id) => document.getElementById(id)
  const text = (id) => at(id).textContent
  const post = async (seen) => (await fetch('report', { method: 'POST', body: JSON.stringify(seen) })).json()
  while (at('file').disabled) await pause()
  const { vendor, architecture, description } = (await navigator.gpu?.requestAdapter())?.info ?? {}
  const gpu = [vendor, architecture, description].filter(Boolean).join(' ')
  let next = await post({ agent: navigator.userAgent, gpu })
  while (next.request) {
    for (const [id, value] of Object.entries(next.request)) at(id).value = value
    at('run').click()
    while (!at('stop').disabled) await pause()
    next = await post({
      model: text('model'), message: text('message'),
      badge: { level: at('badge').dataset.level, text: `${text('badge-title')}: ${text('badge-detail')}` },
      lanes: Object.fromEntries(LANES.map((lane) => (
        [lane, { note: text(`${lane}-note`), hash: text(`${lane}-hash`) }]))),
      checks: Object.fromEntries(CHECKS.map((name) => (
        [name, { state: at(`check-${name}`).dataset.state, text: text(`check-${name}-text`) }]))),
    })
  }
  if (next.page) location.assign(next.page)
  else at(next.passed ? 'badge-detail' : 'message').textContent = next.verdict
}

if (typeof document !== 'undefined') drive(window)
