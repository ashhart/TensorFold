/** Stands in for a browser: loads a page over HTTP, then runs pocket.js and the check's driver on fakes. */
import { Pocket } from '../../pocket/pocket.js'
import { drive } from './browser_driver.js'
import { fakeGpu } from './fake_gpu.mjs'
import { fakeDocument } from './fake_page.mjs'

/** Follows a module's imports. Like a browser, it refuses a script that does not come as JavaScript. */
async function loadModule(url, seen) {
  if (seen.has(url.href)) return
  seen.add(url.href)
  const response = await fetch(url)
  const type = response.headers.get('content-type')
  if (!response.ok || type !== 'text/javascript') throw new Error(`${url.pathname} came as ${response.status} ${type}`)
  for (const [, path] of (await response.text()).matchAll(/^import .* from '(\.[^']+)'/gm)) {
    await loadModule(new URL(path, url), seen)
  }
}

/** Opens `address` and every page the driver goes on to. `alter` can change a file's text on its way in. */
export async function visit(address, { gpu = fakeGpu(), alter = (_name, text) => text } = {}) {
  for (let to = address; to;) {
    const response = await fetch(to)
    const base = response.url
    const html = await response.text()
    to = null
    const seen = new Set()
    for (const [, source] of html.matchAll(/<script type="module" src="([^"]+)">/g)) {
      await loadModule(new URL(source, base), seen)
    }
    const load = async (name, options) => {
      const file = await fetch(new URL(name, base), options)
      const text = file.text.bind(file)
      return Object.assign(file, { text: async () => alter(name, await text()) })
    }
    const document = fakeDocument(html)
    const location = { origin: new URL(base).origin, assign: (path) => { to = new URL(path, base).href } }
    new Pocket({ document, location, fetch: load, gpu, WebSocket }).start()
    await drive({ document, location, fetch: load, navigator: { userAgent: 'a stand-in', gpu } })
  }
}
