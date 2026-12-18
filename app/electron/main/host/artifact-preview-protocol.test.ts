import assert from 'node:assert/strict'
import { pathToFileURL } from 'node:url'
import path from 'node:path'
import {
  ARTIFACT_PREVIEW_CSP,
  ARTIFACT_PREVIEW_ORIGIN,
  ARTIFACT_PREVIEW_SCHEME,
  isArtifactPreviewUrl,
} from '../../../shared/artifact-preview'
import {
  ARTIFACT_PREVIEW_PRIVILEGED_SCHEME,
  MAX_ARTIFACT_PREVIEW_BYTES,
  MAX_ARTIFACT_PREVIEW_ENTRIES,
  MAX_ARTIFACT_PREVIEW_TOTAL_BYTES,
  createArtifactPreviewStore,
  registerArtifactPreviewIpc,
  registerArtifactPreviewProtocol,
} from './artifact-preview-protocol'
import { createAppWindowRuntime, trustedRendererMediaAllowed } from './app-window'
import { store } from '../state'

// 1. Privileged scheme privileges and exact default memory caps (2 MiB/doc, 16 MiB total, 16 entries).
assert.equal(ARTIFACT_PREVIEW_PRIVILEGED_SCHEME.scheme, ARTIFACT_PREVIEW_SCHEME)
assert.deepEqual(ARTIFACT_PREVIEW_PRIVILEGED_SCHEME.privileges, {
  standard: true,
  secure: true,
  supportFetchAPI: false,
  corsEnabled: false,
  allowServiceWorkers: false,
  bypassCSP: false,
})
assert.equal(MAX_ARTIFACT_PREVIEW_BYTES, 2 * 1024 * 1024)
assert.equal(MAX_ARTIFACT_PREVIEW_TOTAL_BYTES, 16 * 1024 * 1024)
assert.equal(MAX_ARTIFACT_PREVIEW_ENTRIES, 16)

// 2. Preview store: re-sanitizes HTML/SVG, serves strict CSP, enforces UTF-8 byte & aggregate caps, releases.
{
  const previewStore = createArtifactPreviewStore({ maxEntries: 4, maxBytes: 1024, maxTotalBytes: 1600 })
  const rawHtml = '<!DOCTYPE html><html><head><title>Tetris</title></head><body><canvas id="c"></canvas><script>draw()</script><base href="https://evil.example/"></body></html>'
  const first = previewStore.create({ source: rawHtml, kind: 'html' })
  assert.equal(isArtifactPreviewUrl(first.url), true)
  assert.ok(first.url.startsWith(`${ARTIFACT_PREVIEW_ORIGIN}/`))

  const res = previewStore.resolveResponse({ method: 'GET', url: first.url })
  assert.equal(res.status, 200)
  assert.equal(res.headers['Content-Type'], 'text/html; charset=utf-8')
  assert.equal(res.headers['Content-Security-Policy'], ARTIFACT_PREVIEW_CSP)
  assert.equal(res.headers['Referrer-Policy'], 'no-referrer')
  assert.equal(res.headers['X-Content-Type-Options'], 'nosniff')
  assert.equal(res.headers['Cache-Control'], 'no-store')
  assert.doesNotMatch(res.body, /evil\.example|<base\b/i, 'Main process strips post-script <base> tags')
  assert.equal(previewStore.totalBytes(), Buffer.byteLength(res.body, 'utf8'))

  const webRes = previewStore.handleProtocolRequest({ method: 'GET', url: first.url })
  assert.equal(webRes.status, 200)
  assert.equal(webRes.headers.get('content-security-policy'), ARTIFACT_PREVIEW_CSP)

  // Non-GET, unknown token, and spoofed host URLs are rejected cleanly with default-src 'none'.
  const postRes = previewStore.resolveResponse({ method: 'POST', url: first.url })
  assert.equal(postRes.status, 405)
  assert.equal(postRes.headers['Content-Security-Policy'], "default-src 'none'")
  assert.equal(previewStore.resolveResponse({ method: 'GET', url: `${ARTIFACT_PREVIEW_ORIGIN}/${'0'.repeat(32)}` }).status, 404)
  assert.equal(previewStore.resolveResponse({ method: 'GET', url: `tf-preview://evil/${first.token}` }).status, 404)

  // Multi-byte UTF-8 enforcement: 300 4-byte emoji chars = 1200 UTF-8 bytes (> 1024 maxBytes) despite length 600.
  const multibyteOver = `<!DOCTYPE html><html><body>${'🧱'.repeat(300)}</body></html>`
  assert.ok(multibyteOver.length < 1024 && Buffer.byteLength(multibyteOver, 'utf8') > 1024)
  assert.throws(() => previewStore.create({ source: multibyteOver, kind: 'html' }), /UTF-8 byte limit/)

  // Raw input fits under 1024 bytes, but hardened output with injected CSP meta exceeds 1024 UTF-8 bytes.
  const borderOver = `<!DOCTYPE html><html><body>${'漢'.repeat(280)}</body></html>`
  assert.ok(Buffer.byteLength(borderOver, 'utf8') < 1024)
  assert.throws(() => previewStore.create({ source: borderOver, kind: 'html' }), /UTF-8 byte limit/)

  // Aggregate byte cap (1600 bytes) evicts oldest entries even when entry count is below maxEntries.
  const medium = `<!DOCTYPE html><html><body>${'漢'.repeat(110)}</body></html>`
  const second = previewStore.create({ source: medium, kind: 'html' })
  const third = previewStore.create({ source: medium, kind: 'html' })
  assert.ok(previewStore.totalBytes() <= 1600, `Aggregate bytes (${previewStore.totalBytes()}) stay within cap`)
  assert.equal(previewStore.resolveResponse({ method: 'GET', url: first.url }).status, 404, 'Oldest evicted for aggregate byte cap')
  assert.equal(previewStore.resolveResponse({ method: 'GET', url: third.url }).status, 200)

  // Release subtracts bytes immediately; clear zeroes totalBytes.
  const beforeRelease = previewStore.totalBytes()
  previewStore.release(second.token)
  assert.ok(previewStore.totalBytes() < beforeRelease)
  assert.equal(previewStore.resolveResponse({ method: 'GET', url: second.url }).status, 404)
  previewStore.clear()
  assert.equal(previewStore.size(), 0)
  assert.equal(previewStore.totalBytes(), 0)

  assert.throws(() => previewStore.create({ source: '<html></html>', kind: 'js' as any }), /html or svg/)
  assert.throws(() => previewStore.create({ source: '   ', kind: 'html' }), /required/)
}

// 3. IPC registration enforces operator security role before touching store.
{
  const previewStore = createArtifactPreviewStore()
  const channels = new Map<string, (...args: any[]) => any>()
  let roleChecks = 0
  let roleAllowed = false
  registerArtifactPreviewIpc({
    handle(channel, listener) { channels.set(channel, listener) },
    requireSecurityRole(role) {
      roleChecks++
      assert.equal(role, 'operator')
      if (!roleAllowed) throw new Error('Operator role required.')
    },
    previewStore,
  })
  assert.throws(() => channels.get('artifactPreview:create')!({}, { source: '<html></html>', kind: 'html' }), /Operator role/)
  assert.equal(previewStore.size(), 0)
  roleAllowed = true
  const session = channels.get('artifactPreview:create')!({}, { source: '<html><body><canvas></canvas></body></html>', kind: 'html' })
  assert.equal(isArtifactPreviewUrl(session.url), true)
  assert.equal(previewStore.size(), 1)
  channels.get('artifactPreview:release')!({}, session.token)
  assert.equal(previewStore.size(), 0)
  assert.equal(roleChecks, 3)
}

// 4. App-window integration: isolated preview gets ARTIFACT_PREVIEW_CSP while main window keeps script-src 'self'.
{
  class FakeWebContents {
    id = 11
    mainFrame = { url: '' }
    handlers = new Map<string, Array<(...args: any[]) => void>>()
    openHandler: ((details: { url: string }) => { action: string }) | null = null
    setWindowOpenHandler(handler: (details: { url: string }) => { action: string }) { this.openHandler = handler }
    on(name: string, handler: (...args: any[]) => void) { this.handlers.set(name, [...(this.handlers.get(name) ?? []), handler]) }
  }
  class FakeBrowserWindow {
    static latest: FakeBrowserWindow | null = null
    webContents = new FakeWebContents()
    onceHandlers = new Map<string, () => void>()
    constructor(_options: any) { FakeBrowserWindow.latest = this }
    once(name: string, handler: () => void) { this.onceHandlers.set(name, handler) }
    show() {}
    loadFile(file: string) { this.webContents.mainFrame.url = pathToFileURL(file).href }
    loadURL(url: string) { this.webContents.mainFrame.url = url }
  }

  const previewStore = createArtifactPreviewStore()
  const sessionInfo = previewStore.create({ source: '<!DOCTYPE html><html><body><canvas></canvas><script>1</script></body></html>', kind: 'html' })
  let headersHandler: ((details: any, callback: (res: any) => void) => void) | null = null
  let registeredScheme: string | null = null
  let protocolFn: ((request: any) => Response) | null = null
  const fakeSession = {
    defaultSession: {
      webRequest: { onHeadersReceived: (fn: typeof headersHandler) => { headersHandler = fn } },
      setPermissionRequestHandler: () => {},
      setPermissionCheckHandler: () => {},
      protocol: { handle: (scheme: string, fn: any) => { registeredScheme = scheme; protocolFn = fn } },
    },
  }
  const baseDir = '/Applications/TensorFold-Studio.app/Contents/Resources/app.asar/dist-electron'
  const previousDevUrl = process.env.VITE_DEV_SERVER_URL
  delete process.env.VITE_DEV_SERVER_URL
  try {
    const runtime = createAppWindowRuntime({
      BrowserWindow: FakeBrowserWindow as any,
      baseDir,
      packaged: true,
      openExternalSafely: async () => { throw new Error('blocked') },
      session: fakeSession as any,
      installPreviewProtocol: (s) => registerArtifactPreviewProtocol(s, previewStore),
    })
    runtime.createWindow()
    runtime.installSessionHardening()
    assert.equal(registeredScheme, ARTIFACT_PREVIEW_SCHEME)
    assert.equal(protocolFn!({ method: 'GET', url: sessionInfo.url }).status, 200)

    const headersFor = (url: string) => {
      let out: any
      headersHandler!({ url, responseHeaders: {} }, (res) => { out = res.responseHeaders })
      return out
    }

    const previewHeaders = headersFor(sessionInfo.url)
    assert.equal(previewHeaders['Content-Security-Policy'][0], ARTIFACT_PREVIEW_CSP)
    assert.match(previewHeaders['Content-Security-Policy'][0], /script-src 'unsafe-inline'/)
    assert.match(previewHeaders['Content-Security-Policy'][0], /connect-src 'none'/)

    const entryUrl = pathToFileURL(path.join(baseDir, '../dist/index.html')).href
    for (const nonPreview of [entryUrl, `tf-preview://evil/${sessionInfo.token}`, `${sessionInfo.url}?x=1`, 'http://127.0.0.1:5173/']) {
      const mainHeaders = headersFor(nonPreview)
      assert.match(mainHeaders['Content-Security-Policy'][0], /script-src 'self'/, `Main CSP kept for ${nonPreview}`)
      assert.match(mainHeaders['Content-Security-Policy'][0], /require-trusted-types-for 'script'/)
      assert.doesNotMatch(mainHeaders['Content-Security-Policy'][0], /script-src[^;]*'unsafe-inline'/)
    }

    const win = FakeBrowserWindow.latest!
    let prevented = false
    win.webContents.handlers.get('will-navigate')![0]({ preventDefault: () => { prevented = true } }, sessionInfo.url)
    assert.equal(prevented, true, 'Main window refuses navigation to preview URL')
    assert.deepEqual(win.webContents.openHandler!({ url: sessionInfo.url }), { action: 'deny' })
    assert.equal(trustedRendererMediaAllowed('media', { requestingUrl: sessionInfo.url, isMainFrame: false, mediaTypes: ['audio'] }, entryUrl), false)
    win.onceHandlers.get('closed')?.()
  } finally {
    store.win = null
    if (previousDevUrl != null) process.env.VITE_DEV_SERVER_URL = previousDevUrl
  }
}

console.log('Artifact preview Electron protocol, UTF-8 byte caps, CSP scoping, IPC role gate, and navigation tests passed.')
