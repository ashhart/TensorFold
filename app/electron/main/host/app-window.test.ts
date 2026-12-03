import assert from 'node:assert/strict'
import { pathToFileURL } from 'node:url'
import path from 'node:path'
import { createAppWindowRuntime, devRendererUrl, trustedRendererMediaAllowed } from './app-window'
import { store } from '../state'

class FakeWebContents {
  id = 7
  mainFrame = { url: '' }
  handlers = new Map<string, Array<(...args: any[]) => void>>()
  openHandler: ((details: { url: string }) => { action: string }) | null = null

  setWindowOpenHandler(handler: (details: { url: string }) => { action: string }) { this.openHandler = handler }
  on(name: string, handler: (...args: any[]) => void) {
    this.handlers.set(name, [...(this.handlers.get(name) ?? []), handler])
  }
}

class FakeBrowserWindow {
  static latest: FakeBrowserWindow | null = null
  static all: FakeBrowserWindow[] = []
  webContents = new FakeWebContents()
  onceHandlers = new Map<string, () => void>()
  loadedFile: string | null = null
  loadedUrl: string | null = null

  constructor(readonly options: import('electron').BrowserWindowConstructorOptions) { FakeBrowserWindow.latest = this; FakeBrowserWindow.all.push(this) }
  once(name: string, handler: () => void) { this.onceHandlers.set(name, handler) }
  show() {}
  loadFile(file: string) {
    this.loadedFile = file
    this.webContents.mainFrame.url = pathToFileURL(file).href
  }
  loadURL(url: string) {
    this.loadedUrl = url
    this.webContents.mainFrame.url = url
  }
}

const previousDevUrl = process.env.VITE_DEV_SERVER_URL
delete process.env.VITE_DEV_SERVER_URL
try {
  const baseDir = '/Applications/TensorFold-Studio.app/Contents/Resources/app.asar/dist-electron'
  let closed = 0
  const runtime = createAppWindowRuntime({
    BrowserWindow: FakeBrowserWindow as any,
    baseDir,
    openExternalSafely: async () => {},
    session: {} as any,
    onWindowClosed: () => { closed++ },
  })
  runtime.createWindow()
  const win = FakeBrowserWindow.latest!
  const entry = path.join(baseDir, '../dist/index.html')
  const entryUrl = pathToFileURL(entry).href
  assert.equal(win.loadedFile, entry)

  for (const eventName of ['will-navigate', 'will-redirect']) {
    const guard = win.webContents.handlers.get(eventName)?.[0]
    assert.ok(guard, `${eventName} guard is installed`)
    let prevented = false
    guard!({ preventDefault: () => { prevented = true } }, entryUrl)
    assert.equal(prevented, false, `${eventName} permits only the exact app entry`)
    guard!({ preventDefault: () => { prevented = true } }, 'file:///tmp/rogue.html')
    assert.equal(prevented, true, `${eventName} blocks another file URL`)
    prevented = false
    guard!({ preventDefault: () => { prevented = true } }, `${entryUrl}?unexpected=1`)
    assert.equal(prevented, true, `${eventName} blocks a modified entry URL`)
  }

  const firstWindow = win
  runtime.createWindow()
  const replacement = FakeBrowserWindow.latest!
  assert.notEqual(replacement, firstWindow)
  firstWindow.onceHandlers.get('closed')?.()
  assert.equal(store.win, replacement as any, 'a late close from an older window cannot clear its replacement')
  assert.equal(closed, 0, 'an older window cannot tear down lifecycle state owned by its replacement')
  replacement.onceHandlers.get('closed')?.()
  assert.equal(store.win, null, 'closing the current window clears the shared BrowserWindow reference')
  assert.equal(closed, 1, 'current window close runs the lifecycle teardown hook')
} finally {
  store.win = null
  if (previousDevUrl == null) delete process.env.VITE_DEV_SERVER_URL
  else process.env.VITE_DEV_SERVER_URL = previousDevUrl
}

// A packaged app ignores VITE_DEV_SERVER_URL: that URL would become the trusted renderer for every IPC channel.
{
  const env = { VITE_DEV_SERVER_URL: 'http://127.0.0.1:5173/' }
  assert.equal(devRendererUrl(true, env), null, 'a packaged build never trusts a dev-server URL')
  assert.equal(devRendererUrl(false, env), 'http://127.0.0.1:5173/', 'a dev build still loads its dev server')
  assert.equal(devRendererUrl(false, {}), null)

  const baseDir = '/Applications/TensorFold-Studio.app/Contents/Resources/app.asar/dist-electron'
  const entry = path.join(baseDir, '../dist/index.html')
  const saved = process.env.VITE_DEV_SERVER_URL
  process.env.VITE_DEV_SERVER_URL = 'http://attacker.invalid/'
  try {
    for (const packaged of [true, undefined]) {
      createAppWindowRuntime({ BrowserWindow: FakeBrowserWindow as any, baseDir, openExternalSafely: async () => {}, session: {} as any, packaged }).createWindow()
      const win = FakeBrowserWindow.latest!
      assert.equal(win.loadedUrl, null, 'a packaged window never loads the URL from its environment')
      assert.equal(win.loadedFile, entry, 'a packaged window loads the page it shipped with')
      const guard = win.webContents.handlers.get('will-navigate')?.[0]
      let prevented = false
      guard!({ preventDefault: () => { prevented = true } }, 'http://attacker.invalid/')
      assert.equal(prevented, true, 'navigation to the environment URL is blocked')
      win.onceHandlers.get('closed')?.()
    }
    createAppWindowRuntime({ BrowserWindow: FakeBrowserWindow as any, baseDir, openExternalSafely: async () => {}, session: {} as any, packaged: false }).createWindow()
    assert.equal(FakeBrowserWindow.latest!.loadedUrl, 'http://attacker.invalid/', 'only an unpackaged build honours the variable')
    FakeBrowserWindow.latest!.onceHandlers.get('closed')?.()
  } finally {
    store.win = null
    if (saved == null) delete process.env.VITE_DEV_SERVER_URL
    else process.env.VITE_DEV_SERVER_URL = saved
  }
}

// A cancelled load is not a failure: Electron reports ERR_ABORTED as -3 when the app replaces a load.
{
  const baseDir = '/Applications/TensorFold-Studio.app/Contents/Resources/app.asar/dist-electron'
  const failures: string[] = []
  const runtime = createAppWindowRuntime({
    BrowserWindow: FakeBrowserWindow as any,
    baseDir,
    openExternalSafely: async () => {},
    session: {} as any,
    onRendererFailure: (detail: string) => { failures.push(detail) },
  })
  runtime.createWindow()
  const fail = FakeBrowserWindow.latest!.webContents.handlers.get('did-fail-load')?.[0]
  assert.ok(fail, 'the did-fail-load handler is installed')
  fail({}, -3, 'ERR_ABORTED', 'app://index.html', true)
  assert.deepEqual(failures, [], 'an aborted load is not a renderer failure')
  fail({}, -6, 'ERR_FILE_NOT_FOUND', 'app://index.html', true)
  assert.equal(failures.length, 1, 'a real load failure is reported')
  fail({}, -6, 'ERR_FILE_NOT_FOUND', 'app://frame.html', false)
  assert.equal(failures.length, 1, 'a child frame failure is not reported')
}

// Permission policy: getUserMedia audio is available to the exact trusted renderer and
// nothing else. Exercise both Electron handlers because Chromium consults both.
{
  const baseDir = '/Applications/TensorFold-Studio.app/Contents/Resources/app.asar/dist-electron'
  let requestHandler: ((contents: any, permission: string, callback: (allowed: boolean) => void, details: any) => void) | null = null
  let checkHandler: ((contents: any, permission: string, origin: string, details: any) => boolean) | null = null
  let headersHandler: ((details: any, callback: (result: any) => void) => void) | null = null
  const fakeSession = {
    defaultSession: {
      webRequest: { onHeadersReceived: (handler: typeof headersHandler) => { headersHandler = handler } },
      setPermissionRequestHandler: (handler: typeof requestHandler) => { requestHandler = handler },
      setPermissionCheckHandler: (handler: typeof checkHandler) => { checkHandler = handler },
    },
  }
  const runtime = createAppWindowRuntime({
    BrowserWindow: FakeBrowserWindow as any,
    baseDir,
    openExternalSafely: async () => {},
    session: fakeSession as any,
  })
  runtime.createWindow()
  runtime.installSessionHardening()
  let hardenedHeaders: any
  headersHandler!({ responseHeaders: {} }, (result) => { hardenedHeaders = result.responseHeaders })
  assert.deepEqual(hardenedHeaders['Referrer-Policy'], ['no-referrer'])
  assert.match(hardenedHeaders['Content-Security-Policy'][0], /require-trusted-types-for 'script'/)
  const contents = FakeBrowserWindow.latest!.webContents
  const entryUrl = pathToFileURL(path.join(baseDir, '../dist/index.html')).href
  const request = (target: any, permission: string, details: any) => {
    let allowed: boolean | null = null
    requestHandler!(target, permission, (next) => { allowed = next }, details)
    return allowed
  }

  assert.equal(request(contents, 'media', { requestingUrl: entryUrl, isMainFrame: true, mediaTypes: ['audio'] }), true, 'trusted main-frame microphone request is granted')
  assert.equal(request(contents, 'media', { requestingUrl: 'file:///tmp/rogue.html', isMainFrame: true, mediaTypes: ['audio'] }), false, 'another file URL is denied')
  assert.equal(request(contents, 'media', { requestingUrl: entryUrl, isMainFrame: false, mediaTypes: ['audio'] }), false, 'child-frame microphone request is denied')
  assert.equal(request(contents, 'media', { requestingUrl: entryUrl, isMainFrame: true, mediaTypes: ['video'] }), false, 'camera access remains denied')
  assert.equal(request(contents, 'notifications', { requestingUrl: entryUrl, isMainFrame: true }), false, 'unrelated permissions remain denied')
  assert.equal(request(new FakeWebContents(), 'media', { requestingUrl: entryUrl, isMainFrame: true, mediaTypes: ['audio'] }), false, 'unregistered WebContents is denied')

  assert.equal(checkHandler!(contents, 'media', 'file://', { requestingUrl: entryUrl, isMainFrame: true, mediaType: 'audio' }), true, 'permission check accepts trusted audio')
  assert.equal(checkHandler!(contents, 'media', 'file://', { requestingUrl: `${entryUrl}?changed=1`, isMainFrame: true, mediaType: 'audio' }), false, 'permission check denies modified entry URL')
  assert.equal(checkHandler!(contents, 'media', 'file://', { requestingUrl: entryUrl, isMainFrame: true, mediaType: 'video' }), false, 'permission check denies video')
}

assert.equal(trustedRendererMediaAllowed('media', { requestingUrl: 'http://127.0.0.1:5173/', isMainFrame: true, mediaTypes: ['audio'] }, 'http://127.0.0.1:5173/'), true)
assert.equal(trustedRendererMediaAllowed('media', { requestingUrl: 'http://127.0.0.1:5173/other', isMainFrame: true, mediaTypes: ['audio'] }, 'http://127.0.0.1:5173/'), false)

// Exercise the actual BrowserWindow options across desktop platforms without Electron.
const platformDescriptor = Object.getOwnPropertyDescriptor(process, 'platform')!
try {
  for (const platform of ['linux', 'darwin', 'win32']) {
    Object.defineProperty(process, 'platform', { ...platformDescriptor, value: platform })
    const runtime = createAppWindowRuntime({
      BrowserWindow: FakeBrowserWindow as any,
      baseDir: '/fixture/dist-electron',
      openExternalSafely: async () => {},
      session: {} as any,
    })
    runtime.createWindow()
    const win = FakeBrowserWindow.latest!
    assert.equal(win.options.titleBarStyle, platform === 'darwin' ? 'hiddenInset' : 'default')
    assert.notEqual(win.options.frame, false, 'native frame must not be disabled')
    assert.equal(win.options.titleBarOverlay, undefined, 'no custom window-control overlay')
    assert.deepEqual(win.options.trafficLightPosition, platform === 'darwin' ? { x: 18, y: 22 } : undefined)
    assert.equal(win.options.backgroundColor, platform === 'darwin' ? '#00000000' : '#111216')
    assert.equal(win.options.vibrancy, platform === 'darwin' ? 'under-window' : undefined)
    assert.deepEqual(win.options.webPreferences, {
      preload: '/fixture/dist-electron/preload.js', contextIsolation: true, nodeIntegration: false, sandbox: true,
    }, 'native chrome does not change renderer isolation')
    win.onceHandlers.get('closed')?.()
  }
} finally {
  Object.defineProperty(process, 'platform', platformDescriptor)
  store.win = null
}

{
  // A link the choke point refuses is still denied as a popup, and the refusal is logged, not swallowed.
  const warnings: unknown[][] = []
  const warn = console.warn
  console.warn = (...args: unknown[]) => { warnings.push(args) }
  try {
    const opened: string[] = []
    createAppWindowRuntime({
      BrowserWindow: FakeBrowserWindow as any,
      baseDir: '/fixture/dist-electron',
      openExternalSafely: async (url) => { if (!url.startsWith('https:')) throw new Error('Blocked unsafe external URL.'); opened.push(url) },
      session: {} as any,
    }).createWindow()
    const open = FakeBrowserWindow.latest!.webContents.openHandler!
    assert.deepEqual(open({ url: 'file:///etc/passwd' }), { action: 'deny' })
    assert.deepEqual(open({ url: 'https://example.com/docs' }), { action: 'deny' })
    await new Promise((resolve) => setTimeout(resolve, 0))
    assert.deepEqual(opened, ['https://example.com/docs'])
    assert.equal(warnings.length, 1, 'only the refused link is logged')
    assert.match(warnings[0].join(' '), /\[window\] a link was not opened: file:\/\/\/etc\/passwd Blocked unsafe external URL\./)
  } finally {
    console.warn = warn
    FakeBrowserWindow.latest?.onceHandlers.get('closed')?.()
    store.win = null
  }
}

console.log('app window navigation + media permission trust + native chrome tests passed')
