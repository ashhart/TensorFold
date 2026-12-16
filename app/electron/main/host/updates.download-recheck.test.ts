import assert from 'node:assert/strict'
import { constants, readFileSync } from 'node:fs'
import { createRequire } from 'node:module'
import ts from 'typescript'

const requireBuiltin = createRequire(import.meta.url)
const source = readFileSync(new URL('./updates.ts', import.meta.url), 'utf8')
const compiled = ts.transpileModule(source, {
  compilerOptions: { target: ts.ScriptTarget.ES2022, module: ts.ModuleKind.CommonJS, esModuleInterop: true },
}).outputText

const deferred = <T>() => { let resolve!: (value: T) => void; const promise = new Promise<T>(done => { resolve = done }); return { promise, resolve } }
const feed = 'https://synthetic.invalid/feed'
const available = (version: string) => ({
  state: 'available', currentVersion: '1.0.0', latestVersion: version, feedUrl: feed, signatureVerified: true, error: null,
  automaticUpdate: { arch: 'universal', zipUrl: `https://synthetic.invalid/${version}.zip`, checksum: { algorithm: 'sha256', value: 'ab'.repeat(32) } },
})
const store: any = { settings: { autoCheckUpdates: false }, updateStatus: available('1.1.0') }
const downloads: string[] = []
let codesignGate: Promise<void> | null = null
let feedResult = deferred<any>()
const imports: Record<string, unknown> = {
  electron: { app: { getVersion: () => '1.0.0', isPackaged: true }, autoUpdater: {}, shell: {} },
  'node:fs': { constants, promises: { access: async () => {}, readFile: async () => { throw Object.assign(new Error('absent'), { code: 'ENOENT' }) } } },
  'node:child_process': {
    execFile: (_file: string, _args: string[], _options: unknown, done: (error: Error | null, value?: unknown) => void) => {
      void (codesignGate ?? Promise.resolve()).then(() => done(null, { stdout: 'Authority=Synthetic', stderr: '' }))
    },
  },
  '../../../build/release-trust.json': { macos: {} },
  '../../agent/update-checker': {
    emptyUpdateStatus: () => ({ state: 'idle' }),
    checkingUpdateStatus: () => ({ state: 'checking' }),
    checkUpdateFeed: () => feedResult.promise,
  },
  '../../agent/update-feed': { resolveUpdateFeedUrl: () => feed },
  '../../agent/security': { assertUpdateFeedUrl: () => {}, auditPreview: (value: unknown) => String(value) },
  '../../store': { vontraPath: (...parts: string[]) => ['/synthetic-root', ...parts].join('/'), writeJson: async () => {} },
  '../state': { store },
  './audit': { auditEvent: async () => {}, requireSecurityRole: () => {} },
  '../../agent/update-download': {
    downloadVerifiedUpdate: async (input: { downloadUrl: string }) => { downloads.push(input.downloadUrl); return { sha256: 'ab'.repeat(32), bytes: 3, path: '/synthetic-root/updates/a.zip' } },
    reverifyDownloadedUpdate: async (download: unknown) => download,
  },
  '../../agent/update-trust': { updateTrustRootPublicKey: () => '', VONTRA_UPDATE_TRUST_ROOT_ID: 'synthetic-root' },
  '../../agent/update-install': { assertPinnedMacSignature: () => {} },
  './ipc': {},
  './update-profile': { privateUpdateRelaunchProfile: () => null },
}
const fakeProcess = { platform: 'darwin', arch: 'arm64', execPath: '/Applications/TensorFold.app/Contents/MacOS/TensorFold', env: {} }
const loaded = { exports: {} as typeof import('./updates') }
new Function('require', 'module', 'exports', 'process', compiled)((id: string) => {
  if (Object.hasOwn(imports, id)) return imports[id]
  if (id.startsWith('node:')) return requireBuiltin(id)
  throw new Error(`Unexpected updater import ${id}`)
}, loaded, loaded.exports, fakeProcess)
const { downloadAppUpdate, checkForAppUpdate, configureUpdateInstallSafety } = loaded.exports
configureUpdateInstallSafety({ assertIdle() {} } as any)

const codesign = deferred<void>()
codesignGate = codesign.promise
const download = downloadAppUpdate()
const check = checkForAppUpdate()
assert.equal(store.updateStatus.state, 'checking', 'precondition: a check starts while the download waits for codesign')
codesignGate = null
codesign.resolve()
assert.deepEqual(await download, { ok: false }, 'a download whose status was replaced during codesign is refused')
assert.deepEqual(downloads, [], 'nothing is downloaded from the replaced status')
assert.equal(store.updateStatus.state, 'checking', 'the running check keeps its state')

feedResult.resolve(available('1.2.0'))
assert.equal((await check).latestVersion, '1.2.0')
assert.deepEqual(await downloadAppUpdate(), { ok: true })
assert.deepEqual(downloads, ['https://synthetic.invalid/1.2.0.zip'], 'the next download uses the current status')
assert.equal(store.updateStatus.state, 'ready')
assert.equal(store.updateStatus.latestVersion, '1.2.0')
console.log('PASS update download: a status replaced while codesign runs is not downloaded or overwritten')
