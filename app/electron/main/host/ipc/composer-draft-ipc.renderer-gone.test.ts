import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import path from 'node:path'
import ts from 'typescript'
import * as crypto from 'node:crypto'

let drained = 0
const imports: Record<string, unknown> = {
  'node:crypto': crypto,
  '../../../../shared/composer-drafts': { validateComposerDraftScope: (scope: unknown) => scope },
  '../../../../shared/assistant-drafts': {},
  '../../../agent/connector-source-binding': {},
  '../../../store/composer-drafts': { drainComposerDraftWrites: async () => { drained++ } },
  '../../state': { store: {} },
  '../audit': { requireSecurityRole() {} },
  '../ipc': { handle() {} },
}
const module = { exports: {} as any }
const compiled = ts.transpileModule(readFileSync(path.join(process.cwd(), 'electron/main/host/ipc/composer-draft-ipc.ts'), 'utf8'), { compilerOptions: { target: ts.ScriptTarget.ES2022, module: ts.ModuleKind.CommonJS } }).outputText
new Function('require', 'module', 'exports', compiled)((id: string) => imports[id], module, module.exports)
const { observeComposerDraftRenderer, requestRendererDraftFlush } = module.exports

function renderer() {
  const listeners = new Map<string, (...args: any[]) => void>()
  const sent: string[] = []
  const sender = { isDestroyed: () => false, getURL: () => 'file:///synthetic-app/index.html', on(event: string, listener: (...args: any[]) => void) { listeners.set(event, listener); return sender }, send(_channel: string, id: string) { sent.push(id) } }
  observeComposerDraftRenderer(sender)
  return { sender, sent, emit: (event: string, ...args: unknown[]) => listeners.get(event)?.(...args) }
}

// A loaded renderer that is alive still has to acknowledge the flush.
const live = renderer()
await assert.rejects(() => requestRendererDraftFlush(live.sender, 5), /could not confirm/)

// After the renderer process crashed, close and quit no longer wait for an acknowledgement that cannot come.
const crashed = renderer()
crashed.emit('render-process-gone', {}, { reason: 'crashed', exitCode: 139 })
await requestRendererDraftFlush(crashed.sender, 5)
assert.equal(crashed.sent.length, 0, 'no flush request goes to a dead renderer')

// A flush already waiting when the renderer dies settles instead of timing out.
const dying = renderer()
const waiting = requestRendererDraftFlush(dying.sender, 60_000)
assert.equal(dying.sent.length, 1)
dying.emit('render-process-gone', {}, { reason: 'oom', exitCode: null })
await waiting
assert.equal(drained, 2, 'queued draft writes are still drained before closing')

// A reload starts a new renderer, which must acknowledge again.
dying.emit('did-start-navigation', {}, 'file:///synthetic-app/index.html', false, true)
await assert.rejects(() => requestRendererDraftFlush(dying.sender, 5), /could not confirm/)
console.log('PASS a crashed renderer no longer blocks window close and quit on a draft flush acknowledgement')
