import assert from 'node:assert/strict'
import { promises as fs } from 'node:fs'
import os from 'node:os'
import path from 'node:path'
import { createJiti } from 'jiti'

// The real terminal runtime and the real role check (audit.ts reads VONTRA_SECURITY_ROLE): only Electron's IPC
// registry, the window, the PTY, the CLI list, the planning guard and the session file are stand-ins.
const tmp = await fs.mkdtemp(path.join(os.tmpdir(), 'tensorfold-terminal-push-'))
const key = '__tensorfoldTerminalPushFixture'
const state = {
  sent: [] as Array<[string, any]>,
  handlers: new Map<string, (...args: any[]) => any>(),
  data: null as null | ((chunk: string) => void),
  home: tmp,
  store: {
    win: { webContents: { isDestroyed: () => false, send: (channel: string, payload: unknown) => { state.sent.push([channel, payload]) } } },
    projects: [{ id: 'p1', name: 'Synthetic project', cwd: tmp }],
    cliSessions: [] as unknown[],
    settings: { providers: [], cliToolOverrides: {} },
  },
}
;(globalThis as any)[key] = state
const previous = { role: process.env.VONTRA_SECURITY_ROLE, shell: process.env.SHELL }
try {
  process.env.SHELL = '/bin/sh'
  const fixture = path.join(tmp, 'fixture.mjs')
  await fs.writeFile(fixture, `
const f=globalThis.${key};
export const store=f.store;
export const handle=(channel,cb)=>f.handlers.set(channel,cb);
export const saveCliSessions=async()=>{};
export const vontraPath=(...parts)=>[f.home,...parts].join('/');
export const spawn=()=>({pid:0,onData:(cb)=>{f.data=cb},onExit:()=>{},write:()=>{},resize:()=>{},kill:()=>{}});
export const builtinClis=()=>[{id:'shell',name:'Shell',command:null,builtin:true}];
export const cliToolStatuses=()=>[];
export const launchString=()=>'';
export const resumeString=()=>'';
export const makeCustomCli=(cli)=>cli;
export const agentTerminalRefusal=()=>null;
`, { mode: 0o600 })
  const alias = Object.fromEntries(['@lydell/node-pty', './ipc', '../state', '../../store', '../../agent/cli-registry', '../../agent/planning-guard'].map((name) => [name, fixture]))
  const jiti = createJiti(__filename, { alias, moduleCache: false, fsCache: false })
  const { registerTerminalIpc } = await jiti.import<any>(path.join(__dirname, 'terminal-runtime.ts'))
  const { remoteApi } = registerTerminalIpc({ workspaceMutationGuard: { reserveStart: () => ({ release() {} }) } })

  process.env.VONTRA_SECURITY_ROLE = 'operator'
  const session = remoteApi.start({ projectId: 'p1', cliId: 'shell' })
  assert.ok(state.data, 'the stand-in PTY was spawned')
  assert.ok(state.sent.some(([channel]) => channel === 'terminal:sessions'), 'an operator renderer receives the session list')
  state.sent.length = 0
  state.data!('operator chunk')
  assert.ok(state.sent.some(([channel, p]) => channel === 'terminal:data' && p.chunk === 'operator chunk'), 'an operator renderer receives output')
  assert.ok(state.sent.some(([channel]) => channel === 'terminal:status'), 'an operator renderer receives the status change')

  process.env.VONTRA_SECURITY_ROLE = 'viewer'
  state.sent.length = 0
  state.data!(' viewer chunk')
  remoteApi.rename(session.id, 'Renamed under viewer')
  assert.deepEqual(state.sent, [], 'main and the PR head: a viewer renderer received output, status and sessions')
  assert.throws(() => remoteApi.backlog(session.id), /cannot read terminal output; requires operator/)
  assert.throws(() => remoteApi.list('p1'), /cannot list project terminals; requires operator/)
  assert.throws(() => remoteApi.listClis(), /cannot list terminal CLIs; requires operator/)

  // The gate is on what leaves the host: the output and the rename still landed, and an operator reads them.
  process.env.VONTRA_SECURITY_ROLE = 'operator'
  assert.equal(remoteApi.backlog(session.id), 'operator chunk viewer chunk')
  assert.deepEqual(remoteApi.list('p1').map((s: { title: string }) => s.title), ['Renamed under viewer'])
  assert.deepEqual(remoteApi.listClis(), [])
  // requireSecurityRole queues its audit append: wait for the three denials to land
  let denials = 0
  for (let i = 0; i < 100 && denials < 3; i++) {
    const audit = await fs.readFile(path.join(tmp, 'security-events.jsonl'), 'utf8').catch(() => '')
    denials = audit.split('\n').filter((line) => line.includes('"security.rbac_denied"')).length
    if (denials < 3) await new Promise((resolve) => setTimeout(resolve, 20))
  }
  assert.equal(denials, 3, 'each refused read is audited')
} finally {
  if (previous.role === undefined) delete process.env.VONTRA_SECURITY_ROLE
  else process.env.VONTRA_SECURITY_ROLE = previous.role
  if (previous.shell === undefined) delete process.env.SHELL
  else process.env.SHELL = previous.shell
  delete (globalThis as any)[key]
  await fs.rm(tmp, { recursive: true, force: true })
}
console.log('terminal push and remote read role gate tests passed')
