import assert from 'node:assert/strict'
import { mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs'
import os from 'node:os'
import path from 'node:path'

const profile = mkdtempSync(path.join(os.tmpdir(), 'tensorfold-active-account-'))
const home = mkdtempSync(path.join(os.tmpdir(), 'tensorfold-active-account-home-'))
process.env.VONTRA_HOME = profile
process.env.HOME = home
const { loadSettings } = await import('../store')
const account = (id: string, cliHome: string) => ({ id, name: id, kind: 'subscription', enabled: true, cliHome, createdAt: 1, updatedAt: 1 })
const codex = (id: string, accounts: ReturnType<typeof account>[], defaultAccountId: string) => ({ id, name: id, transport: 'codex-cli', baseUrl: '', apiKey: '', models: ['example-model'], accounts, defaultAccountId })
const write = (activeProviderId: string, activeProviderAccountId: string) => writeFileSync(path.join(profile, 'settings.json'), JSON.stringify({
  providers: [
    codex('codex-seeded', [account('codex-work', '~/.codex-work'), account('codex-main', '~/.codex')], 'codex-main'),
    codex('codex-second', [account('team', '~/.codex-team'), account('codex-work', '~/.codex-second')], 'team'),
  ],
  activeProviderId, activeProviderAccountId, activeModel: 'example-model',
}))
try {
  mkdirSync(path.join(home, '.codex-second'))
  write('codex-second', 'codex-work')
  const kept = await loadSettings()
  assert.deepEqual(kept.providers.find((p) => p.id === 'codex-seeded')?.accounts?.map((a) => a.id), ['codex-main'], 'the unused seed is still dropped')
  assert.equal(kept.activeProviderAccountId, 'codex-work', 'another provider dropping a seed with the same id keeps the active selection')
  assert.equal(JSON.parse(readFileSync(path.join(profile, 'settings.json'), 'utf8')).activeProviderAccountId, 'codex-work', 'the saved selection is not rewritten')
  write('codex-seeded', 'codex-work')
  assert.equal((await loadSettings()).activeProviderAccountId, null, 'the active provider losing its selected seed still resets it')
} finally {
  rmSync(profile, { recursive: true, force: true })
  rmSync(home, { recursive: true, force: true })
}
console.log('PASS loadSettings resets the active account only when the active provider dropped it')
