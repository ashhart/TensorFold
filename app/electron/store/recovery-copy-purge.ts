import { constants as fsConstants, promises as fs } from 'node:fs'
import { randomBytes } from 'node:crypto'
import path from 'node:path'
import { isRecord, legacyPath, statePath } from './paths'
import { overwriteAndUnlink, quarantinedProtectedFiles } from './recovery-registry'
import { hasMalformedDecryptedProtectedPayload, isUndecryptableEnvelope, protectJsonPayload, revealJsonPayload } from './app-crypto'

// Credential-bearing stores: each sanitizer drops purged content, or returns undefined for an unknown shape.
const RECOVERY_COPY_SANITIZERS: Record<string, (value: unknown) => unknown> = {
  'webhooks.json': (value) => Array.isArray(value)
    ? value.map((endpoint) => isRecord(endpoint) ? { ...endpoint, deliveries: [] } : endpoint)
    : undefined,
  'google-workspace.protected.json': (value) => isRecord(value) && Array.isArray(value.drafts)
    ? { ...value, drafts: [] }
    : undefined,
}
export const RECOVERY_COPY_PURGED_STORES = Object.keys(RECOVERY_COPY_SANITIZERS)

const UNREADABLE = Symbol('unreadable')

function sanitizedCopy(base: string, text: string): unknown {
  let raw: unknown
  try { raw = JSON.parse(text) } catch { return undefined }
  if (isUndecryptableEnvelope(raw) || hasMalformedDecryptedProtectedPayload(raw)) return undefined
  const revealed = revealJsonPayload<unknown>(raw, UNREADABLE)
  return revealed === UNREADABLE ? undefined : RECOVERY_COPY_SANITIZERS[base](revealed)
}

async function writeSanitizedCopy(p: string, value: unknown): Promise<void> {
  const tmp = `${p}.purge-${randomBytes(6).toString('hex')}`
  const noFollow = typeof fsConstants.O_NOFOLLOW === 'number' ? fsConstants.O_NOFOLLOW : 0
  const handle = await fs.open(tmp, fsConstants.O_WRONLY | fsConstants.O_CREAT | fsConstants.O_EXCL | noFollow, 0o600)
  try {
    await handle.writeFile(JSON.stringify(protectJsonPayload(value)))
    await handle.sync().catch(() => {})
  } catch (error) {
    await handle.close().catch(() => {})
    await fs.unlink(tmp).catch(() => {})
    throw error
  }
  await handle.close()
  try {
    // Overwrite the old bytes before the sanitized copy takes the name, so a rename does not merely orphan them.
    await overwriteAndUnlink(p)
    await fs.rename(tmp, p)
  } catch (error) {
    await fs.unlink(tmp).catch(() => {})
    throw error
  }
}

async function clearRecoveryCopy(base: string, p: string): Promise<void> {
  const stat = await fs.lstat(p).catch((error: NodeJS.ErrnoException) => {
    if (error?.code === 'ENOENT') return null
    throw error
  })
  if (!stat) return
  if (stat.isSymbolicLink()) return overwriteAndUnlink(p)
  if (!stat.isFile()) throw new Error(`Recovery copy ${p} is not a regular file and could not be cleared.`)
  // A leftover atomic-write temp file from an earlier process is never read back, so it is shredded outright.
  if (path.basename(p).startsWith(`${base}.tmp-`)) return overwriteAndUnlink(p)
  const sanitized = sanitizedCopy(base, await fs.readFile(p, 'utf8'))
  // A copy this build cannot decode cannot be sanitized, so it is shredded instead of kept with its content.
  if (sanitized === undefined) return overwriteAndUnlink(p)
  await writeSanitizedCopy(p, sanitized)
}

async function recoveryCopiesOf(live: string): Promise<string[]> {
  const dir = path.dirname(live)
  const base = path.basename(live)
  const names = await fs.readdir(dir).catch((error: NodeJS.ErrnoException) => {
    if (error?.code === 'ENOENT') return [] as string[]
    throw error
  })
  // This process's own in-flight atomic-write temp files are left to their writer.
  const ownTemp = `${base}.tmp-${process.pid}-`
  return names
    .filter((name) => name !== base && name.startsWith(`${base}.`) && !name.startsWith(ownTemp) && !name.includes('.purge-'))
    .map((name) => path.join(dir, name))
}

/** Remove purged content from every recovery copy of the credential-bearing stores, keeping the live files. */
export async function purgeRecoveryCopies(): Promise<string[]> {
  const cleared: string[] = []
  for (const base of RECOVERY_COPY_PURGED_STORES) {
    const live = statePath(base)
    const quarantine = quarantinedProtectedFiles.get(live)
    if (quarantine) {
      throw new Error(`${base} is quarantined and still holds content that cannot be cleared. Recovery copy: ${quarantine.backupPath}`)
    }
    const legacy = legacyPath(base)
    const copies = [...await recoveryCopiesOf(live), ...(legacy ? [legacy, ...await recoveryCopiesOf(legacy)] : [])]
    for (const copy of copies) {
      await clearRecoveryCopy(base, copy)
      cleared.push(copy)
    }
  }
  return cleared
}
