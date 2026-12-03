// The `requestLog:read` channel: a read-only, bounded view of the engine request log.
import type { RequestLogReadInput, RequestLogSnapshot } from '../../../shared/request-log-view'
import { requireSecurityRole } from './audit'
import { handle } from './ipc'
import { defaultLimit, maxLimit, readRequestLog } from './request-log-view'

const maxPath = 4096

function unreadable(reason: string): RequestLogSnapshot {
  return { path: null, read: false, reason, truncated: false, entries: [] }
}

// `defaultPath` lets the desktop app name the log it configured for its own engine child.
export function registerRequestLogView(options: {
  // A string or null from the resolver is definitive (null = that launch logs nothing); undefined
  // means no answer yet (no engine service), and only then does the parent environment govern.
  defaultPath?: () => string | null | undefined
  // Injected by the host regression so the real channel can run without Electron.
  handle?: typeof handle
  requireSecurityRole?: typeof requireSecurityRole
} = {}): void {
  const authorize = options.requireSecurityRole ?? requireSecurityRole
  const listener = async (_event: unknown, input: RequestLogReadInput = {}) => {
    authorize('operator', 'read the request log')
    const asked = typeof input?.path === 'string' ? input.path.trim() : ''
    // A resolver answer is definitive, so its empty string or null means 'no log' for this launch;
    // only a missing answer (undefined) lets the parent environment name the file.
    const resolved = options.defaultPath ? options.defaultPath() : undefined
    const chosen = (resolved === undefined ? process.env.TENSORFOLD_REQUEST_LOG : resolved)?.trim() || null
    const path = asked || chosen
    if (!path) return unreadable('TENSORFOLD_REQUEST_LOG is not set for this machine.')
    if (path.includes('\u0000')) return unreadable('Choose a valid path to the request log.')
    if (path.length > maxPath) return unreadable('The request log path is too long.')
    if (!path.startsWith('/')) return unreadable('Choose an absolute path to the request log.')
    const askedLimit = input?.limit
    const limit = typeof askedLimit === 'number' && Number.isFinite(askedLimit) ? Math.min(Math.max(Math.trunc(askedLimit), 1), maxLimit) : defaultLimit
    return readRequestLog(path, { limit })
  }
  if (options.handle) {
    options.handle('requestLog:read', listener)
    return
  }
  handle('requestLog:read', listener)
}
