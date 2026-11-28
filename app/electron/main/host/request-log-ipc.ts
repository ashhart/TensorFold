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
  // null is a definitive answer (a running launch with no request log); undefined means the
  // desktop app has no engine service, and only then does the channel fall back to the parent env.
  defaultPath?: () => string | null
  // Injected by the host regression so the real channel can run without Electron.
  handle?: typeof handle
  requireSecurityRole?: typeof requireSecurityRole
} = {}): void {
  const authorize = options.requireSecurityRole ?? requireSecurityRole
  const listener = async (_event: unknown, input: RequestLogReadInput = {}) => {
    authorize('operator', 'read the request log')
    const asked = typeof input?.path === 'string' ? input.path.trim() : ''
    // A registered resolver answers definitively: its null is the running launch's own 'no log' or
    // saved-map answer, so only a missing resolver (no engine service) reaches for the parent env.
    const chosen = options.defaultPath ? options.defaultPath()?.trim() || null : process.env.TENSORFOLD_REQUEST_LOG?.trim() || null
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
