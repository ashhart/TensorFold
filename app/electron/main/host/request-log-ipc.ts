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
export function registerRequestLogView(options: { defaultPath?: () => string | null } = {}): void {
  handle('requestLog:read', async (_event, input: RequestLogReadInput = {}) => {
    requireSecurityRole('operator', 'read the request log')
    const asked = typeof input?.path === 'string' ? input.path.trim() : ''
    const path = asked || options.defaultPath?.()?.trim() || process.env.TENSORFOLD_REQUEST_LOG?.trim() || null
    if (!path) return unreadable('TENSORFOLD_REQUEST_LOG is not set for this machine.')
    if (path.includes('\u0000')) return unreadable('Choose a valid path to the request log.')
    if (path.length > maxPath) return unreadable('The request log path is too long.')
    if (!path.startsWith('/')) return unreadable('Choose an absolute path to the request log.')
    const askedLimit = input?.limit
    const limit = typeof askedLimit === 'number' && Number.isFinite(askedLimit) ? Math.min(Math.max(Math.trunc(askedLimit), 1), maxLimit) : defaultLimit
    return readRequestLog(path, { limit })
  })
}
