// The `requestLog:read` channel: a read-only, bounded view of the engine request log.
import type { RequestLogReadInput } from '../../../shared/request-log-view'
import { requireSecurityRole } from './audit'
import { handle } from './ipc'
import { defaultLimit, maxLimit, readRequestLog } from './request-log-view'

const maxPath = 4096

function requestedLimit(input: RequestLogReadInput): number {
  const asked = input?.limit
  if (typeof asked !== 'number' || !Number.isFinite(asked)) return defaultLimit
  return Math.min(Math.max(Math.trunc(asked), 1), maxLimit)
}

// One read at a time is the renderer's business; the main process only bounds and validates the path.
export function registerRequestLogView(): void {
  handle('requestLog:read', async (_event, input: RequestLogReadInput = {}) => {
    requireSecurityRole('operator', 'read the request log')
    const asked = typeof input?.path === 'string' ? input.path.trim() : ''
    const path = asked || process.env.TENSORFOLD_REQUEST_LOG?.trim() || null
    if (!path) return { path: null, read: false, reason: 'TENSORFOLD_REQUEST_LOG is not set for this machine.', truncated: false, entries: [] }
    if (path.length > maxPath || !path.startsWith('/')) throw new Error('Choose an absolute path to the request log.')
    return readRequestLog(path, { limit: requestedLimit(input) })
  })
}
