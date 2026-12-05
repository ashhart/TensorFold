import type { RequestLogViewApi } from '../../shared/request-log-view'

export function requestLogViewPreload(invoke: (channel: string, ...args: unknown[]) => Promise<any>): RequestLogViewApi {
  return {
    requestLogViewRead: input => invoke('requestLog:read', input),
  }
}
