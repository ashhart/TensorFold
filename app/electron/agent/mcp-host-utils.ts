import type { McpServerConfig } from './types'

const catalogs = new WeakMap<object, Map<string, { generation: number; promise: Promise<void> }>>()

/** A list_changed sent from a list reply cannot recursively start more discovery. */
export function coalesceMcpCatalog(state: { generation: number }, kind: string, load: () => Promise<void>): Promise<void> {
  let inflight = catalogs.get(state)
  if (!inflight) { inflight = new Map(); catalogs.set(state, inflight) }
  const existing = inflight.get(kind)
  if (existing?.generation === state.generation) return existing.promise
  const promise = Promise.resolve().then(load).finally(() => {
    if (inflight!.get(kind)?.promise === promise) inflight!.delete(kind)
  })
  inflight.set(kind, { generation: state.generation, promise })
  return promise
}

export function assertListPageBudget(
  serverName: string, method: string, page: number, cursor: string | undefined,
  seenCursors: Set<string>, maxPages = 1000,
): void {
  if (page > maxPages) throw new Error(`${serverName} ${method} exceeded ${maxPages} pages of pagination.`)
  if (cursor !== undefined) {
    if (seenCursors.has(cursor)) throw new Error(`${serverName} ${method} returned a repeated pagination cursor.`)
    seenCursors.add(cursor)
  }
}

export function redactMcpConfig(config: McpServerConfig): McpServerConfig {
  return {
    ...config,
    env: Object.fromEntries(Object.keys(config.env ?? {}).map((key) => [key, '[set]'])),
    headers: Object.fromEntries(Object.entries(config.headers ?? {}).map(([key, value]) => [key, value ? '[set]' : ''])),
  }
}
