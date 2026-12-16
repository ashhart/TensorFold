import { useSyncExternalStore } from 'react'
import { api } from './ipc'
import { useStore } from './store'
import type { EngineEvent, EngineInstalledModel, EngineSnapshot, EngineStatus } from './types'
export { VERDICT_BADGES, canDownload, engineStateLabel, formatBytes, pullPercent, type VerdictBadge } from './engine-format'

// Renderer mirror of the built-in engine: one snapshot shared by the Models page, the composer picker
// and onboarding, kept current by `engine:event` pushes.

export const ENGINE_PROVIDER_ID = 'tensorfold'

export interface EngineView {
  snapshot: EngineSnapshot | null
  error: string | null
}

let view: EngineView = { snapshot: null, error: null }
const subscribers = new Set<() => void>()
let started = false
// Refresh ordering: each pushed snapshot field counts its accepted events; only the latest refresh may publish.
const PUSHED_FIELDS = ['status', 'performance', 'installed', 'pulls'] as const
type PushedField = (typeof PUSHED_FIELDS)[number]
const pushRevisions: Record<PushedField, number> = { status: 0, performance: 0, installed: 0, pulls: 0 }
let latestRefresh = 0

function publish(next: Partial<EngineView>): void {
  view = { ...view, ...next }
  for (const notify of subscribers) notify()
}

// Keep the built-in provider's model list equal to what is installed, without a settings save.
function mirrorInstalled(installed: EngineInstalledModel[]): void {
  const repos = installed.map((m) => m.repo)
  useStore.setState((state) => state.settings ? {
    settings: { ...state.settings, providers: state.settings.providers.map((p) => (p.id === ENGINE_PROVIDER_ID ? { ...p, models: repos } : p)) },
  } : {})
}

function apply(event: EngineEvent): void {
  const snapshot = view.snapshot
  if (!snapshot) return
  if (event.kind === 'status') {
    pushRevisions.status++
    publish({ snapshot: { ...snapshot, status: event.status } })
  } else if (event.kind === 'performance') {
    pushRevisions.performance++
    publish({ snapshot: { ...snapshot, performance: event.performance } })
  } else if (event.kind === 'installed') {
    pushRevisions.installed++
    publish({ snapshot: { ...snapshot, installed: event.installed } })
    mirrorInstalled(event.installed)
  } else if (event.kind === 'pull') {
    pushRevisions.pulls++
    const pulls = snapshot.pulls.filter((p) => p.repo !== event.pull.repo)
    publish({ snapshot: { ...snapshot, pulls: [event.pull, ...pulls] } })
  }
}

// A field pushed while a refresh was in flight is newer than that refresh's result, so the mirror keeps it.
function keepNewerPushes(result: EngineSnapshot, current: EngineSnapshot, pushed: (field: PushedField) => boolean): EngineSnapshot {
  return {
    ...result,
    ...(pushed('status') ? { status: current.status } : {}),
    ...(pushed('performance') ? { performance: current.performance } : {}),
    ...(pushed('installed') ? { installed: current.installed } : {}),
    ...(pushed('pulls') ? { pulls: current.pulls } : {}),
  }
}

export async function refreshEngine(hard = false): Promise<void> {
  const request = ++latestRefresh
  const seen = { ...pushRevisions }
  const pushed = (field: PushedField) => pushRevisions[field] !== seen[field]
  // Once hydrated, a refresh superseded by a newer one never publishes its older result or error.
  const superseded = () => view.snapshot !== null && request !== latestRefresh
  try {
    const result = hard ? await api.engineRefresh() : await api.engineSnapshot()
    if (superseded()) return
    publish({ snapshot: view.snapshot ? keepNewerPushes(result, view.snapshot, pushed) : result, error: null })
    if (!pushed('installed')) mirrorInstalled(result.installed)
  } catch (e) {
    if (superseded() || (view.snapshot && PUSHED_FIELDS.some(pushed))) return
    publish({ error: String((e as Error)?.message ?? e) })
  }
}

function start(): void {
  if (started) return
  started = true
  api.onEngineEvent(apply)
  void refreshEngine()
}

function subscribe(notify: () => void): () => void {
  subscribers.add(notify)
  return () => { subscribers.delete(notify) }
}

export function useEngine(): EngineView {
  start()
  return useSyncExternalStore(subscribe, () => view)
}
/** A gated subscriber for loading feedback; other API/CLI providers do not start this mirror. */
export function useEngineStatus(active: boolean): EngineStatus | null {
  if (active) start()
  const current = useSyncExternalStore(subscribe, () => view)
  return active ? current.snapshot?.status ?? null : null
}

// The running engine's window for `model`, for the context meter. Only the built-in provider starts
// the engine mirror; other providers just read null.
export function useEngineContextTokens(active: boolean, model: string | null | undefined): number | null {
  if (active) start()
  const current = useSyncExternalStore(subscribe, () => view)
  const status = current.snapshot?.status
  return active && status?.state === 'ready' && status.model === model ? status.contextTokens : null
}

// Load = make it the active model and start the engine on it.
let selectionQueue: Promise<unknown> = Promise.resolve()
export function loadEngineModel(repo: string): Promise<EngineStatus> {
  const next = selectionQueue.then(async () => {
    const previous = await api.engineSnapshot()
    const loaded = await api.engineLoad(repo)
    const { settings, saveSettings } = useStore.getState()
    try {
      if (settings && (settings.activeProviderId !== ENGINE_PROVIDER_ID || settings.activeModel !== repo)) {
        await saveSettings({ ...settings, activeProviderId: ENGINE_PROVIDER_ID, activeProviderAccountId: null, activeModel: repo }, { silent: true })
      }
    } catch (error) {
      try {
        if (previous.status.state === 'ready' && previous.status.model && previous.status.model !== repo) await api.engineLoad(previous.status.model)
        else if (previous.status.state !== 'ready') await api.engineUnload()
      } catch (restoreError) { throw new Error(`${(error as Error).message} The previous engine state could not be restored: ${(restoreError as Error).message}`, { cause: error }) }
      throw error
    }
    return loaded
  })
  selectionQueue = next.catch(() => {})
  return next
}
