import { activeEngineModelSettings } from '../../../shared/model-profiles'
import { app, session } from 'electron'
import os from 'node:os'
import path from 'node:path'
import engineManifest from '../../../build/engine.json'
import { EngineRuntimeManager } from '../../agent/engine/runtime/manager'
import { EngineService } from '../../agent/engine/service'
import { resolveEngineBinaryPath } from '../../agent/engine/paths'
import { ENGINE_PROVIDER_ID } from '../../agent/engine/provider'
import type { EngineEvent } from '../../agent/types'
import { vontraHomeDir } from '../../store'
import { store } from '../state'
import { persistSettings } from './persistence'
import { sendToRenderer } from './renderer-events'
import { loweredEngineMemoryBudget } from '../../agent/engine/memory-budget'
import { setPullProxyResolver } from '../../agent/engine/pull-network'

let service: EngineService | null = null
let runtimes: EngineRuntimeManager | null = null
export function engineRuntimes(): EngineRuntimeManager {
  if (!runtimes) throw new Error('The local runtime manager is not initialized.')
  return runtimes
}

export function engineService(): EngineService | null {
  return service
}

function syncProviderModels(repos: string[]): void {
  const index = store.settings.providers.findIndex((p) => p.id === ENGINE_PROVIDER_ID)
  if (index < 0) return
  const provider = store.settings.providers[index]
  if (JSON.stringify(provider.models) === JSON.stringify(repos)) return
  const providers = store.settings.providers.map((p, i) => (i === index ? { ...p, models: repos } : p))
  const activeModel = store.settings.activeProviderId === ENGINE_PROVIDER_ID && !repos.includes(store.settings.activeModel ?? '')
    ? repos[0] ?? null
    : store.settings.activeModel
  store.settings = { ...store.settings, providers, activeModel }
  persistSettings('engineModels')
}

export function createEngineRuntime(): EngineService {
  if (service) return service
  setPullProxyResolver((url) => session.defaultSession.resolveProxy(url))
  const binaryPath = resolveEngineBinaryPath({ packaged: app.isPackaged, resourcesPath: process.resourcesPath, appRoot: app.getAppPath(), env: process.env })
  runtimes = new EngineRuntimeManager({
    root: path.join(vontraHomeDir(), 'engine-runtimes'), bundledVersion: engineManifest.version, appVersion: app.getVersion(),
    transition: (apply, rollback) => service!.reconfigureRuntime(apply, rollback),
  })
  service = new EngineService({
    runtimeReady: () => runtimes!.ready, runtimeBinary: () => runtimes!.binaryPath(),
    binaryPath,
    modelSettings: (model) => activeEngineModelSettings(store.settings, model),
    appHome: vontraHomeDir(),
    memoryBudgetBytes: loweredEngineMemoryBudget(os.totalmem(), process.env.TENSORFOLD_STUDIO_MEMORY_BUDGET_BYTES),
    emit: (event: EngineEvent) => { sendToRenderer('engine:event', event) },
    onInstalled: (repos) => { try { syncProviderModels(repos) } catch {  } },
  })
  service.install()
  // Last resort if the app exits without before-quit: no engine may outlive it.
  process.once('exit', () => service?.shutdown(true))
  return service
}
