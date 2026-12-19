import { checkedHfFallbackEnabled } from '../../../shared/hf-fallback'
import type { EngineHfFallbackSnapshot } from '../types'
import type { EnginePreferenceStore } from './preferences'
import type { EngineSupervisor } from './supervisor'

export interface HfFallbackDeps {
  preferences: EnginePreferenceStore
  supervisor: EngineSupervisor
  supported: () => boolean
  emitStatus: () => void
}

// Opt-in --hf-fallback setting: atomic preference persistence plus running server reload.
export class HfFallbackSetting {
  constructor(private readonly deps: HfFallbackDeps) {}

  snapshot(): EngineHfFallbackSnapshot {
    return {
      supported: this.deps.supported(),
      hfFallbackEnabled: this.deps.preferences.get().hfFallbackEnabled,
      active: this.deps.supervisor.status().hfFallbackActive,
    }
  }

  async set(enabled: unknown): Promise<EngineHfFallbackSnapshot> {
    const next = checkedHfFallbackEnabled(enabled)
    const prior = this.deps.preferences.get().hfFallbackEnabled
    if (next && !this.deps.supported()) {
      throw new Error("This build's TensorFold engine does not offer Day-0 Hugging Face fallback yet.")
    }
    if (prior === next && (next || !this.deps.supervisor.status().hfFallbackActive)) {
      return this.snapshot()
    }
    await this.deps.supervisor.reconfigure(
      async () => { await this.deps.preferences.set({ hfFallbackEnabled: next }) },
      async () => { await this.deps.preferences.set({ hfFallbackEnabled: prior }) },
    )
    this.deps.emitStatus()
    return this.snapshot()
  }
}
