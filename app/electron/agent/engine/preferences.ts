import { randomUUID } from 'node:crypto'
import { promises as fs, readFileSync } from 'node:fs'
import path from 'node:path'
import { assertCortheonReleaseAllowed, cortheonEnabledForRelease } from '../../../shared/release-feature-policy'
import { readEngineEnvOverrides, type EngineEnvOverrides } from '../../../shared/engine-advanced-env'
import { CONTROL_VECTOR_DEFAULTS, readControlVector, type EngineControlVector } from '../../../shared/control-vector'
import { HF_FALLBACK_DEFAULTS, readHfFallbackEnabled } from '../../../shared/hf-fallback'

// Built-in engine choices the user makes once, kept beside the model registry.
export interface EnginePreferences {
  // The release policy can disable a previously saved research choice.
  cortheon: boolean
  learningEnabled: boolean
  learningModel: string | null
  // Advanced environment passed through to every engine process (validated before set()).
  envOverrides: EngineEnvOverrides
  // The control vector the operator chose: the file, whether it is in force, the strength.
  controlVector: EngineControlVector
  hfFallbackEnabled: boolean
}

const DEFAULTS: EnginePreferences = { cortheon: false, learningEnabled: false, learningModel: null, envOverrides: {}, controlVector: { ...CONTROL_VECTOR_DEFAULTS }, hfFallbackEnabled: HF_FALLBACK_DEFAULTS.hfFallbackEnabled }

function readPreferences(file: string): EnginePreferences {
  try {
    const doc = JSON.parse(readFileSync(file, 'utf8'))
    const learningModel = doc?.learningModel === 'TensorFold/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-MLX-4bit' ? doc.learningModel : null
    return { cortheon: cortheonEnabledForRelease(doc?.cortheon), learningEnabled: doc?.learningEnabled === true && learningModel != null, learningModel, envOverrides: readEngineEnvOverrides(doc?.envOverrides), controlVector: readControlVector(doc?.controlVector), hfFallbackEnabled: readHfFallbackEnabled(doc?.hfFallbackEnabled) }
  } catch {
    return { ...DEFAULTS }
  }
}


export class EnginePreferenceStore {
  private readonly file: string
  private value: EnginePreferences
  private writes: Promise<unknown> = Promise.resolve()

  constructor(appHome: string) {
    this.file = path.join(appHome, 'engine', 'preferences.json')
    this.value = readPreferences(this.file)
  }

  get(): EnginePreferences {
    return { ...this.value }
  }

  set(patch: Partial<EnginePreferences>): Promise<EnginePreferences> {
    // Refuse an old renderer or direct caller before queuing a disk write.
    try { if (patch.cortheon !== undefined) assertCortheonReleaseAllowed(patch.cortheon) } catch (error) { return Promise.reject(error) }
    // A control vector that names no file cannot be in force, whatever a caller asked for.
    const controlVector = patch.controlVector ? readControlVector(patch.controlVector) : undefined
    const hfFallbackEnabled = patch.hfFallbackEnabled === undefined ? undefined : readHfFallbackEnabled(patch.hfFallbackEnabled)
    const next = this.writes.then(async () => {
      const value = { ...this.value, ...patch, ...(controlVector ? { controlVector } : {}), ...(hfFallbackEnabled === undefined ? {} : { hfFallbackEnabled }) }
      value.cortheon = cortheonEnabledForRelease(value.cortheon)
      const directory = path.dirname(this.file)
      await fs.mkdir(directory, { recursive: true, mode: 0o700 })
      const temporary = path.join(directory, `.preferences-${randomUUID()}.tmp`)
      try {
        const file = await fs.open(temporary, 'wx', 0o600)
        try { await file.writeFile(JSON.stringify({ version: 1, ...value })); await file.sync() } finally { await file.close() }
        await fs.rename(temporary, this.file)
      } finally { await fs.rm(temporary, { force: true }) }
      this.value = value
      return this.get()
    })
    this.writes = next.catch(() => {})
    return next
  }
}
