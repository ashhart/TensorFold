import type { EngineModelGenerationSettings } from '../types'
import { validateEngineModelGeneration } from '../../../shared/model-profiles'

// Only flags supported by the bundled engine; model profiles never contain arbitrary arguments.
export function modelLaunchOptions(value: EngineModelGenerationSettings | null | undefined, modelLimit: number | null): string[] {
  if (!value) return []
  const settings = validateEngineModelGeneration(value)
  if (modelLimit != null && settings.contextTokens > modelLimit) throw new Error(`This model supports up to ${modelLimit.toLocaleString('en-US')} context tokens. Choose a smaller context window.`)
  return ['--context', String(settings.contextTokens), '--max-tokens', String(settings.maxOutputTokens), '--temperature', String(settings.temperature),
    '--top-p', String(settings.topP), '--top-k', String(settings.topK), '--min-p', String(settings.minP), ...(settings.speculativeDecoding === 'off' ? ['--no-drafts'] : [])]
}

export interface ServeLaunchArgsInput {
  argument: string
  port: number
  model: string
  profileArgs?: string[]
  drafterArgument?: string | null
  cortheon?: boolean
  controlVector?: { file: string; alpha: number } | null
  learning?: { enabled: boolean; graphFile: string } | null
  hfFallbackEnabled?: boolean
}

// Builds discrete serve argv entries without shell interpolation; --hf-fallback is strictly opt-in.
export function buildServeArgs(input: ServeLaunchArgsInput): string[] {
  const controlArgs = input.controlVector
    ? ['--glp', input.controlVector.file, '--glp-alpha', String(input.controlVector.alpha)]
    : []
  const learningArgs = input.learning
    ? ['--slide-graph', input.learning.graphFile, ...(input.learning.enabled ? ['--slide'] : [])]
    : []
  return [
    'serve',
    input.argument,
    '--host',
    '127.0.0.1',
    '--port',
    String(input.port),
    '--name',
    input.model,
    ...(input.profileArgs ?? []),
    ...(input.drafterArgument ? ['--drafter', input.drafterArgument] : []),
    ...(input.cortheon ? ['--cortheon'] : []),
    ...controlArgs,
    ...learningArgs,
    ...(input.hfFallbackEnabled === true ? ['--hf-fallback'] : []),
  ]
}
