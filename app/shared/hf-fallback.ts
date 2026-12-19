export const HF_FALLBACK_DEVICE_MODES = ['auto', 'cuda', 'mps', 'rocm', 'cpu'] as const

export type HfFallbackDeviceMode = (typeof HF_FALLBACK_DEVICE_MODES)[number]

export const HF_FALLBACK_DEFAULTS = { hfFallbackEnabled: false } as const

// Opt-in Day-0 Hugging Face fallback stays off unless explicitly persisted as true.
export function readHfFallbackEnabled(value: unknown): boolean {
  return value === true
}

export function checkedHfFallbackEnabled(value: unknown): boolean {
  if (typeof value !== 'boolean') {
    throw new Error('Day-0 Hugging Face fallback setting must be on or off.')
  }
  return value
}
