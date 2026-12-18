import assert from 'node:assert/strict'
import { configureUiLanguageReader } from './current-locale'
import { authoredText } from './language-packs'
import { modelChoiceDetail } from './display'

let locale = 'es'
const restore = configureUiLanguageReader(() => locale), text = (source: string, params?: any) => authoredText(locale, source, params)
const context = (value: string) => text('{value} context', { value }), memory = (value: string) => text('{value} memory', { value })
try {
  // The built-in engine puts formats such as "6-bit, group 32" ahead of the context and memory facts.
  assert.equal(modelChoiceDetail('6-bit, group 32 · 64K context · 14.0 GB memory', text), `6-bit, group 32 · ${context('64K')} · ${memory('14.0 GB')}`)
  assert.equal(modelChoiceDetail('4-bit, group 64 · 256K context', text), `4-bit, group 64 · ${context('256K')}`)
  assert.match(context('256K'), /^Contexto /)
  // Facts without a format, and the older mlx/gguf names, still translate.
  assert.equal(modelChoiceDetail('64K context · 14.0 GB memory', text), `${context('64K')} · ${memory('14.0 GB')}`)
  assert.equal(modelChoiceDetail('mlx · 14.0 GB memory', text), `mlx · ${memory('14.0 GB')}`)
  // A format with no facts, and account names, are never rewritten.
  assert.equal(modelChoiceDetail('6-bit, group 32', text), '6-bit, group 32')
  assert.ok(modelChoiceDetail('On this Mac · Work context', text).endsWith(' · Work context'))
  locale = 'en'
  assert.equal(modelChoiceDetail('6-bit, group 32 · 64K context', text), '6-bit, group 32 · 64K context')
} finally { restore() }

console.log('display: built-in model details translate their facts after the engine format')
