import assert from 'node:assert/strict'
import { normalizeLanguage, responseLanguageInstruction } from '../shared/languages'

// CLDR places United States, Belize and Brazil Spanish under Latin American Spanish (es-419).
for (const tag of ['es-US', 'es_us', 'es-Latn-US', 'es-US-u-nu-latn', 'es-BZ', 'es-BR', 'es-MX', 'es-419']) {
  assert.equal(normalizeLanguage(tag), 'es-419', tag)
  assert.match(responseLanguageInstruction(tag), /Latin American Spanish/, tag)
}
for (const tag of ['es', 'es-ES', 'es-GQ', 'es-PH', 'es-USA', 'es-Latn']) assert.equal(normalizeLanguage(tag), 'es', tag)
console.log('PASS US, Belize and Brazil Spanish tags select Latin American Spanish')
