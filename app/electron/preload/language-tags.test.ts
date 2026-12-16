import assert from 'node:assert/strict'
import { normalizeLanguage, responseLanguageInstruction } from '../../shared/languages'

for (const tag of ['es-419-u-nu-latn', 'es-419-x-demo', 'es-Latn-MX', 'es-Latn-419', 'ES_latn_AR']) {
  assert.equal(normalizeLanguage(tag), 'es-419', tag)
  assert.match(responseLanguageInstruction(tag), /Latin American Spanish/)
}
for (const tag of ['es', 'es-ES', 'es-Latn-ES', 'es-ES-u-nu-latn']) {
  assert.equal(normalizeLanguage(tag), 'es', tag)
}
assert.equal(normalizeLanguage('es-419'), 'es-419')
assert.equal(normalizeLanguage('es-MX'), 'es-419')
assert.equal(normalizeLanguage('es-Latn'), 'es')
assert.equal(normalizeLanguage('es-Latn-MY'), 'es')
assert.equal(normalizeLanguage('zh-Hant-HK-u-nu-hanidec'), 'zh-Hant')
assert.equal(normalizeLanguage('pl-PL-u-nu-latn'), 'pl')
console.log('PASS language tags retain the Latin American variant with script and extension subtags')
