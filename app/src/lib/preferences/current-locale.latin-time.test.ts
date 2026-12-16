import assert from 'node:assert/strict'
import { configureUiLanguageReader, localDateText } from './current-locale'

let locale = 'la'
const restore = configureUiLanguageReader(() => locale), at = new Date(2026, 11, 16, 9, 5)
try {
  // Room wake times ask for an hour and minute only; Latin used to answer with the date.
  assert.equal(localDateText(at, { hour: '2-digit', minute: '2-digit' }), '09:05')
  assert.equal(localDateText(at.getTime(), { timeStyle: 'short' }), '09:05')
  // A request for both keeps the date first; date-only requests are unchanged.
  assert.equal(localDateText(at, { dateStyle: 'medium', timeStyle: 'short' }), '2026-12-16 09:05')
  assert.equal(localDateText(at), '2026-12-16')
  assert.equal(localDateText(at, { month: 'short', day: 'numeric' }), '2026-12-16')
  assert.equal(localDateText(Number.NaN, { hour: '2-digit' }), '')
  locale = 'en'
  assert.notEqual(localDateText(at, { hour: '2-digit', minute: '2-digit' }), '2026-12-16')
} finally { restore() }

console.log('current-locale: Latin time requests return a time, not the date')
