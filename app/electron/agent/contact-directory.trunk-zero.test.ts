import assert from 'node:assert/strict'
import { emptyContactDirectory, learnContact, normalizePhone, resolveName } from './contact-directory'

assert.equal(normalizePhone('+44 (0)7700 900123'), '+447700900123')
assert.equal(normalizePhone('+44(0)20-7946-0000'), '+442079460000')
assert.equal(normalizePhone('0044 ( 0 ) 20 7946 0000'), '+442079460000')
assert.equal(normalizePhone('+1 (555) 010-0000'), '+15550100000')
assert.equal(normalizePhone('(0)20 7946 0000'), '02079460000')
assert.equal(normalizePhone('+(0)'), '')

const dir = learnContact(emptyContactDirectory(1), { platform: 'phone', handle: '+44 (0)7700 900123', name: 'Maya Chen', source: 'email' }, 10)
assert.equal(resolveName(dir, 'phone', '447700900123@s.whatsapp.net'), 'Maya Chen')
assert.equal(resolveName(dir, 'phone', '+447700900123'), 'Maya Chen')
console.log('contact phone trunk zero: ok')
