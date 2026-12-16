import assert from 'node:assert/strict'
import path from 'node:path'
import { fileURLToPath } from 'node:url'
import { parseMemoryQualificationArgs } from './qualify-packaged-memory.mjs'

const appRoot = fileURLToPath(new URL('..', import.meta.url))
const refused = /outside the publication candidate/
for (const out of [appRoot, appRoot.replace(/[\\/]+$/, ''), path.join(appRoot, 'build')]) {
  assert.throws(() => parseMemoryQualificationArgs(['--app', '/tmp/TensorFold.app', '--out', out]), refused, out)
}
const outside = path.join(path.dirname(path.resolve(appRoot)), 'qualification-evidence')
assert.equal(parseMemoryQualificationArgs(['--app', '/tmp/TensorFold.app', '--out', outside]).out, outside)
console.log('Packaged memory qualification refuses the app folder itself as its evidence folder')
