// Run: jiti src/lib/format.windows-short-path.test.ts
import assert from 'node:assert/strict'
import { shortPath } from './format'

// A short drive-letter path is shown as given, not as one "/"-prefixed segment.
assert.equal(shortPath('C:\\work\\web-dashboard', 2), 'C:\\work\\web-dashboard', 'no "/" is put in front of a drive letter')
assert.equal(shortPath('d:/work/api', 2), 'd:/work/api')

// A long drive-letter or UNC path keeps only its last segments, like a POSIX path.
assert.equal(shortPath('C:\\work\\tensorfold\\app\\src', 2), '…\\app\\src', 'a deep Windows folder is shortened')
assert.equal(shortPath('D:\\repos\\tensorfold\\app', 1), '…\\app')
assert.equal(shortPath('d:/work/tensorfold/app/src', 3), '…/tensorfold/app/src')
assert.equal(shortPath('\\\\build-share\\projects\\zora\\web', 2), '…\\zora\\web')
assert.equal(shortPath('\\\\build-share\\projects', 2), '\\\\build-share\\projects')

// POSIX paths are unchanged.
assert.equal(shortPath('/srv/work/web-dashboard', 2), '/srv/work/web-dashboard')
assert.equal(shortPath('/srv/work/tensorfold/app/src', 2), '…/app/src')
assert.equal(shortPath('', 2), '')

console.log('format: Windows drive and UNC paths are shortened by their own segments')
