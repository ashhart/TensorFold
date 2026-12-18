import assert from 'node:assert/strict'
import { validateRelativeGitPaths } from './workspace'

for (const magic of [':/', ':/src', ':(top)src', ':(top,glob)**', ':!src/a.ts', ':^src/a.ts', ':notes.md']) {
  assert.throws(() => validateRelativeGitPaths(['src/a.ts', magic]), /pathspec magic/, `${magic} must not reach git checkout, clean or diff`)
}
assert.throws(() => validateRelativeGitPaths(['../outside.ts']), /escapes the workspace/)
assert.throws(() => validateRelativeGitPaths(['/synthetic-root/a.ts']), /escapes the workspace/)
assert.deepEqual(validateRelativeGitPaths([' src/a.ts ', 'docs/notes:v2.md', 'src/:inner.ts', '', '.']), ['src/a.ts', 'docs/notes:v2.md', 'src/:inner.ts', '.'])
console.log('PASS validateRelativeGitPaths refuses Git pathspec magic that would act outside the selected paths')
