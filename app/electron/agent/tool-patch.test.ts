import assert from 'node:assert/strict'
import { promises as fs } from 'node:fs'
import os from 'node:os'
import path from 'node:path'
import { collectFiles, globMatches, MAX_GLOB_PATTERN_LENGTH, validateRelativePattern } from './tool-patch'

async function main() {
  // Semantics: basename matching, **/, ?, character classes, and literal regex metacharacters.
  assert.equal(globMatches('*.ts', 'src/nested/app.ts'), true)
  assert.equal(globMatches('src/**/*.ts', 'src/index.ts'), true)
  assert.equal(globMatches('src/**/*.ts', 'src/a/b/c.ts'), true)
  assert.equal(globMatches('src/**/*.ts', 'other/index.ts'), false)
  assert.equal(globMatches('src/*.ts', 'src/a/b.ts'), false)
  assert.equal(globMatches('file?.txt', 'file1.txt'), true)
  assert.equal(globMatches('file?.txt', 'file/1.txt'), false)
  assert.equal(globMatches('file[a-c].txt', 'fileb.txt'), true)
  assert.equal(globMatches('file[a-c].txt', 'filed.txt'), false)
  assert.equal(globMatches('file[^0-9].txt', 'filex.txt'), true)
  assert.equal(globMatches('file[^0-9].txt', 'file5.txt'), false)
  assert.equal(globMatches('a(b)+c$.ts', 'a(b)+c$.ts'), true)
  assert.equal(globMatches('a(b)+c$.ts', 'abbc.ts'), false)

  // Pattern validation rejects empty, escaping, and unbounded patterns.
  assert.throws(() => validateRelativePattern(''), /required/i)
  assert.throws(() => validateRelativePattern('/etc/passwd'), /escapes/i)
  assert.throws(() => validateRelativePattern('../secret.txt'), /escapes/i)
  assert.throws(() => validateRelativePattern('a'.repeat(MAX_GLOB_PATTERN_LENGTH + 1)), /maximum length/i)

  const dir = await fs.mkdtemp(path.join(os.tmpdir(), 'tf-glob-test-'))
  try {
    const longName = `${'a'.repeat(80)}.ts`
    await fs.mkdir(path.join(dir, 'src', 'deep'), { recursive: true })
    await fs.mkdir(path.join(dir, 'node_modules', 'pkg'), { recursive: true })
    await fs.writeFile(path.join(dir, 'src', 'index.ts'), 'export {}\n')
    await fs.writeFile(path.join(dir, 'src', 'deep', longName), 'export {}\n')
    await fs.writeFile(path.join(dir, '.secret'), 'hidden\n')
    await fs.writeFile(path.join(dir, 'node_modules', 'pkg', 'ignored.ts'), 'export {}\n')

    const tsFiles = await collectFiles(dir, dir, 'src/**/*.ts', 100)
    assert.deepEqual(tsFiles, [`src/deep/${longName}`, 'src/index.ts'])

    const defaultNoHidden = await collectFiles(dir, dir, '*', 100)
    assert.ok(!defaultNoHidden.includes('.secret'), 'hidden files stay excluded without a dot segment')
    const explicitHidden = await collectFiles(dir, dir, '.*', 100)
    assert.deepEqual(explicitHidden, ['.secret'])

    // Adversarial backtracking patterns finish in linear-by-pattern time without hanging.
    const starBomb = `${'*a'.repeat(28)}*b`
    const globstarBomb = `${'**/'.repeat(24)}*.nope`
    const started = performance.now()
    const starHits = await collectFiles(dir, dir, starBomb, 100)
    const globstarHits = await collectFiles(dir, dir, globstarBomb, 100)
    const elapsedMs = performance.now() - started
    assert.deepEqual(starHits, [])
    assert.deepEqual(globstarHits, [])
    assert.ok(elapsedMs < 500, `expected bounded glob time, got ${elapsedMs.toFixed(1)}ms`)
  } finally {
    await fs.rm(dir, { recursive: true, force: true })
  }

  console.log('tool-patch glob tests passed')
}

main().catch((err) => {
  console.error(err)
  process.exit(1)
})
