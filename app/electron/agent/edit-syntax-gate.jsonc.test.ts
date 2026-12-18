import assert from 'node:assert/strict'
import { checkEditedSyntax } from './edit-syntax-gate'

const tsconfig = [
  '{',
  '  // Bundler mode',
  '  "compilerOptions": {',
  '    "target": "ES2022", /* matches Node 22 */',
  '    "paths": { "@app": ["./src/app"] },',
  '    "baseUrl": "https://example.com/a//b",',
  '  },',
  '  "include": ["src", "vite.config.ts",],',
  '}',
].join('\n')
for (const file of ['tsconfig.json', 'web/tsconfig.app.json', '/srv/app/jsconfig.json', '.vscode/settings.json', '.devcontainer/devcontainer.json', 'svc\\.vscode\\launch.json']) {
  assert.deepEqual(await checkEditedSyntax(file, tsconfig), { checked: true, ok: true }, `${file} may hold comments and trailing commas`)
}

const broken = await checkEditedSyntax('tsconfig.json', '{\n  // a comment\n  "compilerOptions": {\n')
assert.equal(broken.checked, true)
assert.equal(broken.ok, false, 'a JSONC file that does not parse is still refused')
assert.equal((await checkEditedSyntax('tsconfig.json', '{ "a": "/* not a comment */", "b": "x // y" }')).ok, true)
assert.equal((await checkEditedSyntax('tsconfig.json', '{ "a": "x", // b\n "c": 1 } }')).ok, false)

for (const file of ['package.json', 'data/tsconfig-report.json', 'mytsconfig.json']) {
  assert.equal((await checkEditedSyntax(file, tsconfig)).ok, false, `${file} is strict JSON`)
}

for (const newline of ['\r', '\r\n', '\n']) {
  const commented = ['{', '// note', '"include": []', '}'].join(newline)
  for (const path of ['tsconfig.json', '.vscode/settings.json']) {
    assert.deepEqual(await checkEditedSyntax(path, commented), { checked: true, ok: true })
  }
  const strict = await checkEditedSyntax('package.json', commented)
  assert.equal(strict.checked, true)
  assert.equal(strict.ok, false, 'ordinary JSON remains strict with every line ending')
}

// Commas may follow complete values, but cannot supply missing properties or elements.
const malformed = [
  '{,}', '[,]', '{"compilerOptions":{,}}', '{"files":[,]}',
  '{ /* empty */ , // still empty\r\n}', '[1,,]', '{"a":1,,}', '{"a":,}',
  '{"a",}', '[true false,]', '[1 2,]', '[tru,]', '[1e,]',
  '{"a":"raw\n// text\n"}', '{"a":"raw\r// text\r"}',
  '{"a":"unterminated // text}', '{"a":1, /* unterminated }',
]
for (const file of ['tsconfig.json', '.vscode/settings.json']) {
  for (const content of malformed) {
    const result = await checkEditedSyntax(file, content)
    assert.equal(result.checked, true)
    assert.equal(result.ok, false, `${file} must reject ${JSON.stringify(content)}`)
    assert.ok(result.error?.startsWith('JSON parse error:'))
  }
  for (const content of [
    '{}', '[]', '{"files":["a.ts",],}', '[true, false, null, -1.25e+2, {}, [],]',
    '{"a":1, /* done */}', '[1, // done\r\n]', '{"a":{"b":2,},"c":[3,],}',
    JSON.stringify({ text: 'quote " // /* */ , } ] \\ end' }),
  ]) assert.deepEqual(await checkEditedSyntax(file, content), { checked: true, ok: true })
}

console.log('syntax gate: JSONC trailing commas require a preceding value')
