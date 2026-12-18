import assert from 'node:assert/strict'
import { jsx, load } from '../components/reading/reading-test-harness'

const clsx = (...values: unknown[]) => values.filter((value) => typeof value === 'string' && value).join(' ')
const { providerBrand, brandLabel } = load('src/lib/brand.tsx', { clsx: { __esModule: true, default: clsx }, 'react/jsx-runtime': jsx })

// The OpenCode server preset has no base URL or source, so its transport is the only thing naming it.
const preset = { name: 'OpenCode', transport: 'opencode', baseUrl: '', kind: 'cloud' }
assert.equal(providerBrand(preset), 'opencode')
assert.equal(brandLabel(providerBrand(preset)), 'OpenCode')
assert.equal(providerBrand({ ...preset, name: 'Team agents', kind: 'local' }), 'opencode', 'a renamed or local server keeps its mark')

// Other transports and names keep their existing brands.
assert.equal(providerBrand({ name: 'Codex', transport: 'codex-cli' }), 'codex')
assert.equal(providerBrand({ name: 'Kilo', transport: 'kilo', baseUrl: '', kind: 'cloud' }), 'custom')
assert.equal(providerBrand({ name: 'Ollama', source: 'ollama', kind: 'local' }), 'ollama')
assert.equal(providerBrand({ name: 'My server', baseUrl: 'http://localhost:8080/v1', kind: 'local' }), 'local')

console.log('brand: OpenCode providers get the OpenCode mark')
