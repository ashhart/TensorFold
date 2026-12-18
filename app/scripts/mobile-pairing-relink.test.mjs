import assert from 'node:assert/strict'
import fs from 'node:fs'
import path from 'node:path'
import vm from 'node:vm'
import { createRequire } from 'node:module'
const require = createRequire(import.meta.url)
const ts = require('typescript')
const src = path.resolve('mobile/src')
const link = 'https://outside.invalid/#pair=fictional-onetime-code'
const deepLink = `tensorfold-mobile://pair?link=${encodeURIComponent(link)}`

// Hook slots for one component: state, refs and effect dependencies persist across its renders.
function hooks() {
  const slots = []; let cursor = 0; let pending = []; let dirty = true; let last
  const same = (a, b) => a && b && a.length === b.length && a.every((x, i) => Object.is(x, b[i]))
  const React = {
    createContext: () => ({ Provider: 'provider' }),
    useState(initial) { const i = cursor++; if (!(i in slots)) slots[i] = typeof initial === 'function' ? initial() : initial; return [slots[i], next => { slots[i] = typeof next === 'function' ? next(slots[i]) : next; dirty = true }] },
    useRef(initial) { const i = cursor++; return slots[i] ??= { current: initial } },
    useMemo(fn, deps) { const i = cursor++; if (!slots[i] || !same(slots[i].deps, deps)) slots[i] = { deps, value: fn() }; return slots[i].value },
    useCallback(fn, deps) { return React.useMemo(() => fn, deps) },
    useEffect(fn, deps) { const i = cursor++; if (!slots[i] || !same(slots[i].deps, deps)) { const previous = slots[i]; slots[i] = { deps }; pending.push(() => { previous?.cleanup?.(); slots[i].cleanup = fn() }) } },
  }
  return { React, touch() { dirty = true }, run(component) { for (let i = 0; dirty && i < 20; i++) { dirty = false; cursor = 0; last = component(); const effects = pending; pending = []; for (const effect of effects) effect() } return last } }
}

// Runs production TypeScript with the given modules replaced; every other relative import is the real file.
function loader(mocks) {
  const cache = new Map()
  return function load(file) {
    if (cache.has(file)) return cache.get(file)
    const module = { exports: {} }; cache.set(file, module.exports)
    const compiled = ts.transpileModule(fs.readFileSync(file, 'utf8'), { compilerOptions: { module: ts.ModuleKind.CommonJS, target: ts.ScriptTarget.ES2022, jsx: ts.JsxEmit.ReactJSX } }).outputText
    const real = id => { const base = path.resolve(path.dirname(file), id); return load(fs.existsSync(`${base}.ts`) ? `${base}.ts` : `${base}.tsx`) }
    vm.runInNewContext(`(function(require,module,exports){${compiled}\n})`, { URL, URLSearchParams, AbortController, TextDecoder, Date, setTimeout: () => 1, clearTimeout() {}, __DEV__: false })(id => id in mocks ? mocks[id] : real(id), module, module.exports)
    return module.exports
  }
}

const nodes = tree => tree == null || typeof tree !== 'object' ? [] : Array.isArray(tree) ? tree.flatMap(nodes) : [tree, ...nodes(tree.props?.children)]

// Production provider and pairing screen, offline and unpaired, with no native modules.
function phone() {
  const provider = hooks(); const form = hooks(); let value; let tree; let urlListener
  const { SessionProvider } = loader({
    react: provider.React,
    'react/jsx-runtime': { jsx: (_type, props) => { value = props.value; return props } },
    'react-native': { Platform: { OS: 'ios' }, AppState: { currentState: 'background', addEventListener: () => ({ remove() {} }) }, Linking: { getInitialURL: async () => null, addEventListener: (_event, listener) => { urlListener = listener; return { remove() {} } } } },
    'expo-secure-store': { WHEN_UNLOCKED_THIS_DEVICE_ONLY: 'unlocked-device-only', getItemAsync: async () => null, deleteItemAsync: async () => {}, setItemAsync: async () => {} },
    './pinned-fetch': { fetchForPin: () => async () => { throw new Error('Unexpected network') } },
    './watch-native': { disableBackgroundWatch: async () => {} },
  })(path.join(src, 'lib/session.tsx'))
  const element = (type, props) => ({ type, props })
  const { Pairing } = loader({
    react: form.React,
    'react/jsx-runtime': { jsx: element, jsxs: element, Fragment: 'Fragment' },
    'react-native': { KeyboardAvoidingView: 'KeyboardAvoidingView', Platform: { OS: 'ios' }, ScrollView: 'ScrollView', View: 'View' },
    'expo-router': { router: { replace() {}, push() {} } },
    'react-native-safe-area-context': { SafeAreaView: 'SafeAreaView' },
    '../lib/session': { useSession: () => value },
    './ui': { Body: 'Body', Brand: 'Brand', Button: 'Button', Field: 'Field', Heading: 'Heading', Notice: 'Notice', layout: { page: {}, content: {}, card: {} }, useColors: () => ({}) },
  })(path.join(src, 'components/Pairing.tsx'))
  const find = id => nodes(tree).find(node => node.props?.testID === id)
  return {
    get value() { return value },
    async settle() { for (let i = 0; i < 4; i++) { provider.run(() => SessionProvider({ children: null })); form.touch(); tree = form.run(() => Pairing()); await new Promise(resolve => setImmediate(resolve)) } },
    open(url) { urlListener({ url }) },
    field: id => find(id).props.value,
    type(id, text) { find(id).props.onChangeText(text) },
    press(id) { find(id).props.onPress() },
  }
}

{
  // The user accepts a link, clears the code, then opens and accepts the same link again.
  const p = phone(); await p.settle()
  p.open(deepLink); await p.settle(); p.press('pair-offer-accept'); await p.settle()
  assert.equal(p.field('pair-code'), link)
  p.type('pair-code', ''); await p.settle()
  assert.equal(p.field('pair-code'), '')
  p.open(deepLink); await p.settle(); p.press('pair-offer-accept'); await p.settle()
  assert.equal(p.field('pair-code'), link, 'The same link accepted again must fill the cleared form again')
  assert.equal(p.field('pair-host'), 'https://outside.invalid')
}
{
  // The scanner hands over the same QR link twice; the second scan follows an edit of the code field.
  const p = phone(); await p.settle()
  p.value.setPairingLink(link); await p.settle()
  assert.equal(p.field('pair-code'), link)
  p.type('pair-code', 'fictional-typed-code'); await p.settle()
  p.value.setPairingLink(link); await p.settle()
  assert.equal(p.field('pair-code'), link, 'Scanning the same QR code again must replace the edited code')
  assert.equal(p.value.pairingLink, '', 'The form takes the link once; nothing waits to refill it later')
}
console.log('mobile pairing: the same pairing link fills the form each time it is scanned or accepted')
