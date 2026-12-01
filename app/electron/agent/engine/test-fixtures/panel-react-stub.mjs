// Minimal hook stub so the request-log regression can drive the real panel component body
// across renders without a DOM: state persists between startRender() calls for one mount.
let states = []
let index = 0
export function startRender() { index = 0 }
export function resetPanel() { states = []; ran.clear(); index = 0 }
export function useState(init) {
  const i = index++
  if (!(i in states)) states[i] = typeof init === 'function' ? init() : init
  return [states[i], (next) => { states[i] = typeof next === 'function' ? next(states[i]) : next }]
}
export function useRef(init) {
  const i = index++
  if (!(i in states)) states[i] = { current: init }
  return states[i]
}
export function useCallback(fn) { return fn }
export function useSyncExternalStore(_subscribe, get) { return get() }
export function useDebugValue() { /* no-op */ }
export function useMemo(fn) { return fn() }
export function useReducer(reducer, init) { return [init, (action) => reducer(init, action)] }
// Minimal zustand `create`: one snapshot object, the hook selects from it synchronously.
export function create(init) {
  const build = (initializer) => {
    let state = {}
    const set = (next) => { Object.assign(state, typeof next === 'function' ? next(state) : next) }
    const get = () => state
    if (typeof initializer === 'function') state = initializer(set, get) || {}
    else state = initializer ?? {}
    return (selector) => (typeof selector === 'function' ? selector(state) : state)
  }
  return init === undefined ? build : build(init)
}
// One mount per resetPanel(): the mount effect fires on the first render only, like the
// component's useEffect(..., [load]) with a stable load. resetPanel clears the record.
const ran = new Set()
export function useEffect(fn) {
  const i = index++
  if (ran.has(i)) return
  ran.add(i)
  fn()
}
