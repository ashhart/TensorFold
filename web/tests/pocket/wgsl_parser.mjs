/** Parses the WGSL subset of forward.wgsl, with the grammar's limits on mixing operators without parentheses. */

const KEYWORDS = `alias break case const const_assert continue continuing default diagnostic discard else enable false
  fn for if let loop override requires return struct switch true var while`.split(/\s+/)

const RESERVED = new Set(`
  NULL Self abstract active alignas alignof as asm asm_fragment async attribute auto await become binding_array
  cast catch class co_await co_return co_yield coherent column_major common compile compile_fragment concept const_cast
  consteval constexpr constinit crate debugger decltype delete demote demote_to_helper do dynamic_cast enum
  explicit export extends extern external fallthrough filter final finally friend from fxgroup get goto
  groupshared highp impl implements import inline instanceof interface layout lowp macro macro_rules match
  mediump meta mod module move mut mutable namespace new nil noexcept noinline nointerpolation non_coherent
  noncoherent noperspective null nullptr of operator package packoffset partition pass patch pixelfragment precise
  precision premerge priv protected pub public readonly ref regardless register reinterpret_cast require
  resource restrict self set shared sizeof smooth snorm static static_assert static_cast std subroutine super
  target template this thread_local throw trait try type typedef typeid typename typeof union unless unorm
  unsafe unsized use using varying virtual volatile wgsl where with writeonly yield
`.trim().split(/\s+/))

const BLANK = /\s+|\/\/[^\n]*/.source
const WORD = /0x[0-9a-fA-F]+[iu]?|\d+[iu]?|[A-Za-z_]\w*/.source
const SIGNS = /<<=|>>=|&&|\|\||<<|>>|<=|>=|==|!=|\+\+|--|->|[-+*/%&|^]=|[-+*/%&|^!~<>=(){}[\].,;:@]/.source
const TOKEN = new RegExp(`${BLANK}|${WORD}|${SIGNS}`, 'y')

function tokenize(source) {
  const tokens = []
  TOKEN.lastIndex = 0
  while (TOKEN.lastIndex < source.length) {
    const at = TOKEN.lastIndex
    const match = TOKEN.exec(source)
    if (!match) throw new Error(`WGSL: unexpected character at line ${source.slice(0, at).split('\n').length}`)
    if (!/^(\s|\/\/)/.test(match[0])) tokens.push({ text: match[0], line: source.slice(0, at).split('\n').length })
  }
  return tokens
}

const RELATIONAL = new Set(['<', '>', '<=', '>=', '==', '!='])
const ASSIGN = new Set(['=', '+=', '-=', '*=', '/=', '%=', '&=', '|=', '^=', '<<=', '>>='])

class Parser {
  constructor(source) {
    this.tokens = tokenize(source)
    this.at = 0
  }

  get text() {
    return this.tokens[this.at]?.text
  }

  fail(message) {
    throw new Error(`WGSL line ${this.tokens[this.at]?.line ?? 'end'}: ${message}, found '${this.text}'`)
  }

  accept(text) {
    if (this.text !== text) return false
    this.at++
    return true
  }

  expect(text) {
    if (!this.accept(text)) this.fail(`expected '${text}'`)
  }

  name() {
    const { text } = this
    if (!/^[A-Za-z_]\w*$/.test(text ?? '') || KEYWORDS.includes(text)) this.fail('expected a name')
    if (RESERVED.has(text) || text === '_' || text.startsWith('__')) this.fail('the name is reserved')
    this.at++
    return text
  }

  type() {
    const name = this.name()
    if (!this.accept('<')) return { name: { vec2u: 'vec2<u32>', vec3u: 'vec3<u32>' }[name] ?? name }
    const inner = this.type()
    this.expect('>')
    return { name: `${name}<${inner.name}>`, inner }
  }

  attributes() {
    const out = {}
    while (this.accept('@')) {
      const name = this.name()
      out[name] = []
      if (this.accept('(')) {
        do out[name].push(this.tokens[this.at++].text); while (this.accept(','))
        this.expect(')')
      }
    }
    return out
  }

  fields(end) {
    const out = []
    while (!this.accept(end)) {
      const attributes = this.attributes()
      const name = this.name()
      this.expect(':')
      out.push({ name, type: this.type(), attributes })
      if (!this.accept(',')) {
        this.expect(end)
        break
      }
    }
    return out
  }

  module() {
    const module = { structs: [], constants: [], bindings: [], functions: [] }
    while (this.at < this.tokens.length) {
      const attributes = this.attributes()
      const { line } = this.tokens[this.at]
      if (this.accept('struct')) {
        const name = this.name()
        this.expect('{')
        module.structs.push({ name, fields: this.fields('}') })
      } else if (this.accept('const')) {
        const name = this.name()
        this.expect('=')
        module.constants.push({ name, value: this.expression(), line })
        this.expect(';')
      } else if (this.accept('var')) {
        this.expect('<')
        const space = [this.name()]
        if (this.accept(',')) space.push(this.name())
        this.expect('>')
        const name = this.name()
        this.expect(':')
        module.bindings.push({ name, space, type: this.type(), attributes })
        this.expect(';')
      } else if (this.accept('fn')) {
        const name = this.name()
        this.expect('(')
        const params = this.fields(')')
        const result = this.accept('->') ? this.type() : null
        module.functions.push({ name, params, result, attributes, body: this.block(), line })
      } else this.fail('expected a declaration')
    }
    return module
  }

  block() {
    this.expect('{')
    const body = []
    while (!this.accept('}')) body.push(this.statement())
    return body
  }

  condition() {
    this.expect('(')
    const value = this.expression()
    this.expect(')')
    return value
  }

  statement() {
    const { line } = this.tokens[this.at]
    if (this.accept('if')) {
      const node = { kind: 'if', line, test: this.condition(), yes: this.block(), no: null }
      if (this.accept('else')) node.no = this.text === 'if' ? [this.statement()] : this.block()
      return node
    }
    if (this.accept('for')) {
      this.expect('(')
      const start = this.simple()
      this.expect(';')
      const test = this.expression()
      this.expect(';')
      const next = this.simple()
      this.expect(')')
      return { kind: 'for', line, start, test, next, body: this.block() }
    }
    if (this.accept('switch')) return this.switch(line)
    if (this.accept('return')) {
      const value = this.text === ';' ? null : this.expression()
      this.expect(';')
      return { kind: 'return', line, value }
    }
    const node = this.simple()
    this.expect(';')
    return node
  }

  switch(line) {
    const value = this.condition()
    const cases = []
    this.expect('{')
    while (!this.accept('}')) {
      const match = this.accept('default') ? null : (this.expect('case'), this.expression())
      this.expect(':')
      cases.push({ match, body: this.block() })
    }
    if (cases.filter((c) => c.match === null).length !== 1) this.fail('a switch needs exactly one default')
    return { kind: 'switch', line, value, cases }
  }

  /** A declaration, assignment, increment or call, without its semicolon. */
  simple() {
    const { line, text } = this.tokens[this.at]
    if (text === 'let' || text === 'var') {
      this.at++
      const name = this.name()
      const type = this.accept(':') ? this.type() : null
      this.expect('=')
      return { kind: text, line, name, type, value: this.expression() }
    }
    const target = this.primary()
    if (target.kind === 'call') return { kind: 'run', line, call: target }
    if (this.accept('++')) return { kind: 'assign', line, target, op: '+=', value: { kind: 'number', text: '1' } }
    if (!ASSIGN.has(this.text)) this.fail('expected an assignment')
    return { kind: 'assign', line, target, op: this.tokens[this.at++].text, value: this.expression() }
  }

  /** `||` and `&&` do not mix, and neither takes a bare bitwise operand, without parentheses. */
  expression() {
    const { line } = this.tokens[this.at]
    const first = this.unary()
    if (['&', '|', '^'].includes(this.text)) {
      const op = this.text
      let left = first
      while (this.accept(op)) left = { kind: 'binary', op, line, left, right: this.unary() }
      if (/^([-+*/%&|^]|<<|>>|[<>]=?|[!=]=|&&|\|\|)$/.test(this.text)) this.fail(`'${op}' needs parentheses here`)
      return left
    }
    let left = this.relational(first)
    const op = this.text
    if (op !== '&&' && op !== '||') return left
    while (this.accept(op)) left = { kind: 'logic', op, line, left, right: this.relational(this.unary()) }
    if (['&&', '||', '&', '|', '^'].includes(this.text)) this.fail(`'${op}' needs parentheses here`)
    return left
  }

  relational(first) {
    const left = this.shift(first)
    if (!RELATIONAL.has(this.text)) return left
    const { text: op, line } = this.tokens[this.at++]
    return { kind: 'compare', op, line, left, right: this.shift(this.unary()) }
  }

  /** A shift takes unary operands on both sides; sums and products bind tighter than comparisons only. */
  shift(first) {
    if (this.text === '<<' || this.text === '>>') {
      const { text: op, line } = this.tokens[this.at++]
      return { kind: 'binary', op, line, left: first, right: this.unary() }
    }
    let left = this.product(first)
    while (this.text === '+' || this.text === '-') {
      const { text: op, line } = this.tokens[this.at++]
      left = { kind: 'binary', op, line, left, right: this.product(this.unary()) }
    }
    if (this.text === '<<' || this.text === '>>') this.fail('a shift operand needs parentheses')
    return left
  }

  product(first) {
    let left = first
    while (['*', '/', '%'].includes(this.text)) {
      const { text: op, line } = this.tokens[this.at++]
      left = { kind: 'binary', op, line, left, right: this.unary() }
    }
    return left
  }

  unary() {
    const { text, line } = this.tokens[this.at]
    if (['-', '!', '~'].includes(text)) {
      this.at++
      return { kind: 'unary', op: text, line, value: this.unary() }
    }
    return this.primary()
  }

  primary() {
    const { text, line } = this.tokens[this.at]
    let node
    if (this.accept('(')) {
      node = this.expression()
      this.expect(')')
    } else if (/^\d/.test(text)) {
      this.at++
      node = { kind: 'number', text, line }
    } else if (text === 'true' || text === 'false') {
      this.at++
      node = { kind: 'bool', value: text === 'true', line }
    } else {
      const name = this.name()
      node = { kind: 'name', name, line }
      if (this.accept('(')) {
        const args = []
        while (!this.accept(')')) {
          args.push(this.expression())
          if (!this.accept(',') && this.text !== ')') this.fail("expected ',' or ')'")
        }
        node = { kind: 'call', name, args, line }
      }
    }
    for (;;) {
      if (this.accept('.')) node = { kind: 'member', value: node, field: this.name(), line }
      else if (this.accept('[')) {
        node = { kind: 'index', value: node, index: this.expression(), line }
        this.expect(']')
      } else return node
    }
  }
}

export function parseWgsl(source) {
  return new Parser(source).module()
}
