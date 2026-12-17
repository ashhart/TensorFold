import katex from 'katex'

export const MATH_LIMITS = { input: 4096, output: 250_000, expansions: 200, size: 20 } as const
export interface MathRenderer { renderToString(input: string, options: Record<string, unknown>): string }
export type MathResult = { ok: true; html: string } | { ok: false; reason: string }
export type SafeMathHtmlResult = { ok: true; html: unknown } | { ok: false; reason: string }

type MathHtmlPolicy = { createHTML(value: string): unknown }
type MathTrustedTypesFactory = { createPolicy(name: string, rules: { createHTML(value: string): string }): MathHtmlPolicy }

const policyByFactory = new WeakMap<object, MathHtmlPolicy | null>()

function vontraMathPolicy(scope: any = globalThis): MathHtmlPolicy | null | undefined {
  const factory = scope?.trustedTypes as MathTrustedTypesFactory | undefined
  if (!factory?.createPolicy) return undefined
  if (policyByFactory.has(factory)) return policyByFactory.get(factory) ?? null
  try {
    const policy = factory.createPolicy('vontra', { createHTML: (html) => html })
    policyByFactory.set(factory, policy)
    return policy
  } catch {
    policyByFactory.set(factory, null)
    return null
  }
}

export function renderBoundedMath(expression: string, displayMode = false, renderer: MathRenderer = katex): MathResult {
  if (!expression.trim()) return { ok: false, reason: 'Empty formula.' }
  if (expression.length > MATH_LIMITS.input) return { ok: false, reason: 'Formula is too large to render.' }
  // Reject extension/macro controls before invoking the renderer. Each formula
  // gets a fresh macro object, so one message cannot change another formula.
  if (/\\(?:html\w*|href|url|includegraphics|def|gdef|edef|xdef|newcommand|renewcommand|let|futurelet|catcode|input|include|require)\b/i.test(expression)) return { ok: false, reason: 'This formula uses an unsupported command.' }
  try {
    const html = renderer.renderToString(expression, { displayMode, throwOnError: true, trust: false, strict: 'error', maxExpand: MATH_LIMITS.expansions, maxSize: MATH_LIMITS.size, macros: {}, output: 'htmlAndMathml', globalGroup: false })
    if (html.length > MATH_LIMITS.output || /<(?:script|iframe|object|embed|img|a|foreignObject|video|audio|source|link|style)\b|\bon\w+\s*=|(?:src|href)\s*=/i.test(html)) return { ok: false, reason: 'Formula output exceeded the safe rendering limits.' }
    return { ok: true, html }
  } catch { return { ok: false, reason: 'Formula could not be rendered. The source is shown.' } }
}

export function renderSafeMathHtml(
  expression: string,
  displayMode = false,
  renderer: MathRenderer = katex,
  scope: any = globalThis,
): SafeMathHtmlResult {
  const rendered = renderBoundedMath(expression, displayMode, renderer)
  if (!rendered.ok) return rendered
  const policy = vontraMathPolicy(scope)
  if (policy === undefined) return { ok: true, html: rendered.html }
  if (!policy) return { ok: false, reason: 'Formula could not be rendered. The source is shown.' }
  try {
    return { ok: true, html: policy.createHTML(rendered.html) }
  } catch {
    return { ok: false, reason: 'Formula could not be rendered. The source is shown.' }
  }
}
