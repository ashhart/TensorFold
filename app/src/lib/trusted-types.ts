type TrustedPolicyFactory = {
  createPolicy(name: string, rules: {
    createHTML?(value: string): string
    createScript?(value: string): string
    createScriptURL?(value: string): string
  }): unknown
  getPolicyNames?(): string[]
}

export type VontraHtmlPolicy = { createHTML(value: string): unknown }

const vontraPolicyByFactory = new WeakMap<object, VontraHtmlPolicy | null>()

// Lazily create and cache the allow-listed vontra HTML policy per TrustedTypes factory.
export function getVontraHtmlPolicy(scope: any = globalThis): VontraHtmlPolicy | null | undefined {
  const factory = scope?.trustedTypes as TrustedPolicyFactory | undefined
  if (!factory?.createPolicy) return undefined
  if (vontraPolicyByFactory.has(factory)) return vontraPolicyByFactory.get(factory) ?? null
  try {
    const policy = factory.createPolicy('vontra', { createHTML: (html) => html }) as VontraHtmlPolicy
    vontraPolicyByFactory.set(factory, policy)
    return policy
  } catch {
    vontraPolicyByFactory.set(factory, null)
    return null
  }
}

// Fail closed at the Trusted Types boundary. The CSP enforces TT for script sinks
// and nothing in the app assigns HTML through them, so the default policy must not
// "sanitize": a regex blocklist is bypassable (e.g. `java\tscript:` slips past URL
// parsing) and would silently launder any future sink. Throwing here also squats
// the `default` name so nothing else can register a laundering policy later.
export function installDefaultTrustedTypesPolicy(scope: any = globalThis): boolean {
  const factory = scope.trustedTypes as TrustedPolicyFactory | undefined
  if (!factory?.createPolicy) return false
  if (factory.getPolicyNames?.().includes('default')) return true
  factory.createPolicy('default', {
    createHTML: () => {
      throw new TypeError('Blocked HTML sink: this app registers no Trusted Types HTML policy.')
    },
    createScript: (value) => {
      if (value) throw new TypeError('Inline script text is not allowed.')
      return value
    },
    createScriptURL: (value) => {
      const base = String(scope.location?.href ?? 'file:///')
      const url = new URL(value, base)
      const current = new URL(base)
      // Opaque origins (data:, javascript:, about: and file: itself) all read "null" and never match each other.
      const sameOrigin = url.origin !== 'null' && url.origin === current.origin
      if (url.protocol === 'blob:' || sameOrigin || (url.protocol === 'file:' && current.protocol === 'file:')) return url.href
      throw new TypeError('Cross-origin script URLs are not allowed.')
    },
  })
  return true
}

installDefaultTrustedTypesPolicy()
