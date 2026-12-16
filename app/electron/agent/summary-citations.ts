import type { ConnectorSourceRef } from './types'

export interface SourceCitedSummary {
  summary: string
  sources: ConnectorSourceRef[]
}

export function ensureSummaryCitations<T extends SourceCitedSummary>(result: T): T {
  const summary = result.summary.trim()
  const sources = result.sources ?? []
  if (!sources.length) {
    return {
      ...result,
      summary: hasSourcesSection(summary) ? summary : `${summary}\n\nSources: none.`,
    }
  }
  const missing = sources.filter((source) => !citesSource(summary, source.id))
  if (!missing.length && hasSourcesSection(summary)) return { ...result, summary }
  const lines = missing.length ? missing.map(formatSourceLine) : sources.map(formatSourceLine)
  return {
    ...result,
    summary: `${summary}\n\n${hasSourcesSection(summary) ? 'Additional sources:' : 'Sources:'}\n${lines.join('\n')}`,
  }
}

// An id cites a source only where it ends: `email:a:INBOX:12` inside `email:a:INBOX:123` names another message.
function citesSource(summary: string, id: string): boolean {
  if (!id) return true
  for (let at = summary.indexOf(id); at >= 0; at = summary.indexOf(id, at + 1)) {
    if (!/^(?:[\w-]|[.:/][\w-])/.test(summary.slice(at + id.length, at + id.length + 2))) return true
  }
  return false
}

function hasSourcesSection(summary: string): boolean {
  return /(^|\n)Sources:/i.test(summary)
}

function formatSourceLine(source: ConnectorSourceRef): string {
  const detail = [source.title, source.excerpt].map((value) => value?.trim()).filter(Boolean).join(' | ')
  return `- ${source.id}${detail ? ` | ${detail}` : ''}`
}
