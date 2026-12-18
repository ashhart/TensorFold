// Linear-time XML/PDF scanners matching the replaced regexes without quadratic backtracking on unclosed markup.

const WORD_CHAR = /\w/

// The next `open` at or after `from` that a word boundary follows, as `<tag\b` requires; -1 when there is none.
function tagStart(xml: string, open: string, from: number): number {
  for (let at = from; ; ) {
    const start = xml.indexOf(open, at)
    if (start < 0) return -1
    const next = xml[start + open.length]
    if (next === undefined || !WORD_CHAR.test(next)) return start
    at = start + 1
  }
}

/** /<tag\b([^>]*)\/?\s*>/g and /<tag\b([^>]*)\/?>/g: each opening tag's attribute text, a closing slash included. */
export function* xmlOpenTags(xml: string, tag: string): Generator<string> {
  const open = `<${tag}`
  for (let at = 0; ; ) {
    const start = tagStart(xml, open, at)
    if (start < 0) return
    const gt = xml.indexOf('>', start + open.length)
    if (gt < 0) return
    yield xml.slice(start + open.length, gt)
    at = gt + 1
  }
}

/** /<tag\b([^>]*)>([\s\S]*?)<\/tag>/g: each element's attribute text and body. No closing tag ahead ends the scan. */
export function* xmlElements(xml: string, tag: string): Generator<[attrs: string, body: string]> {
  const open = `<${tag}`
  const close = `</${tag}>`
  for (let at = 0; ; ) {
    const start = tagStart(xml, open, at)
    if (start < 0) return
    const gt = xml.indexOf('>', start + open.length)
    if (gt < 0) return
    const end = xml.indexOf(close, gt + 1)
    if (end < 0) return
    yield [xml.slice(start + open.length, gt), xml.slice(gt + 1, end)]
    at = end + close.length
  }
}

/** /<tag\b[\s\S]*?<\/tag>/g: each element whole, from its `<` through its closing tag. */
export function* xmlSpans(xml: string, tag: string): Generator<string> {
  const open = `<${tag}`
  const close = `</${tag}>`
  for (let at = 0; ; ) {
    const start = tagStart(xml, open, at)
    if (start < 0) return
    const end = xml.indexOf(close, start + open.length)
    if (end < 0) return
    yield xml.slice(start, end + close.length)
    at = end + close.length
  }
}

/** /<sheet\b[^>]*\br:id="([^"]+)"/ on a workbook: the first relationship id a sheet tag carries, or null. */
export function firstSheetRelationshipId(workbook: string): string | null {
  const open = '<sheet'
  const key = 'r:id="'
  for (let at = 0; ; ) {
    const start = tagStart(workbook, open, at)
    if (start < 0) return null
    const from = start + open.length
    const gt = workbook.indexOf('>', from)
    const limit = gt < 0 ? workbook.length : gt
    const tag = workbook.slice(from, limit)
    // the greedy [^>]* gives back from the tag's end, so the key nearest the end is tried first
    for (let k = tag.lastIndexOf(key); k > 0; k = tag.lastIndexOf(key, k - 1)) {
      if (WORD_CHAR.test(tag[k - 1])) continue
      const value = from + k + key.length
      const quote = workbook.indexOf('"', value)
      if (quote > value) return workbook.slice(value, quote)
    }
    // a sheet tag opening inside this one reads the same keys, so the scan resumes after the tag
    if (gt < 0) return null
    at = gt + 1
  }
}

/** content.match(/\bBT\b[\s\S]*?\bET\b/g): each text object from its BT through its ET, or null when there is none. */
export function pdfTextObjects(content: string): string[] | null {
  const begin = /\bBT\b/g
  const finish = /\bET\b/g
  const out: string[] = []
  for (let at = 0; ; ) {
    begin.lastIndex = at
    const opened = begin.exec(content)
    if (!opened) break
    finish.lastIndex = opened.index + 2
    const closed = finish.exec(content)
    if (!closed) break
    out.push(content.slice(opened.index, closed.index + 2))
    at = closed.index + 2
  }
  return out.length ? out : null
}

/** /\[((?:\s|.|\r|\n)*?)\]\s*TJ\b/g: inner text of each array a TJ operator shows. */
export function pdfTextArrays(block: string): string[] {
  const closer = /\]\s*TJ\b/y
  const out: string[] = []
  let closeAt = -1
  let closeEnd = -1
  let scanned = 0 // every `]` before this index was tested, and no TJ follows it
  for (let at = 0; ; ) {
    const open = block.indexOf('[', at)
    if (open < 0) break
    if (closeAt <= open) {
      closeAt = -1
      for (let j = block.indexOf(']', Math.max(scanned, open + 1)); j >= 0; j = block.indexOf(']', j + 1)) {
        closer.lastIndex = j
        if (closer.test(block)) {
          closeAt = j
          closeEnd = closer.lastIndex
          break
        }
        scanned = j + 1
      }
      if (closeAt < 0) break
    }
    out.push(block.slice(open + 1, closeAt))
    at = closeEnd
  }
  return out
}

// End index of a literal string at `open` as /\((?:\\.|[^\\)])*\)/ scans it, or -2 - p when unclosed.
function literalEnd(text: string, open: number): number {
  for (let i = open + 1; i < text.length; i++) {
    const ch = text[i]
    if (ch === ')') return i
    if (ch !== '\\') continue
    const next = text[i + 1]
    if (next === undefined || next === '\n' || next === '\r' || next === ' ' || next === ' ') return -2 - i
    i++
  }
  return -2 - text.length
}

export const PDF_SHOW_OPERATOR = /\s*(?:Tj|'|")\b/y

/** PDF literal (...) or hex <...> string tokens, optionally requiring sticky `operator` to follow. */
export function pdfStringTokens(text: string, operator: RegExp | null): string[] {
  const starts = /[(<]/g
  const hex = /<[\da-fA-F\s]+>/y
  const out: string[] = []
  let dead = 0 // a literal string opening before this index is known not to match
  for (let at = 0; ; ) {
    starts.lastIndex = at
    const found = starts.exec(text)
    if (!found) break
    const open = found.index
    const literal = text[open] === '('
    let end = -1
    if (literal) {
      if (open >= dead) {
        const close = literalEnd(text, open)
        // a string that opens inside one that cannot close reaches the same place and cannot close either
        if (close < 0) dead = Math.max(dead, -2 - close)
        else end = close + 1
      }
    } else {
      hex.lastIndex = open
      if (hex.test(text)) end = hex.lastIndex
    }
    if (end >= 0) {
      let after = end
      if (operator) {
        operator.lastIndex = end
        after = operator.test(text) ? operator.lastIndex : -1
      }
      if (after >= 0) {
        out.push(text.slice(open, end))
        at = after
        continue
      }
      // and one that opens inside a closed string closes where it does, before the same missing operator
      if (literal) dead = Math.max(dead, end - 1)
    }
    at = open + 1
  }
  return out
}

const PDF_DICTIONARY_REACH = 4000

/** Next /<<(?:[\s\S]{0,4000}?)>>\s*stream\r?\n/g head at or after `from` (calls must be monotonic). */
export function pdfStreamHeads(binary: string): (from: number) => { dict: string; end: number } | null {
  const head = />>\s*stream\r?\n/y
  let closeAt = -1
  let closeEnd = -1
  let scanned = 0 // every `>>` before this index was tested, and no stream keyword follows it
  return (from) => {
    for (let at = from; ; ) {
      const open = binary.indexOf('<<', at)
      if (open < 0) return null
      const first = open + 2
      if (closeAt < first) {
        closeAt = -1
        for (let j = binary.indexOf('>>', Math.max(scanned, first)); j >= 0; j = binary.indexOf('>>', j + 1)) {
          head.lastIndex = j
          if (head.test(binary)) {
            closeAt = j
            closeEnd = head.lastIndex
            break
          }
          scanned = j + 1
        }
        if (closeAt < 0) return null
      }
      if (closeAt - first <= PDF_DICTIONARY_REACH) return { dict: binary.slice(open, closeEnd), end: closeEnd }
      at = open + 1
    }
  }
}
