"""Exactness pins for the zero-lossy gate: a change may not drop a pin that keeps served math exact, never run."""
from collections import Counter
import re
from pr_check_lexer import Lexed, detected, opener, zig_test_lines

# A setter's literal argument: `:`, `=`, `"`, `,`, `(`, `.{`, `[`, C casts, `@as(T, ` and `@intCast(` (nested).
CAST = (r'(?:[.@]?[{\[(]\s*|\(\s*[A-Za-z_][\w.]*\s*\)\s*|@as\s*\(\s*[A-Za-z_][\w.]*\s*,\s*'
        r'|@(?:intCast|bitCast|truncate|enumFromInt|intFromBool|as)\s*\(\s*)')
ARG = r'["\']?\s*,?\s*(?:(?<![=!<>])[:=](?!=)\s*)?(?:' + CAST + r')*'

# Without these pins nvcc and clang contract a * b + c into one FMA and Metal builds fast math by default.
# A whole-file pin stays while its file does; a flag pin stays with the element (array, call or entry) holding it.
FILE_PINS = (
    ('contraction-off pragma', re.compile(
        r'#\s*pragma\s+(?:(?:METAL|clang)\s+fp\s+contract\s*\(\s*of[f]\s*\)|(?:STDC|OPENCL)\s+FP_CONTRACT\s+OF[F]\b)')),
    ('safe Metal math setting', re.compile(
        r'\bsetMathMode\b:?' + ARG + r'0+(?![\w.])|\bMTLMathModeSaf[e]\b'
        r'|\b(?:set)?[Ff]astMathEnabled\b["\']?\s*:?' + ARG + r'\s*(?:[:=](?!=))?\s*(?:NO|false|0)\b')),
)
FLAG_PINS = (
    ('FMA contraction pin', re.compile(r'(?<![\w-])(?:--?fmad[= ]fals[e]|-ffp-contract[= ]of[f])(?![\w-])')),
    ('exact-math compiler pin', re.compile(
        r'(?<![\w-])(?:-fno-fast-mat[h]|-fmetal-math-mode=saf[e]|--?ftz[= ]fals[e]|--?prec-(?:div|sqrt)[= ]tru[e]'
        r'|-fdenormal-fp-math(?:-f32)?=iee[e])(?![\w-])')),
)
PIN_HINT = re.compile(r'fmad|contract|fast-math|math-mode|setmathmode|mathmodesafe|fastmathenabled|ftz|prec-|denormal',
                      re.I)
# Flag literals and bare flags, taken out of an element's text so that dropping a flag leaves the element itself.
FLAG_TOKEN = re.compile(r'"-[^"\n]*"|\'-[^\'\n]*\'|(?<![\w"\'-])--?[A-Za-z][\w.=+,/-]*')
SPACE = re.compile(r'[\s,]+')
LITERAL = re.compile(r'"[^"]*"|\'[^\']*\'')
# Text before a `{` that opens a code block (a function or `if` body), not an initializer.
BLOCK_BEFORE = re.compile(r'(?:\)|=>|\b(?:else|do|try|comptime|defer|errdefer|struct|union|enum)|^)\s*$')
# Four plain words in a row: a string holding them is a sentence (a prompt or a message) that quotes a flag.
SENTENCE = re.compile(r'(?<![\w-])[A-Za-z]{2,}(?:[ \t]+[A-Za-z]{2,}){3}(?![\w-])')
LOST = '{}:{}: removed {}; served paths stay bit-exact (zero-lossy rule)'


def normal(text):
    """`text` with flags taken out and blanks and commas collapsed."""
    return SPACE.sub(' ', FLAG_TOKEN.sub('', text)).strip()


def closer(blank, i):
    """Offset just past the bracket closing the opener at `i` of string-blanked text (the end when unclosed)."""
    depth = 0
    for j in range(i, len(blank)):
        if blank[j] in '([{':
            depth += 1
        elif blank[j] in ')]}':
            depth -= 1
            if depth == 0:
                return j + 1
    return len(blank)


def element(lexed, start):
    """Identity of what holds a flag at `start`: its array with the call or entry around it, from that line on."""
    blank, code = lexed.blank_text, lexed.code_text
    inner = opener(blank, start)
    if inner is None:
        end = code.find('\n', start)
        return normal(code[code.rfind('\n', 0, start) + 1:end if end >= 0 else len(code)])
    outer = opener(blank, inner)
    if outer is not None and blank[outer] == '{' and BLOCK_BEFORE.search(blank[blank.rfind('\n', 0, outer) + 1:outer]):
        outer = None
    at = inner if outer is None else outer
    return normal(code[code.rfind('\n', 0, at) + 1:closer(blank, at)])


def quoted(code, blank, at, end):
    """True when pin [at, end) lies in a one-line string literal that, without pins, reads as a sentence."""
    first, last = code.rfind('\n', 0, at) + 1, code.find('\n', at) % (len(code) + 1)
    start = max(blank.rfind('"', first, at), blank.rfind("'", first, at))
    ends = [e for e in (blank.find('"', at, last), blank.find("'", at, last)) if e >= 0]
    rest = code[start + 1:at] + ' ' + code[end:min(ends)] if start >= 0 and ends else ''
    for _, pattern in FILE_PINS + FLAG_PINS:
        rest = pattern.sub(' ', rest)
    return blank[at] != code[at] and bool(SENTENCE.search(rest))


def head(key):
    """The start of an element's identity that survives an edit of its flags: up to its first name or bracket."""
    name, bracket = LITERAL.search(key), re.search(r'[(\[{]', key)
    end = name.end() if name and name.end() <= 80 else (bracket.end() if bracket else 0)
    return key[:end] if end >= 10 else ''


def pinned(text, kind):
    """Pins in code outside Zig test blocks and checks: file pins by label, flag pins by element and label."""
    lexed = Lexed(text, kind)
    skip = zig_test_lines(lexed) if kind == 'zig' else set()
    whole, flags = {}, {}
    code, blank = lexed.code_text, lexed.blank_text
    for table, is_flag in ((FILE_PINS, False), (FLAG_PINS, True)):
        for label, pattern in table:
            for m in pattern.finditer(code):
                line = lexed.line_of(m.start())
                if line in skip or detected(code, blank, m.start(), m.end()) or quoted(code, blank, m.start(), m.end()):
                    continue
                into = flags.setdefault(element(lexed, m.start()), {}) if is_flag else whole
                into.setdefault(label, []).append(line)
    return whole, flags, lexed


def merged(flags, start):
    """Flag pins of every element whose identity starts with `start`, by label."""
    out = {}
    for key, labels in flags.items():
        if key.startswith(start):
            for label, lines in labels.items():
                out.setdefault(label, []).extend(lines)
    return out


def lost_pins(path, kind, base, text, orphans=None):
    """(base line, label) of each pin `text` drops; elements gone from the file are put on `orphans`."""
    if not PIN_HINT.search(base):
        return []
    whole, flags, _ = pinned(base, kind)
    after_whole, after_flags, lexed = pinned(text, kind) if text is not None else ({}, {}, None)
    present = normal(lexed.code_text) if lexed is not None else ''
    lost = []
    if text is not None:
        for label, lines in whole.items():
            kept = len(after_whole.get(label, []))
            if kept < len(lines):
                remaining = {line.strip() for line in text.split('\n')}
                gone = [n for n in lines if base.split('\n')[n - 1].strip() not in remaining] or lines
                lost.extend((n, label) for n in gone[:len(lines) - kept])
    for key, labels in flags.items():
        now = after_flags.get(key)
        if now is None and key and key in present:
            now = {}
        elif now is None and head(key) and head(key) in present:
            now = merged(after_flags, head(key))
        elif now is None:
            if orphans is not None:
                orphans.append((path, key, labels))
            continue
        lost.extend((lines[0], label) for label, lines in labels.items() if len(now.get(label, [])) < len(lines))
    return sorted(set(lost))


def cross_file(orphans, texts):
    """ERRORs for elements that left one file for another (`texts`: path to kind and text) without their pins."""
    found, cache = [], {}
    for path, key, labels in orphans:
        start = head(key)
        for other, (kind, text) in sorted(texts.items()):
            if not start or other == path:
                continue
            if other not in cache:
                _, flags, lexed = pinned(text, kind)
                cache[other] = normal(lexed.code_text), flags
            present, flags = cache[other]
            if start not in present:
                continue
            now = merged(flags, start)
            found.extend(('ERROR', LOST.format(path, lines[0], label + ' (moved to ' + other + ' without it)'))
                         for label, lines in labels.items() if len(now.get(label, [])) < len(lines))
            break
    return found
