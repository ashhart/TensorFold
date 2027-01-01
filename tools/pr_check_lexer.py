"""Source lexing for the zero-lossy gate: comments, string literals, statements and Zig test blocks, never run."""
import bisect
import re

# Comment and string tokens by language family; a string never runs past its line unless the language allows it.
# A lone carriage return ends a line comment as clang ends it, though Git keeps it inside one diff line.
_LINE_STR = r'"(?:\\.|[^"\\\n\r])*"?|\'(?:\\.|[^\'\\\n\r])*\'?'
TOKENS = {
    'c': re.compile(r'(?P<c>//[^\n\r]*|/\*[\s\S]*?(?:\*/|\Z))|(?P<s>' + _LINE_STR + ')'),
    'zig': re.compile(r'(?P<c>//[^\n\r]*)|(?P<s>\\\\[^\n]*|' + _LINE_STR + ')'),
    'py': re.compile(r'(?P<c>#[^\n\r]*)|(?P<s>(?:(?<!\w)[rRbBuUfF]{1,2})?(?:"""[\s\S]*?(?:"""|\Z)|\'\'\'[\s\S]*?'
                     r'(?:\'\'\'|\Z)|' + _LINE_STR + '))'),
    'hash': re.compile(r'(?P<c>(?<![^\s])#[^\n\r]*)|(?P<s>"(?:\\.|[^"\\\n])*"?|\'[^\'\n]*\'?)'),
    'sh': re.compile(r'(?P<c>(?<![^\s])#[^\n\r]*)|(?P<s>"(?:\\.|[^"\\\n])*"?|\'[^\'\n]*\'?)'),
    'json': re.compile(r'(?P<c>(?!))|(?P<s>"(?:\\.|[^"\\\n])*"?)'),
}
C_FAMILY = {'.c', '.h', '.cpp', '.hpp', '.cc', '.cu', '.cuh', '.hip', '.cl', '.metal', '.m', '.mm', '.swift',
            '.comp', '.glsl', '.vert', '.frag', '.geom', '.tesc', '.tese', '.hlsl', '.wgsl', '.inl', '.inc', '.ipp',
            '.tpp', '.cxx', '.hh', '.hxx', '.ptx', '.ll', '.s', '.asm', '.def', '.metalh', '.msl', '.slang'}
HASH_FAMILY = {'.yml', '.yaml', '.toml', '.cmake', '.mk', '.spvasm'}
HASH_NAMES = {'CMakeLists.txt', 'Makefile', 'GNUmakefile', '.gitattributes', '.gitignore'}
# Read only as prose (wording rules); every other suffix is lexed as code, unknown ones as C-like text.
PROSE = {'', '.md', '.markdown', '.rst', '.adoc', '.txt', '.html', '.htm', '.svg', '.xml', '.css'}
# Bytes no compiler reads as source: the wording rules alone, and only where a diff shows text.
BINARY = {'.bin', '.png', '.jpg', '.jpeg', '.gif', '.webp', '.ico', '.icns', '.safetensors', '.gguf', '.npy', '.npz',
          '.raw', '.pt', '.onnx', '.zip', '.gz', '.tar', '.xz', '.zst', '.wav', '.mp3', '.flac', '.pdf', '.woff',
          '.woff2', '.ttf', '.otf'}
# A line ending in one of these continues its statement on the next line.
CONTINUES = re.compile(r'(?:[=(\[{,+\-*/|&?:]|\\|\+\+|&&|\|\||\band|\bor|\borelse)\s*$')
# Only blanks and a `+` or `++` between two literals join them into one.
JOINS = re.compile(r'\s*(?:\+\+?\s*)?$')
MAX_STATEMENT = 60
NOT_NEWLINE = re.compile(r'[^\n]')
# Everything but brackets and newlines, removed to leave each line's bracket skeleton; then the openers alone.
NOT_BRACKET = re.compile(r'[^()\[\]{}\n]+')
NO_OPENERS = str.maketrans('', '', '([{')
# Last characters that may end a continued line (CONTINUES decides).
TAILS = set('=([{,+-*/|&?:\\dre')
# A setting that is only an operand of ==, !=, `in` (not `for x in`) or a lookup call is a check, not a use.
# Library lookups by exact name: a helper named `expect_supported` or `hasFlag` may return its argument.
LOOKUP_NAME = re.compile(r'(?:^|_|\b)(?:eql\w*|expect(?:Equal\w*|String\w*|Error|Fmt|Approx\w*)?|assert\w*'
                         r'|(?:last)?[iI]ndexOf\w*|[sS]tarts_?[wW]ith|[eE]nds_?[wW]ith|contains(?:AtLeast|Scalar)?'
                         r'|find|index|count|strstr|strcmp|strncmp|memcmp|search|match|fullmatch|has)$')
CALLEE = re.compile(r'([A-Za-z_]\w*)\s*$')
KEYWORDS = {'for', 'while', 'if', 'elif', 'switch', 'return', 'and', 'or', 'not', 'else', 'orelse', 'catch', 'try'}
MEMBER = re.compile(r'\bin\s*$')
ITERATES = re.compile(r'\bfor\b[^:=;{}]*\bin\s*$')
COMPARED_BEFORE = re.compile(r'(?:==|!=)\s*["\'.]?$')
COMPARED_AFTER = re.compile(r'["\']?\s*(?:==|!=|(?:not\s+)?in\b)')
ASSIGNS = re.compile(r'^[^-/].*?(?:(?<![=!<>])=(?!=)|(?<!:):(?!:)\s*\S)', re.S)
ZIG_TEST = re.compile(r'^\s*test\b\s*(?:"|[A-Za-z_{])')
# A backslash escape in a literal; hex, Unicode and octal ones are decoded, never in raw or Zig `\\` text.
ESCAPE = re.compile(r'\\(?:x([0-9A-Fa-f]{2})|u\{([0-9A-Fa-f]{1,6})\}|u([0-9A-Fa-f]{4})|([0-7]{1,3})|[\s\S])')


def kind_of(path):
    """The lexer family of `path`, or None for prose and other files the gate reads only as text."""
    name = path.rsplit('/', 1)[-1]
    if name in HASH_NAMES:
        return 'hash'
    suffix = name[name.rfind('.'):].lower() if '.' in name.lstrip('.') else ''
    inner = name[:len(name) - len(suffix)]
    if suffix == '.txt' and '.' in inner and inner[inner.rfind('.'):].lower() in C_FAMILY:
        suffix = inner[inner.rfind('.'):].lower()  # a C baseline kept as text (`x.cuh.txt`) can be #included
    if suffix in C_FAMILY:
        return 'c'
    if suffix in ('.zig', '.zon'):
        return 'zig'
    if suffix == '.py':
        return 'py'
    if suffix in ('.json', '.jsonl'):
        return 'json'
    if suffix in ('.sh', '.bash', '.zsh'):
        return 'sh'
    if suffix in HASH_FAMILY:
        return 'hash'
    return None if suffix in PROSE or suffix in BINARY else 'c'


class Lexed:
    """A file's text with comments blanked (`code`) and string contents blanked too (`blank`), line by line."""

    def __init__(self, text, kind):
        self.text, code, blank, self.spans, last = text, [], [], [], 0
        for m in TOKENS[kind].finditer(text):
            start, end = m.span()
            code.append(text[last:start])
            blank.append(text[last:start])
            token, last = m.group(), end
            if m.lastgroup == 'c':
                self.spans.append((start, end, 'comment'))
                code.append(_spaces(token))
                blank.append(code[-1])
                continue
            self.spans.append((start, end, 'string'))
            code.append(token)
            head, tail = _delimiters(token)
            blank.append(token[:head] + _spaces(token[head:len(token) - tail]) + token[len(token) - tail:])
        code.append(text[last:])
        blank.append(text[last:])
        self.code_text, self.blank_text = ''.join(code), ''.join(blank)
        self.starts = [0] + [m.end() for m in re.finditer('\n', text)]
        self.blank = self.blank_text.split('\n')
        self.raw = text.split('\n')
        self.span_starts = [s for s, _, _ in self.spans]

    def line_of(self, offset):
        """1-based line number holding absolute `offset`."""
        return bisect.bisect_right(self.starts, offset)


def _spaces(token):
    """`token` with every character but newlines turned into a blank."""
    return NOT_NEWLINE.sub(' ', token) if '\n' in token else ' ' * len(token)


def _delimiters(token):
    """Lengths of a string token's opening (prefix letters and quotes) and closing quotes."""
    head = len(token) - len(token.lstrip('rRbBuUfF'))
    if token.startswith('\\\\', head):
        return head + 2, 0
    quote = token[head:head + 3] if token[head:head + 3] in ('"""', "'''") else token[head:head + 1]
    body = len(token) - head - len(quote)
    return head + len(quote), len(quote) if body >= len(quote) and token.endswith(quote) else 0


def zig_test_lines(lexed):
    """Line numbers inside Zig `test` blocks, braces counted outside strings and comments."""
    inside, depth = set(), 0
    for number, line in enumerate(lexed.blank, 1):
        if depth == 0 and not ZIG_TEST.match(line):
            continue
        inside.add(number)
        depth = max(depth + line.count('{') - line.count('}'), 0)
    return inside


def statements(lexed):
    """Runs of consecutive line numbers forming one statement: open brackets or a trailing operator join lines."""
    groups, current, depth = [], [], 0
    for number, (line, brackets) in enumerate(zip(lexed.blank, NOT_BRACKET.sub('', lexed.blank_text).split('\n')), 1):
        current.append(number)
        if brackets:
            depth = max(depth + len(brackets) - 2 * len(brackets.translate(NO_OPENERS)), 0)
        tail = line.rstrip()[-1:]
        if (depth == 0 and not (tail in TAILS and CONTINUES.search(line))) or len(current) >= MAX_STATEMENT:
            groups.append(current)
            current, depth = [], 0
    if current:
        groups.append(current)
    return groups


def concatenated(lexed, lo, hi):
    """Code of [lo, hi) with adjacent literals joined and escapes decoded ("a" "b", "\\x2d"), mapped to offsets."""
    first, stop = bisect.bisect_left(lexed.span_starts, lo), bisect.bisect_left(lexed.span_starts, hi)
    strings = [(s, e) for s, e, kind in lexed.spans[first:stop] if kind == 'string' and e <= hi]
    edits = []
    for (_, end), (start, _) in zip(strings, strings[1:]):
        quote = lexed.text[end - 1]
        if quote in '"\'' and lexed.text[start] == quote and JOINS.match(lexed.code_text, end, start):
            edits.append((end - 1, start + 1, ''))
    for start, end in strings:
        if '\\' in lexed.text[start:end] and not _raw(lexed.text, start):
            edits.extend((m.start(), m.end(), char) for m in ESCAPE.finditer(lexed.text, start, end)
                         if (char := _decoded(m)) is not None)
    if not edits:
        return lexed.code_text[lo:hi], None
    pieces, where, last = [], [], lo
    for start, end, char in sorted(edits):
        pieces.append(lexed.code_text[last:start] + char)
        where.extend(list(range(last - lo, start - lo)) + [start - lo] * len(char))
        last = end
    pieces.append(lexed.code_text[last:hi])
    where.extend(range(last - lo, hi - lo))
    return ''.join(pieces), where


def _raw(text, start):
    """True for a literal whose escapes stay text: Zig `\\\\` lines, Python r-strings and C++ R"(...)"."""
    head = 3 - len(text[start:start + 3].lstrip('rRbBuUfF'))
    return text.startswith('\\\\', start) or 'r' in text[start:start + head].lower() or (
        start > 0 and text[start - 1] in 'rR' and text[start] == '"')


def _decoded(m):
    """The printable character of a hex, Unicode or octal escape, or None (quotes and backslashes stay escaped)."""
    digits, base = next(((g, 8 if i == 3 else 16) for i, g in enumerate(m.groups()) if g), (None, 0))
    if digits is None:
        return None
    char = chr(int(digits, base)) if int(digits, base) < 0x110000 else ''
    return char if char.isprintable() and char not in '"\'\\' and char else None


def opener(blank, i):
    """Offset of the innermost bracket still open at offset `i` of string-blanked text, or None."""
    depth = 0
    for j in range(i - 1, -1, -1):
        if blank[j] in ')]}':
            depth += 1
        elif blank[j] in '([{':
            if depth == 0:
                return j
            depth -= 1
    return None


def detected(code, blank, start, end):
    """True when a match is only an operand of ==, !=, `in` or a lookup call; an assignment is never detected."""
    if ASSIGNS.match(code[start:end]):
        return False
    if COMPARED_BEFORE.search(code[:start]) or COMPARED_AFTER.match(code[end:]):
        return True
    i = start
    while True:
        i = opener(blank, i)
        if i is None:
            return False
        before = blank[:i]
        callee = CALLEE.search(before)[1] if blank[i] == '(' and CALLEE.search(before) else None
        if callee == 'in' or (callee is None and MEMBER.search(before)):
            return not ITERATES.search(before[before.rfind('\n') + 1:])
        if callee is not None:
            return callee not in KEYWORDS and bool(LOOKUP_NAME.search(callee))
