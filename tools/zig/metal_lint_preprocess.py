"""Small integer/directive prepass; keeps every physical source offset for lint diagnostics."""
import ast
import operator
import re

def quotient(a, b):
    return (abs(a) // abs(b)) * (-1 if (a < 0) != (b < 0) else 1)

OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: quotient,
       ast.Mod: lambda a, b: a - quotient(a, b) * b, ast.LShift: operator.lshift, ast.RShift: operator.rshift,
       ast.BitAnd: operator.and_, ast.BitOr: operator.or_, ast.BitXor: operator.xor,
       ast.Eq: operator.eq, ast.NotEq: operator.ne, ast.Lt: operator.lt, ast.LtE: operator.le,
       ast.Gt: operator.gt, ast.GtE: operator.ge}

class Macros(dict):
    def __init__(self, initial):
        super().__init__(initial)
        self.history = {name: [(0, body, None, [0] * len(body))] for name, body in initial.items()}

    def remember(self, name, body, params, offset, locations=()):
        if body is None: self.pop(name, None)
        else: self[name] = body
        self.history.setdefault(name, []).append((offset, body, params, locations))

    def active(self, name, offset):
        entry = next((v for v in reversed(self.history.get(name, [])) if v[0] <= offset), None)
        return entry[1:] if entry is not None and entry[1] is not None else None

def integer(text, macros, depth=0):
    if depth > 16: raise ValueError('recursive preprocessor conditional')
    text = re.sub(r'\bdefined\s*(?:\(\s*(\w+)\s*\)|(\w+))',
                  lambda m: str(int((m[1] or m[2]) in macros)), text)
    text = re.sub(r'\b(0[xX][\da-fA-F]+|0[bB][01]+|\d+)[uUlL]+\b', r'\1', text)
    text = re.sub(r'!(?!=)', ' not ', text.replace('&&', ' and ').replace('||', ' or '))
    def value(node):
        if isinstance(node, ast.Constant) and type(node.value) in (int, bool):
            return int(node.value)
        if isinstance(node, ast.Name):
            return integer(macros.get(node.id, '0'), macros, depth + 1)
        if isinstance(node, ast.UnaryOp):
            return {ast.Not: operator.not_, ast.Invert: operator.invert,
                    ast.UAdd: operator.pos, ast.USub: operator.neg}[type(node.op)](value(node.operand))
        if isinstance(node, ast.BinOp):
            left, right = value(node.left), value(node.right)
            if isinstance(node.op, (ast.LShift, ast.RShift)) and not 0 <= right <= 256:
                raise ValueError('unbounded shift')
            return OPS[type(node.op)](left, right)
        if isinstance(node, ast.BoolOp):
            return (all if isinstance(node.op, ast.And) else any)(value(v) for v in node.values)
        if isinstance(node, ast.Compare):
            values = [value(node.left)] + [value(v) for v in node.comparators]
            return all(OPS[type(op)](a, b) for op, a, b in zip(node.ops, values, values[1:]))
        raise ValueError('unsupported preprocessor expression')
    try:
        return int(value(ast.parse(text.strip(), mode='eval').body))
    except (SyntaxError, ValueError, KeyError, ZeroDivisionError, OverflowError):
        raise ValueError('unsupported preprocessor conditional: ' + text) from None

def scan(text, metal_version=400):
    macros = {'__METAL_VERSION__': str(metal_version), 'true': '1', 'false': '0'}
    history = Macros(macros)
    offset = 0
    output, stack = [], []
    lines, i, active = text.splitlines(keepends=True), 0, True
    while i < len(lines):
        chunk = lines[i]
        i += 1
        if chunk.lstrip().startswith('#'):
            while chunk.rstrip().endswith('\\') and i < len(lines):
                chunk += lines[i]
                i += 1
            joined = [m for m in re.finditer(r'\\\r?\n|.', chunk, re.S) if len(m[0]) == 1]
            flat = ''.join(m[0] for m in joined)
            locations = [offset + m.start() for m in joined]
            logical = flat.lstrip()[1:].strip()
            words = logical.split(None, 1)
            command, rest = (words[0], words[1].strip() if len(words) > 1 else '') if words else ('', '')
            if command in ('if', 'ifdef', 'ifndef'):
                condition = (bool(integer(rest, macros)) if command == 'if' else
                             (rest in macros) == (command == 'ifdef'))
                stack.append([active, condition])
                active = active and condition
            elif command in ('else', 'elif'):
                parent, taken = stack[-1]
                condition = command == 'else' or bool(integer(rest, macros))
                active = parent and not taken and condition
                stack[-1][1] = taken or condition
            elif command == 'endif':
                active = stack.pop()[0]
            elif active and command == 'define':
                match = re.match(r'\s*#\s*define\s+(\w+)(\(([^)]*)\))?\s*(.*)', flat)
                if match:
                    macros[match[1]] = match[4]
                    args = [v.strip() for v in match[3].split(',') if v.strip()] if match[2] else None
                    history.remember(match[1], macros[match[1]], args, offset + len(chunk), locations[match.start(4):match.end(4)])
            elif active and command == 'undef':
                history.remember(rest, None, None, offset + len(chunk))
                macros.pop(rest, None)
            output.append('\n'.join(' ' * len(part) for part in chunk.split('\n')))
        else:
            output.append(chunk if active else ('\n'.join(' ' * len(part) for part in chunk.split('\n'))))
        offset += len(chunk)
    if stack: raise ValueError('unterminated preprocessor condition')
    return ''.join(output), history

_RE_STR = re.compile(r'(?<!#)#(?!#)\s*(\w+)')
_RE_WORD = re.compile(r'\b\w+\b')
_RE_PASTE = re.compile(r'\s*##\s*')

def expand(tokens, positions, macros, tokenize, disabled=frozenset(), context=None):
    """Expand active macros as code; replacement diagnostics retain physical macro-definition offsets."""
    out, origins, i = [], [], 0
    n_tok = len(tokens)
    history = macros.history
    out_append = out.append
    ori_append = origins.append
    while i < n_tok:
        word = tokens[i]
        hist = history.get(word)
        if hist is None or word in disabled:
            out_append(word); ori_append(positions[i]); i += 1
            continue
        at = positions[i]
        use_at = at if context is None else context
        active = None
        for v in reversed(hist):
            if v[0] <= use_at:
                if v[1] is not None:
                    active = v[1:]
                break
        if active is None:
            out_append(word); ori_append(at); i += 1
            continue
        body, params, locations = active
        end = i
        if params is not None:
            if i + 1 >= len(tokens) or tokens[i + 1] != '(':
                out.append(word); origins.append(at); i += 1
                continue
            end, depth, start, args = i + 2, 0, i + 2, []
            while end < len(tokens):
                if (tokens[end] == ')' and depth == 0) or (tokens[end] == ',' and depth == 0):
                    args.append(' '.join(tokens[start:end])); start = end + 1
                    if tokens[end] == ')': break
                depth += tokens[end] in ('(', '[', '{')
                depth -= tokens[end] in (')', ']', '}')
                end += 1
            if not params and args == ['']: args = []
            variadic = bool(params and params[-1].endswith('...'))
            fixed = len(params) - int(variadic)
            if end == len(tokens) or (len(args) < fixed if variadic else len(args) != fixed):
                raise ValueError('invalid macro invocation: ' + word)
            values = dict(zip(params[:fixed], args[:fixed]))
            if variadic: values[params[-1][:-3] or '__VA_ARGS__'] = ', '.join(args[fixed:])
            def rewrite(pattern, replace):
                nonlocal body, locations
                pieces, mapped, last = [], [], 0
                for m in pattern.finditer(body):
                    value = replace(m)
                    pieces.extend((body[last:m.start()], value))
                    mapped.extend(locations[last:m.start()]); mapped.extend([locations[m.start()]] * len(value))
                    last = m.end()
                body = ''.join(pieces) + body[last:]
                locations = mapped + list(locations[last:])
            rewrite(_RE_STR, lambda m: '0' if m[1] in values else m[0])
            def substitute(m):
                if m[0] not in values: return m[0]
                value = values[m[0]]
                if body[:m.start()].rstrip().endswith('##') or body[m.end():].lstrip().startswith('##'): return value
                argument = [v[0] for v in tokenize.finditer(value)]
                return ' '.join(expand(argument, [at] * len(argument), macros, tokenize, disabled, use_at)[0])
            rewrite(_RE_WORD, substitute)
            rewrite(_RE_PASTE, lambda _: '')
        matches = list(tokenize.finditer(body))
        replacement, offsets = expand([m[0] for m in matches], [locations[m.start()] for m in matches], macros, tokenize, disabled | {word}, use_at)
        out.extend(replacement); origins.extend(offsets); i = end + 1
    return out, origins
