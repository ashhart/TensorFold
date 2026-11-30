"""Small integer/directive prepass; keeps every physical source offset for lint diagnostics."""
import ast
import operator
import re

OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.floordiv,
       ast.Mod: operator.mod, ast.LShift: operator.lshift, ast.RShift: operator.rshift,
       ast.BitAnd: operator.and_, ast.BitOr: operator.or_, ast.BitXor: operator.xor,
       ast.Eq: operator.eq, ast.NotEq: operator.ne, ast.Lt: operator.lt, ast.LtE: operator.le,
       ast.Gt: operator.gt, ast.GtE: operator.ge}


class Macros(dict):
    def __init__(self, initial):
        super().__init__(initial)
        self.history = {name: [(0, body, None)] for name, body in initial.items()}

    def remember(self, name, body, params, offset):
        if body is not None:
            self[name] = body
        self.history.setdefault(name, []).append((offset, body, params))

    def active(self, name, offset):
        for at, body, params in reversed(self.history.get(name, [])):
            if at <= offset:
                return (body, params) if body is not None else None
        return None


def integer(text, macros, depth=0):
    if depth > 16:
        return 0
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


def scan(text):
    # The inventory uses Metal 4 language options; callers can override this with an explicit source define.
    macros = {'__METAL_VERSION__': '400', 'true': '1', 'false': '0'}
    history = Macros(macros)
    offset = 0
    parameters, output, stack = {}, [], []
    lines, i, active = text.splitlines(keepends=True), 0, True
    while i < len(lines):
        chunk = lines[i]
        i += 1
        if chunk.lstrip().startswith('#'):
            while chunk.rstrip().endswith('\\') and i < len(lines):
                chunk += lines[i]
                i += 1
            logical = re.sub(r'\\\r?\n', '', chunk).lstrip()[1:].strip()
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
                match = re.match(r'(\w+)(\(([^)]*)\))?\s*(.*)', rest)
                if match:
                    macros[match[1]] = match[4] or '1'
                    args = [v.strip() for v in match[3].split(',') if v.strip()] if match[2] else None
                    if args is not None:
                        parameters[match[1]] = args
                    history.remember(match[1], macros[match[1]], args, offset + len(chunk))
            elif active and command == 'undef':
                history.remember(rest, None, None, offset + len(chunk))
                macros.pop(rest, None)
                parameters.pop(rest, None)
            output.append(re.sub(r'[^\n]', ' ', chunk))
        else:
            output.append(chunk if active else re.sub(r'[^\n]', ' ', chunk))
        offset += len(chunk)
    if stack:
        raise ValueError('unterminated preprocessor condition')
    return ''.join(output), history, parameters


def expansions(tokens, positions, parens, macros):
    """Recover names introduced by macros without replacing the diagnostic source text."""
    out = {}
    for i, word in enumerate(tokens):
        active = macros.active(word, positions[i])
        if active is None:
            continue
        body, params = active
        if params is not None:
            if i + 1 not in parens:
                continue
            end, depth, start, args = parens[i + 1], 0, i + 2, []
            for j in range(start, end + 1):
                if j == end or (tokens[j] == ',' and depth == 0):
                    args.append(' '.join(tokens[start:j]))
                    start = j + 1
                depth += tokens[j] in ('(', '[', '{')
                depth -= tokens[j] in (')', ']', '}')
            if len(args) != len(params):
                continue
            values = dict(zip(params, args))
            body = re.sub(r'\b\w+\b', lambda m: values.get(m[0], m[0]), body)
            body = re.sub(r'\s*##\s*', '', body)
        out[i] = body
    return out
