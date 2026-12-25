"""Read include/tensorfold.h: its codes, structs with their byte offsets, functions and callback."""
from __future__ import annotations

import re
from typing import Iterable, NamedTuple, Optional


class HeaderError(ValueError):
    """The header holds something this script does not know how to bind, or contradicts itself."""


class Scalar(NamedTuple):
    size: int
    python: str
    rust: str
    javascript: str
    swift: str


SCALARS = {
    "uint8_t": Scalar(1, "_U8", "u8", "u8", "UInt8"),
    "uint32_t": Scalar(4, "_U32", "u32", "u32", "UInt32"),
    "uint64_t": Scalar(8, "_U64", "u64", "u64", "UInt64"),
    "int32_t": Scalar(4, "_I32", "i32", "i32", "Int32"),
    "size_t": Scalar(8, "_SIZE", "usize", "usize", "Int"),
    "float": Scalar(4, "_F32", "f32", "f32", "Float"),
    "double": Scalar(8, "_F64", "f64", "f64", "Double"),
}


class Type(NamedTuple):
    """A C type. `points` says of each `*`, innermost first, whether it points at something const."""

    base: str
    points: tuple = ()


class Field(NamedTuple):
    """One struct field. A uint8_t is a flag, and a name that starts with `_` is padding that stays 0."""

    name: str
    type: str
    offset: int
    default: str

    @property
    def scalar(self) -> Scalar:
        return SCALARS[self.type]

    @property
    def hidden(self) -> bool:
        return self.name.startswith("_")

    @property
    def flag(self) -> bool:
        return self.type == "uint8_t" and not self.hidden

    @property
    def literal(self) -> str:
        """The default without C's `f` and `.0`, or true or false for a flag."""
        plain = re.sub(r"(\.0)?f$", "", self.default)
        return ("false", "true")[int(plain)] if self.flag else plain


class Struct(NamedTuple):
    name: str
    fields: tuple
    size: int
    align: int

    @property
    def shown(self) -> list:
        return [field for field in self.fields if not field.hidden]


class Function(NamedTuple):
    name: str
    result: Type
    parameters: tuple  # (name, Type) pairs


class Abi(NamedTuple):
    version: int
    codes: dict
    options: Struct
    stats: Struct
    callback: Function
    functions: tuple


def read_header(text: str) -> Abi:
    """Read every declaration. One it does not know is an error: skipping it would leave a hole in each binding."""
    text = re.sub(r"//[^\n]*|/\*.*?\*/", " ", text, flags=re.S)
    text = re.sub(r'#ifdef __cplusplus\n(?:extern "C" \{|\})\n#endif\n', "", text)
    guarded = re.fullmatch(r"\s*#ifndef TENSORFOLD_H\n#define TENSORFOLD_H\n(.*)#endif\s*", text, re.S)
    if guarded is None:
        raise HeaderError("the TENSORFOLD_H guard does not enclose the whole header")
    macros, source = {}, []
    for line in guarded[1].splitlines():
        define = re.fullmatch(r"#define (TENSORFOLD_ABI_VERSION|TENSORFOLD_OPTIONS_DEFAULT) (.+)", line.strip())
        if define:
            macros[define[1]] = define[2]
        elif line.startswith("#") and line not in ("#include <stddef.h>", "#include <stdint.h>"):
            raise HeaderError(f"cannot bind this line: {line}")
        elif not line.startswith("#"):
            source.append(line)
    version = macros.get("TENSORFOLD_ABI_VERSION", "")
    if not version.isdecimal():
        raise HeaderError("TENSORFOLD_ABI_VERSION is not a plain number")
    defaults = [value.strip() for value in macros.get("TENSORFOLD_OPTIONS_DEFAULT", "").strip("{ }").split(",")]
    return _read_declarations(int(version), defaults, " ".join(" ".join(source).split()))


def _read_declarations(version: int, defaults: list, source: str) -> Abi:
    codes, structs, opaque, checks, callbacks, functions = {}, {}, set(), {}, [], []
    for text in _declarations(source):
        if match := re.fullmatch(r"typedef struct (\w+) \1", text):
            opaque.add(match[1])
        elif match := re.fullmatch(r"typedef struct (\w+) \{(.*)\} \1", text):
            given = defaults if match[1] == "TensorfoldOptions" else None
            structs[match[1]] = _read_struct(match[1], match[2], given)
        elif not codes and (match := re.fullmatch(r"enum \{(.*)\}", text)):
            for item in match[1].split(","):
                code = re.fullmatch(r"TENSORFOLD_(\w+) = (-?\d+)", item.strip())
                if code is None or int(code[2]) in codes.values() or code[1] in codes:
                    raise HeaderError(f"not a new code with its own number: {item.strip()}")
                codes[code[1]] = int(code[2])
        elif match := re.fullmatch(r"typedef char \w+\[sizeof\((\w+)\) == (\d+) \? 1 : -1\]", text):
            checks[match[1]] = int(match[2])
        elif match := re.fullmatch(r"typedef (.+?) ?\(\*(\w+)\)\((.*)\)", text):
            callbacks.append((match[2], match[1], match[3]))
        elif match := re.fullmatch(r"((?:const )?\w+ \*?)(tensorfold_\w+)\((.*)\)", text):
            functions.append((match[2], match[1], match[3]))
        else:
            raise HeaderError(f"cannot bind this declaration: {text}")
    if set(structs) != {"TensorfoldOptions", "TensorfoldStats"} or opaque != {"TensorfoldEngine"}:
        raise HeaderError("the bindings wrap TensorfoldEngine, TensorfoldOptions and TensorfoldStats only")
    if checks != {name: struct.size for name, struct in structs.items()}:
        raise HeaderError(f"the size checks say {checks}, but the fields add up to other sizes")
    if [name for name, _, _ in callbacks] != ["TensorfoldTokenCallback"]:
        raise HeaderError("each binding has one callback, TensorfoldTokenCallback")
    read = [_read_function(one, {*structs, *opaque}) for one in (*callbacks, *functions)]
    if not codes or len({one.name for one in read}) != len(read):
        raise HeaderError("there are no codes, or two functions share a name")
    return Abi(version, codes, structs["TensorfoldOptions"], structs["TensorfoldStats"], read[0], tuple(read[1:]))


def _declarations(source: str) -> Iterable[str]:
    """The text between semicolons that are outside every brace."""
    depth, start = 0, 0
    for at, mark in enumerate(source):
        depth += (mark == "{") - (mark == "}")
        if mark == ";" and depth == 0:
            yield source[start:at].strip()
            start = at + 1
    if source[start:].strip():
        raise HeaderError(f"this declaration does not end: {source[start:].strip()}")


def _read_struct(name: str, body: str, defaults: Optional[list]) -> Struct:
    rows = [row.strip() for row in body.split(";")]
    if rows.pop() or (defaults is not None and len(defaults) != len(rows)):
        raise HeaderError(f"{name} does not have one default for each field")
    literals = {"uint8_t": "[01]", "float": r"-?\d+\.\d+f", "double": r"-?\d+\.\d+"}
    fields, end, align = [], 0, 1
    for at, row in enumerate(rows):
        match = re.fullmatch(r"(\w+) (\w+)", row)
        # size_t differs between systems, and an array, bit field or pointer needs its own rule in every language.
        if match is None or match[1] not in SCALARS or match[1] == "size_t":
            raise HeaderError(f"{name} can only hold numbers of a fixed size, not: {row}")
        type_, field = match.groups()
        default = defaults[at] if defaults else ""
        if defaults and not re.fullmatch("0" if field.startswith("_") else literals.get(type_, r"\d+"), default):
            raise HeaderError(f"{default} cannot be the default of {row}")
        if field in (one.name for one in fields):
            raise HeaderError(f"{name} has two fields named {field}")
        size = SCALARS[type_].size
        offset = -(-end // size) * size
        fields.append(Field(field, type_, offset, default))
        end, align = offset + size, max(align, size)
    return Struct(name, tuple(fields), -(-end // align) * align, align)


def _read_function(found: tuple, types: set) -> Function:
    name, result, parameters = found
    pairs = []
    for text in [] if parameters == "void" else parameters.split(","):
        match = re.fullmatch(r"(.*[ *])(\w+)", text.strip())
        if match is None:
            raise HeaderError(f"{name} has a parameter with no name: {text.strip()}")
        pairs.append((match[2], _read_type(match[1], types)))
    if len({one for one, _ in pairs}) != len(pairs):
        raise HeaderError(f"{name} has two parameters of one name")
    return Function(name, _read_type(result, types, result=True), tuple(pairs))


def _read_type(text: str, types: set, result: bool = False) -> Type:
    match = re.fullmatch(r"(const )?(\w+) ?((?:\*(?:const)? ?)*)", text.strip())
    if match is None:
        raise HeaderError(f"cannot bind the type {text.strip()}")
    # In `const char *const *` a star's own const follows it. The last star's says nothing to a caller.
    marks = [bool(match[1]), *(star != "*" for star in re.findall(r"\*(?:const)?", match[3]))]
    type_ = Type(match[2], tuple(marks[:-1]))
    behind_a_pointer = {"char", "void", *types}
    by_value = {*SCALARS, "TensorfoldTokenCallback", *(("void",) if result else ())}
    if type_.base not in (behind_a_pointer if type_.points else by_value):
        raise HeaderError(f"cannot bind the type {text.strip()}")
    return type_
