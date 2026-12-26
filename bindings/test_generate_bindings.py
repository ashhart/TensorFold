"""Tests for generate_bindings.py: what it reads, what it refuses, and when it demands a new ABI version."""
from __future__ import annotations

import contextlib
import ctypes
import importlib.util
import io
import re
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import abi_header
import generate_bindings as generator

HEADER = (generator.ROOT / generator.HEADER).read_text(encoding="utf-8")
FILES = (generator.HEADER, generator.RECORD, *generator.BINDINGS)
RESERVED, NEW_FIELD = "    uint32_t _reserved;\n", "    uint32_t draft_limit;\n"
VERSION = int(re.search(r"#define TENSORFOLD_ABI_VERSION (\d+)", HEADER)[1])
NEWER = (f"#define TENSORFOLD_ABI_VERSION {VERSION}\n", f"#define TENSORFOLD_ABI_VERSION {VERSION + 1}\n")


def changed(*pairs):
    """The header with each old text, which must be there exactly once, replaced by the new one."""
    text = HEADER
    for old, new in pairs:
        if text.count(old) != 1:
            raise AssertionError(f"{old!r} is there {text.count(old)} times")
        text = text.replace(old, new)
    return text


class Reading(unittest.TestCase):
    def test_ctypes_lays_the_structs_out_the_same_way(self):
        types = {
            "uint8_t": ctypes.c_uint8, "uint32_t": ctypes.c_uint32, "uint64_t": ctypes.c_uint64,
            "float": ctypes.c_float, "double": ctypes.c_double,
        }
        abi = abi_header.read_header(HEADER)
        for struct in (abi.options, abi.stats):
            fields = [(field.name, types[field.type]) for field in struct.fields]
            native = type("Native", (ctypes.Structure,), {"_fields_": fields})
            self.assertEqual((struct.size, struct.align), (ctypes.sizeof(native), ctypes.alignment(native)))
            for field in struct.fields:
                self.assertEqual(field.offset, getattr(native, field.name).offset, field.name)

    def test_types_keep_the_const_of_every_pointer(self):
        abi = abi_header.read_header(HEADER)
        types = {f"{one.name}.{name}": tuple(type_) for one in abi.functions for name, type_ in one.parameters}
        self.assertEqual(types["tensorfold_generate.image_paths"], ("char", (True, True)))
        self.assertEqual(types["tensorfold_open.error"], ("char", (True, False)))
        self.assertEqual(types["tensorfold_generate.stats"], ("TensorfoldStats", (False,)))
        self.assertEqual(types["tensorfold_open.max_context"], ("uint32_t", ()))

    def test_what_it_cannot_bind_is_an_error_and_never_skipped(self):
        close = "void tensorfold_close(TensorfoldEngine *engine);"
        row, limit = "    uint32_t rounds;", "uint32_t max_context"
        last = "typedef char tensorfold_stats_size_check[sizeof(TensorfoldStats) == 56 ? 1 : -1];"
        cases = {
            "an array field": ("fixed size", (row, "    uint32_t rounds[2];")),
            "a bit field": ("fixed size", (row, "    uint32_t rounds : 4;")),
            "a pointer field": ("fixed size", (row, "    const char *rounds;")),
            "a field whose size depends on the system": ("fixed size", (row, "    size_t rounds;")),
            "a type it does not know": ("the type unsigned long", (limit, "unsigned long max_context")),
            "a struct by value": ("the type TensorfoldStats", ("TensorfoldStats *stats\n", "TensorfoldStats stats\n")),
            "any number of arguments": ("no name: ...", (close, close.replace(");", ", ...);"))),
            "a parameter with no name": ("no name", (close, close.replace("*engine", "*"))),
            "a function that is not tensorfold_*": ("declaration: void close_it", (close, "void close_it(void);")),
            "a second callback": ("one callback", (close, f"typedef void (*Log)(void *user_data);\n{close}")),
            "a second struct": ("Stats only", (close, f"typedef struct Extra {{ uint32_t one; }} Extra;\n{close}")),
            "a second enum": ("declaration: enum", (close, f"enum {{ TENSORFOLD_CPU = 7 }};\n{close}")),
            "a macro it does not know": ("this line: #define", (close, f"#define TENSORFOLD_LIMIT 4\n{close}")),
            "changed packing": ("this line: #pragma", (close, f"#pragma pack(1)\n{close}")),
            "one code twice": ("its own number", ("TENSORFOLD_TOO_LONG = -6", "TENSORFOLD_TOO_LONG = -5")),
            "one function twice": ("share a name", (close, f"{close}\n{close}")),
            "a default too few": ("one default for each", ("1.0f, 0.0f, 0.0f, 0 }", "1.0f, 0.0f, 0.0f }")),
            "a default of the wrong kind": ("0.5f cannot be", ("DEFAULT { 256,", "DEFAULT { 0.5f,")),
            "padding that is not zero": ("1 cannot be", ("0.0f, 0.0f, 0 }", "0.0f, 0.0f, 1 }")),
            "a wrong size check": ("other sizes", ("sizeof(TensorfoldStats) == 56", "sizeof(TensorfoldStats) == 64")),
            "no version": ("not a plain number", (NEWER[0], "")),
            "an unfinished declaration": ("does not end", (last, last[:-1])),
            "text outside the guard": ("guard", ("#ifndef TENSORFOLD_H\n", "int one;\n#ifndef TENSORFOLD_H\n")),
        }
        for name, (words, pair) in cases.items():
            with self.subTest(name), self.assertRaisesRegex(abi_header.HeaderError, re.escape(words)):
                abi_header.read_header(changed(pair))


class Writing(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        for name in FILES:
            (self.root / name).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(generator.ROOT / name, self.root / name)

    def read(self):
        return {name: (self.root / name).read_text(encoding="utf-8") for name in FILES}

    def run_with(self, header, *arguments):
        """Run on `header`; return the exit code and all it printed."""
        (self.root / generator.HEADER).write_text(header, encoding="utf-8")
        printed = io.StringIO()
        with contextlib.redirect_stdout(printed), contextlib.redirect_stderr(printed):
            code = generator.main(list(arguments), self.root)
        return code, printed.getvalue()

    def test_the_committed_files_are_up_to_date(self):
        self.assertEqual(self.run_with(HEADER, "--check"), (0, ""))

    def test_a_hand_edit_is_reported_and_only_the_generated_part_is_rewritten(self):
        before = self.read()
        for name, (mark, _) in generator.BINDINGS.items():
            with self.subTest(name):
                end = f"{mark} {generator.END}\n"
                text = before[name].replace(end, f"\n{end}").rstrip("\n") + f"\n{mark} mine\n"
                (self.root / name).write_text(text, encoding="utf-8")
                code, printed = self.run_with(HEADER, "--check")
                self.assertEqual((code, printed.count(" is out of date")), (1, 1))
                self.assertIn(name, printed)
                self.assertEqual(self.read()[name], text)
                self.assertEqual(self.run_with(HEADER)[0], 0)
                self.assertEqual(self.read()[name], before[name] + f"{mark} mine\n")

    def test_every_abi_change_needs_a_new_version(self):
        before = self.read()
        codes, topk = "TENSORFOLD_NO_VISION = -10", "    uint32_t top_k;"
        changes = {
            "a new field": ((RESERVED, NEW_FIELD),),
            "fields in another order": (
                ("    float top_p;\n    uint32_t top_k;\n", "    uint32_t top_k;\n    float top_p;\n"),
                ("{ 256, 0.0f, 1.0f, 0,", "{ 256, 0.0f, 0, 1.0f,"),
            ),
            "a field of another type": ((topk, "    float top_k;"), ("1.0f, 0, 0.0f", "1.0f, 0.0f, 0.0f")),
            "another code": ((codes, "TENSORFOLD_NO_VISION = -9"),),
            "a new code": ((codes, f"{codes}, TENSORFOLD_BUSY = -11"),),
            "a new function": (("void tensorfold_close(", "void tensorfold_reset(void);\nvoid tensorfold_close("),),
            "a function less": (("uint8_t tensorfold_has_vision(TensorfoldEngine *engine);\n", ""),),
            "a wider parameter": (("uint32_t max_context", "uint64_t max_context"),),
            "another callback": (("uint32_t token_id", "uint64_t token_id"),),
        }
        for name, pairs in changes.items():
            with self.subTest(name):
                for arguments in ((), ("--check",)):
                    code, printed = self.run_with(changed(*pairs), *arguments)
                    self.assertEqual(code, 1)
                    self.assertIn(f"raise TENSORFOLD_ABI_VERSION above {VERSION}", printed)
                self.assertEqual({**self.read(), generator.HEADER: HEADER}, before)
                newer = changed(NEWER, *pairs)
                self.assertEqual((self.run_with(newer)[0], self.run_with(newer, "--check")), (0, (0, "")))
                for file, text in before.items():
                    (self.root / file).write_text(text, encoding="utf-8")

    def test_wording_order_and_defaults_need_no_new_version(self):
        close = "void tensorfold_close(TensorfoldEngine *engine);\n"
        first = "uint32_t tensorfold_abi_version(void);\n"
        header = changed(
            (close, ""), (first, f"/* moved */ {close}{first}"),
            ("void *user_data,\n", "void *context,\n"), ("DEFAULT { 256,", "DEFAULT { 512,"),
        )
        record = self.root / generator.RECORD
        record.write_text(record.read_text(encoding="utf-8").replace("// A second", "// Another"), encoding="utf-8")
        self.assertEqual(self.run_with(header)[0], 0)
        self.assertIn("    max_tokens: int = 512\n", self.read()["bindings/python/tensorfold_abi.py"])

    def test_a_file_without_its_two_marks_is_refused_and_nothing_is_written(self):
        name = "bindings/rust/lib.rs"
        text, start, end = self.read()[name], f"// {generator.START}\n", f"// {generator.END}\n"
        swapped = text.replace(start, "@").replace(end, start).replace("@", end)
        for broken in (text.replace(end, ""), text.replace(start, ""), text + start, swapped):
            (self.root / name).write_text(broken, encoding="utf-8")
            before = self.read()
            code, printed = self.run_with(HEADER)
            self.assertEqual((code, self.read()), (1, before))
            self.assertIn(f"{name} does not have one generated part", printed)

    def test_each_language_spells_out_what_a_wrong_guess_would_break(self):
        """The contract tests take all pointers as one kind and a flag as a number. These lines tell them apart."""
        lines = {
            "bindings/rust/lib.rs": [
                "    pub stop_on_eos: bool,", "    pub _pad: u8,", "            seed: 42,", "            top_p: 1.0,",
                "        error: *mut *const c_char,", "        image_paths: *const *const c_char,",
                "        options: *const Options,", "        on_token: Option<TokenCallback>,",
                "        user_data: *mut c_void,", "        stats: *mut Stats,", "    ) -> *mut RawEngine;",
            ],
            "bindings/node/tensorfold.mjs": [
                '  tensorfold_open: ["pointer", "buffer", "buffer", "u32", "buffer"],',
                '  tensorfold_close: ["void", "pointer"],', '  ["seed", "u64", 24, 42n],',
                '  ["stopOnEos", "bool", 34, true],',
                "export const OPTIONS_SIZE = 56;", "export const STATS_SIZE = 56;",
                'export const TOKEN_CALLBACK = ["u8", "pointer", "u32", "pointer", "usize"];',
            ],
            "bindings/python/tensorfold_abi.py": [
                "_TokenCallback = ctypes.CFUNCTYPE(_U8, _POINTER, _U32, _POINTER, _SIZE)",
                '    "tensorfold_open": (_POINTER, _TEXT, _TEXT, _U32, ctypes.POINTER(_TEXT)),',
            ],
            "bindings/swift/Sources/Tensorfold/Tensorfold.swift": [
                "        out.max_tokens = maxTokens", "        out.stop_on_eos = stopOnEos ? 1 : 0",
            ],
        }
        for name, wanted in lines.items():
            found = self.read()[name].splitlines()
            self.assertEqual([line for line in wanted if line not in found], [], name)

    def test_a_new_option_reaches_every_binding_and_works_in_python(self):
        header = changed(NEWER, (RESERVED, NEW_FIELD), ("0.0f, 0.0f, 0 }", "0.0f, 0.0f, 3 }"))
        self.assertEqual(self.run_with(header)[0], 0)
        files = self.read()
        self.assertIn('  ["draftLimit", "u32", 48, 3],\n', files["bindings/node/tensorfold.mjs"])
        self.assertIn("offset_of!(Options, draft_limit) == 48", files["bindings/rust/lib.rs"])
        self.assertIn("            draft_limit: 3,\n", files["bindings/rust/lib.rs"])
        self.assertIn("FIELD(TensorfoldOptions, uint32_t, draft_limit, 48);", files[generator.RECORD])
        swift = files["bindings/swift/Sources/Tensorfold/Tensorfold.swift"]
        self.assertIn("        presencePenalty: Float = 0,\n        draftLimit: UInt32 = 3\n    ) {", swift)
        self.assertIn("        out.draft_limit = draftLimit\n", swift)

        module = self.root / "bindings/python/tensorfold_abi.py"
        spec = importlib.util.spec_from_file_location("tensorfold_abi_newer", module)
        python = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = python
        self.addCleanup(sys.modules.pop, spec.name)
        spec.loader.exec_module(python)
        self.assertEqual(python.ABI_VERSION, VERSION + 1)
        self.assertEqual(bytes(python._native(python.Options(draft_limit=9)))[48:52], b"\x09\0\0\0")
        with self.assertRaisesRegex(ValueError, "draft_limit"):
            python._native(python.Options(draft_limit=-1))

    def test_no_generated_text_breaks_the_comment_rules(self):
        """Lines stay readable, and no two `//` comments follow each other."""
        for name, text in self.read().items():
            if name == generator.HEADER:
                continue
            mark = generator.BINDINGS.get(name, ("//",))[0]
            part = text.split(generator.START)[-1].split(generator.END)[0] if generator.START in text else text
            self.assertLessEqual(max(map(len, part.splitlines())), 115, name)
            self.assertIsNone(re.search(r"^\s*%s [^\n]*\n\s*%s " % (mark, mark), part, re.M), name)


if __name__ == "__main__":
    unittest.main()
