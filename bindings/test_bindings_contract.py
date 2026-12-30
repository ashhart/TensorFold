"""Check every binding and both engines against include/tensorfold.h, and stream through each compiled part."""
from __future__ import annotations

import os
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "bindings" / "python"))
import tensorfold_abi as tf

HEADER = (ROOT / "include" / "tensorfold.h").read_text(encoding="utf-8")
FAKE_ENGINE, ABI_CHECK = ROOT / "bindings" / "c" / "fake_engine.c", ROOT / "bindings" / "c" / "abi_check.c"
ENGINES = {"metal": ROOT / "engines" / "mlx_tf", "vulkan": ROOT / "engines" / "vulkan_tf"}
REPLY = b"Hello, \xf0\x9f\x98\x80\0 w\xc3\xb6rld"

# Every language's spelling of a type. All pointers are one kind, since only their size crosses the ABI.
KINDS = {
    "void": "void", "None": "void", "()": "void",
    "uint8_t": "u8", "c_ubyte": "u8", "bool": "u8", "uint32_t": "u32", "c_uint": "u32", "uint64_t": "u64",
    "int32_t": "i32", "c_int": "i32", "size_t": "size", "usize": "size",
    "float": "f32", "c_float": "f32", "double": "f64", "c_double": "f64",
    "pointer": "ptr", "buffer": "ptr", "function": "ptr",
}
SIZES = {"u8": 1, "u32": 4, "i32": 4, "f32": 4, "u64": 8, "f64": 8, "size": 8, "ptr": 8}


def tool(name: str, variable: str) -> list:
    """How to run a tool: its environment variable, such as CC="zig cc", or else its name. Empty when it is missing."""
    value = os.environ.get(variable, "").strip() or name
    program, *arguments = [value] if shutil.which(value) else shlex.split(value, posix=os.name == "posix")
    found = shutil.which(program)
    return [os.path.abspath(found), *arguments] if found else []


CC, CXX, RUSTC, NODE = tool("cc", "CC"), tool("c++", "CXX"), tool("rustc", "RUSTC"), tool("node", "NODE")
SWIFT, SWIFTC = tool("swift", "SWIFT"), tool("swiftc", "SWIFTC")
# Each JavaScript runtime with an FFI module, and what lets a script use it.
RUNTIMES = {
    "bun": (tool("bun", "BUN"), []),
    "deno": (tool("deno", "DENO"), ["run", "--allow-ffi", "--allow-read", "--allow-env"]),
    "node": (NODE, ["--experimental-ffi"]),
}


def kind(name: str) -> str:
    name = name.strip()
    if "*" in name or name.startswith("?*") or "Callback" in name or "TokenCb" in name or "[*" in name:
        return "ptr"
    name = name.removeprefix("const ")
    return KINDS.get(name, name)


def offsets(kinds: list) -> list:
    """Byte offsets under the C rule that a field sits at a multiple of its own size."""
    out, at = [], 0
    for one in kinds:
        size = SIZES[one]
        at = (at + size - 1) // size * size
        out.append(at)
        at += size
    return out


def snake(name: str) -> str:
    return re.sub(r"([A-Z])", lambda m: "_" + m[1].lower(), name)


def body(pattern: str, text: str) -> str:
    found = re.search(pattern, text, re.S)
    if found is None:
        raise AssertionError(f"{pattern!r} is not there")
    return found[1]


def split(arguments: str) -> list:
    return [part.strip() for part in arguments.split(",") if part.strip()]


def header_functions() -> dict:
    out = {}
    for result, name, arguments in re.findall(r"^(\w[\w *]*?)\b(tensorfold_\w+)\(([^;]*)\);", HEADER, re.M):
        parts = [] if arguments.strip() == "void" else split(arguments)
        out[name] = [kind(result), *(kind(re.sub(r"\w+$", "", part)) for part in parts)]
    return out


def header_struct(name: str) -> list:
    fields = re.findall(r"^    (\w+) (\w+);", body(r"typedef struct %s \{(.*?)\}" % name, HEADER), re.M)
    return [(field, kind(type_)) for type_, field in fields]


def header_codes() -> dict:
    return {name: int(value) for name, value in re.findall(r"^    TENSORFOLD_(\w+) = (-?\d+)", HEADER, re.M)}


def header_defaults() -> list:
    values = split(body(r"#define TENSORFOLD_OPTIONS_DEFAULT \{([^}]*)\}", HEADER))
    return [float(value.rstrip("f")) for value in values]


FUNCTIONS = header_functions()
OPTIONS, STATS = header_struct("TensorfoldOptions"), header_struct("TensorfoldStats")
DEFAULTS = dict(zip([name for name, _ in OPTIONS], header_defaults()))


class Contract(unittest.TestCase):
    maxDiff = None

    def test_the_header_was_read_whole(self):
        self.assertEqual(len(FUNCTIONS), HEADER.count(");\n") - HEADER.count("(*TensorfoldTokenCallback)"))
        self.assertEqual(len(FUNCTIONS), 10)
        self.assertEqual((len(OPTIONS), len(STATS), len(DEFAULTS), len(header_codes())), (14, 10, 14, 10))
        for fields in (OPTIONS, STATS):
            last = offsets([k for _, k in fields])[-1] + SIZES[fields[-1][1]]
            self.assertEqual((last + 7) // 8 * 8, 56)

    def test_c(self):
        source = ABI_CHECK.read_text(encoding="utf-8")
        for name, fields in (("TensorfoldOptions", OPTIONS), ("TensorfoldStats", STATS)):
            rows = re.findall(r"^FIELD\(%s, (\w+), (\w+), (\d+)\);" % name, source, re.M)
            want = [(field, k, at) for (field, k), at in zip(fields, offsets([k for _, k in fields]))]
            self.assertEqual([(field, kind(type_), int(at)) for type_, field, at in rows], want)
            self.assertIn(f"CHECK({name}, sizeof({name}) == 56);", source)
        codes = re.findall(r"^CHECK\((\w+), TENSORFOLD_\1 == (-?\d+)\);", source, re.M)
        self.assertEqual({name: int(value) for name, value in codes}, header_codes())

    def test_python(self):
        of = lambda type_: "void" if type_ is None else kind(getattr(type_, "__name__", ""))
        pointers = {"c_char_p", "c_void_p", "LP_c_char_p", "LP__Options", "LP__Stats", "CFunctionType"}
        table = {
            name: ["ptr" if getattr(t, "__name__", "") in pointers else of(t) for t in signature]
            for name, signature in tf._FUNCTIONS.items()
        }
        size = kind(tf._SIZE.__name__)
        for signature in table.values():
            signature[:] = ["size" if one == size else one for one in signature]
        # c_size_t and c_uint64 are one ctypes type on a 64-bit system, and u64 appears in no function.
        self.assertEqual(table, FUNCTIONS)
        for structure, fields in ((tf._Options, OPTIONS), (tf._Stats, STATS)):
            self.assertEqual([name for name, _ in structure._fields_], [name for name, _ in fields])
            self.assertEqual([getattr(structure, name).offset for name, _ in fields], offsets([k for _, k in fields]))
            self.assertEqual([getattr(structure, name).size for name, _ in fields], [SIZES[k] for _, k in fields])
        native = tf._native(tf.Options())
        self.assertEqual({name: getattr(native, name) for name in DEFAULTS}, DEFAULTS)
        self.assertEqual(tf.Stats._fields, tuple(name for name, _ in STATS))
        self.assertEqual(tf.ABI_VERSION, int(body(r"#define TENSORFOLD_ABI_VERSION (\d+)", HEADER)))
        self.assertEqual({code.name: code.value for code in tf.Code}, header_codes())

    def test_javascript(self):
        source = (ROOT / "bindings" / "node" / "tensorfold.mjs").read_text(encoding="utf-8")
        table = body(r"export const FUNCTIONS = \{(.*?)\n\};", source)
        read = {
            name: [kind(one) for one in re.findall(r'"(\w+)"', types)]
            for name, types in re.findall(r"^  (\w+): \[(.*?)\],", table, re.M | re.S)
        }
        self.assertEqual(read, FUNCTIONS)
        options = body(r"export const OPTIONS = \[(.*?)\n\];", source)
        rows = re.findall(r'^  \["(\w+)", "(\w+)", (\d+), ([^\]]+)\]', options, re.M)
        visible = [(name, k) for name, k in OPTIONS if not name.startswith("_")]
        places = dict(zip([name for name, _ in OPTIONS], offsets([k for _, k in OPTIONS])))
        found = [(snake(name), kind(k), int(at)) for name, k, at, _ in rows]
        self.assertEqual(found, [(name, k, places[name]) for name, k in visible])
        value = {"true": 1.0, "false": 0.0}
        given = {snake(n): value[v] if v in value else float(v.rstrip("n")) for n, _, _, v in rows}
        self.assertEqual(given, {name: DEFAULTS[name] for name, _ in visible})
        codes = re.findall(r"^  (\w+): (-?\d+),", body(r"export const CODES = \{(.*?)\n\};", source), re.M)
        self.assertEqual({name: int(value) for name, value in codes}, header_codes())
        rows = re.findall(r'^  \["(\w+)", "(\w+)", (\d+)\]', body(r"export const STATS = \[(.*?)\n\];", source), re.M)
        want = [(name, k, at) for (name, k), at in zip(STATS, offsets([k for _, k in STATS]))]
        self.assertEqual([(snake(n), k, int(at)) for n, k, at in rows], want)

    def test_rust(self):
        source = (ROOT / "bindings" / "rust" / "lib.rs").read_text(encoding="utf-8")
        found = {}
        for name, arguments, result in re.findall(r"fn (tensorfold_\w+)\(([^;]*?)\)(?: -> ([^;]+))?;", source):
            types = [part.split(":", 1)[1].strip() for part in split(arguments)]
            found[name] = [kind(result or "()"), *("ptr" if t.startswith("Option<") else kind(t) for t in types)]
        self.assertEqual(found, FUNCTIONS)
        for name, fields in (("Options", OPTIONS), ("Stats", STATS)):
            text = body(r"#\[repr\(C\)\]\n#\[derive[^\n]*\n(pub struct %s \{.*?\n\})" % name, source)
            self.assertEqual([(n, kind(t)) for n, t in re.findall(r"^    pub (\w+): (\w+),", text, re.M)], fields)
        text = body(r"impl Default for Options \{(.*?)\n\}", source)
        value = {"true": 1.0, "false": 0.0}
        rows = re.findall(r"^            (\w+): ([\w.]+),", text, re.M)
        self.assertEqual({name: value[v] if v in value else float(v) for name, v in rows}, DEFAULTS)
        codes = re.findall(r"^    pub const (\w+): i32 = (-?\d+);", body(r"pub mod code \{(.*?)\n\}", source), re.M)
        self.assertEqual({name: int(value) for name, value in codes}, header_codes())
        for name, fields in (("Options", OPTIONS), ("Stats", STATS)):
            places = re.findall(r"offset_of!\(%s, (\w+)\) == (\d+)\)" % name, source)
            want = zip([field for field, _ in fields], offsets([k for _, k in fields]))
            self.assertEqual([(field, int(at)) for field, at in places], list(want))

    def test_swift(self):
        source = (ROOT / "bindings/swift/Sources/Tensorfold/Tensorfold.swift").read_text(encoding="utf-8")
        codes = re.findall(r"public static let (\w+) = Code\(rawValue: (-?\d+)\)", source)
        self.assertEqual({snake(name).upper(): int(value) for name, value in codes}, header_codes())
        text = body(r"public struct Options: [^{]*\{(.*?)\n\}", source)
        swift = {"UInt32": "u32", "UInt64": "u64", "Float": "f32", "Bool": "u8", "Double": "f64"}
        visible = [(name, k) for name, k in OPTIONS if not name.startswith("_")]
        rows = re.findall(r"^        (\w+): (\w+) = ([\w.]+),?$", text, re.M)
        self.assertEqual([(snake(name), swift[type_]) for name, type_, _ in rows], visible)
        value = {"true": 1.0, "false": 0.0}
        given = {snake(name): value[v] if v in value else float(v) for name, _, v in rows}
        self.assertEqual(given, {name: DEFAULTS[name] for name, _ in visible})
        self.assertEqual(re.findall(r"^    public var (\w+): (\w+)$", text, re.M), [row[:2] for row in rows])
        for pattern in (r"self\.(\w+) = (\w+)", r"out\.(\w+) = (\w+)(?: \? 1 : 0)?"):
            pairs = re.findall(r"^        %s$" % pattern, text, re.M)
            self.assertEqual([(snake(a), snake(b)) for a, b in pairs], [(name, name) for name, _ in visible])
        text = body(r"public struct Stats: [^{]*\{(.*?)\n\}", source)
        rows = re.findall(r"^    public let (\w+): (\w+)$", text, re.M)
        self.assertEqual([(snake(name), swift[type_]) for name, type_ in rows], STATS)
        pairs = re.findall(r"^        (\w+) = native\.(\w+)$", text, re.M)
        self.assertEqual([(snake(a), b) for a, b in pairs], [(name, name) for name, _ in STATS])

    def test_both_engines_export_every_function(self):
        for backend, engine in ENGINES.items():
            with self.subTest(backend):
                shim = (engine / "src" / "c_api_tensorfold.zig").read_text(encoding="utf-8")
                found = {}
                pattern = r"^pub export fn (\w+)\(([^{]*?)\) callconv\(\.c\) ([^{]+) \{"
                for name, arguments, result in re.findall(pattern, shim, re.M):
                    types = re.findall(r"\w+: (.+?)(?=,\s*\w+: |,?\s*$)", arguments, re.S)
                    found[name] = [kind(result), *map(kind, types)]
                self.assertEqual(found, FUNCTIONS)
                self.assertIn(f'return "{backend}";', shim)
                c_api = (engine / "src" / "c_api.zig").read_text(encoding="utf-8")
                self.assertIn('_ = @import("c_api_tensorfold.zig");', c_api)
                for suffix, fields in (("GenOptions", OPTIONS), ("Stats", STATS)):
                    text = body(r"pub const \w+%s = extern struct \{(.*?)\n\};" % suffix, c_api)
                    rows = re.findall(r"^    (\w+): (\w+) = ([\d.]+),", text, re.M)
                    self.assertEqual([(n, kind(t)) for n, t, _ in rows], fields)
                    if suffix == "GenOptions":
                        self.assertEqual({n: float(v) for n, _, v in rows}, DEFAULTS)

    def test_both_engines_share_one_set_of_rules(self):
        rules = [engine / "src" / "c_api_rules.zig" for engine in ENGINES.values()]
        metal, vulkan = (path.read_text(encoding="utf-8") for path in rules)
        self.assertEqual(metal, vulkan)
        worded = re.findall(r"^        (-?\d+) => \"", body(r"pub fn errorText(.*?)\n\}", metal), re.M)
        self.assertEqual(sorted(map(int, worded)), sorted(header_codes().values()))
        self.assertEqual(int(body(r"bad_option: i32 = (-\d+);", metal)), header_codes()["BAD_OPTION"])
        self.assertEqual(int(body(r"abi_version: u32 = (\d+);", metal)), tf.ABI_VERSION)


class Streaming(unittest.TestCase):
    """The parts that need another language's tools. Each is skipped when its tool is not installed."""

    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)

    def run_ok(self, *command, **kwargs):
        done = subprocess.run([str(part) for part in command], capture_output=True, timeout=300, **kwargs)
        self.assertEqual(done.returncode, 0, (done.stdout + done.stderr).decode("utf-8", "replace"))
        return done

    def cc(self, output, *arguments):
        flags = ["-std=c99", "-Wall", "-Wextra", "-Werror", "-pedantic", "-I", ROOT / "include"]
        self.run_ok(*CC, *flags, *arguments, "-o", self.folder / output)
        return self.folder / output

    @unittest.skipUnless(CC and os.name == "posix", "needs a C compiler")
    def test_a_c_compiler_confirms_the_layout_and_notices_each_change(self):
        """Each changed header is missing its own size checks, so abi_check.c alone has to notice."""
        copy, output = self.folder / "tensorfold.h", self.folder / "check.o"
        command = [*CC, "-std=c99", "-pedantic-errors", "-I", self.folder, "-c", ABI_CHECK, "-o", output]
        changes = {
            "    float top_p;\n    uint32_t top_k;\n": "    uint32_t top_k;\n    float top_p;\n",
            "    uint64_t seed;\n": "    double seed_; uint64_t seed;\n",
            "TENSORFOLD_TOO_LONG = -6": "TENSORFOLD_TOO_LONG = -16",
            "tensorfold_error_text(int32_t code)": "tensorfold_error_text(int64_t code)",
            "uint32_t token_id,": "uint64_t token_id,",
        }
        copy.write_text(HEADER, encoding="utf-8")
        self.run_ok(*command)
        for old, new in changes.items():
            with self.subTest(old.strip()):
                self.assertEqual(HEADER.count(old), 1)
                copy.write_text(re.sub(r"typedef char .*;", "", HEADER.replace(old, new)), encoding="utf-8")
                done = subprocess.run([str(part) for part in command], capture_output=True, timeout=60)
                self.assertNotEqual(done.returncode, 0)
                self.assertIn(b"abi_check.c", done.stderr)

    @unittest.skipUnless(CC and os.name == "posix", "needs a C compiler")
    def test_c_example_streams_exact_bytes_and_stops_when_its_output_fails(self):
        example = self.cc("example", ROOT / "bindings" / "c" / "example.c", FAKE_ENGINE)
        done = self.run_ok(example, "/model", "Hi")
        self.assertEqual(done.stdout, REPLY)
        self.assertIn(b"script on Fake GPU", done.stderr)
        self.assertIn(b"8 tokens, 250.2", done.stderr)
        for arguments, words in ((("/missing", "Hi"), b"FileNotFound"), (("/model", "fail"), b"the engine failed")):
            done = subprocess.run([str(example), *arguments], capture_output=True, timeout=60)
            self.assertEqual(done.returncode, 1)
            self.assertIn(words, done.stderr)
        if os.path.exists("/dev/full"):
            with open("/dev/full", "wb") as full:
                done = subprocess.run([str(example), "/model", "Hi"], stdout=full, stderr=subprocess.PIPE, timeout=60)
            self.assertEqual(done.returncode, 1)
            self.assertIn(b"1 tokens", done.stderr)

    @unittest.skipUnless(CC and os.name == "posix", "needs a C compiler")
    def test_python_streams_from_a_compiled_library(self):
        library = self.cc("libfake.so", "-shared", "-fPIC", FAKE_ENGINE)
        with tf.Engine("/model", library=library) as engine:
            self.assertEqual((engine.backend, engine.device, engine.arch), ("fake", "Fake GPU", "script"))
            self.assertIs(engine.has_vision, False)
            self.assertEqual(engine.generate("Hi").data, REPLY)
            self.assertEqual(b"".join(token.data for token in engine.stream("Hi")), REPLY)
            stopped = engine.generate("Hi", lambda token: token.id != 7)
            self.assertEqual((stopped.ids, stopped.stats.completion_tokens), ([101, 4294967295, 7], 3))
            images = ["/image.png", "/other.png"]
            for prompt, options, code in (
                ("", {}, tf.Code.NO_PROMPT), ("fail", {}, tf.Code.ENGINE_FAILED),
                ("Hi", {"top_p": 0.0}, tf.Code.BAD_OPTION),
                ("Hi", {"images": images[:1] * 2}, tf.Code.NO_VISION), ("Hi", {"images": images}, tf.Code.BAD_IMAGE),
            ):
                with self.assertRaises(tf.TensorfoldError) as caught:
                    engine.generate(prompt, **options)
                self.assertEqual(caught.exception.code, code)
            received = engine.generate(
                "options", max_tokens=11, temperature=0.5, top_p=0.25, top_k=12, min_p=0.125, seed=2**64 - 1,
                enable_thinking=True, repetition_penalty=1.5, frequency_penalty=-0.75, presence_penalty=2.0,
            )
            self.assertEqual(received.text, "11 0.5 0.25 12 0.125 18446744073709551615 1 0 1 0 1.5 -0.75 2 0")
            self.assertEqual(received.stats, (7, 1, 3, 4, 5, 6, 7.5, 8.5, 9.5, 250.25))
            self.assertEqual(engine.generate("options").text, "256 0 1 0 0 42 0 0 1 0 1 0 0 0")
        with self.assertRaisesRegex(tf.TensorfoldError, "FileNotFound"):
            tf.Engine("/missing", library=library)

    @unittest.skipUnless(CC and os.name == "posix", "needs a C compiler")
    def test_javascript_streams_from_a_compiled_library(self):
        probe, usable = [*NODE, "--experimental-ffi", "-e", "import('node:ffi')"], {}
        for name, (command, flags) in RUNTIMES.items():
            if command and (name != "node" or subprocess.run(probe, capture_output=True, timeout=60).returncode == 0):
                usable[name] = [*command, *flags]
        if not usable:
            self.skipTest("needs Bun, Deno or Node.js 26.1")
        library = self.cc("libfake.so", "-shared", "-fPIC", FAKE_ENGINE)
        for name, command in usable.items():
            with self.subTest(name):
                check = ROOT / "bindings" / "node" / "native_check.mjs"
                self.assertIn(b"passed", self.run_ok(*command, check, library, cwd=self.folder).stdout)

    @unittest.skipUnless(CXX, "needs a C++ compiler")
    def test_the_header_is_also_cpp(self):
        source = self.folder / "use.cpp"
        source.write_text('#include "tensorfold.h"\nTensorfoldOptions options = TENSORFOLD_OPTIONS_DEFAULT;\n')
        flags = ["-std=c++11", "-Wall", "-Wextra", "-Werror", "-pedantic", "-I", ROOT / "include"]
        self.run_ok(*CXX, *flags, "-c", source, "-o", self.folder / "use.o")

    @unittest.skipUnless(RUSTC, "needs rustc")
    def test_rust_streaming(self):
        source, tests = ROOT / "bindings" / "rust" / "lib.rs", self.folder / "tests"
        self.run_ok(*RUSTC, "--edition", "2021", "-D", "warnings", "--test", source, "-o", tests)
        self.assertIn(b"6 passed", self.run_ok(tests).stdout)

    @unittest.skipUnless(CC and RUSTC and os.name == "posix", "needs a C compiler and rustc")
    def test_rust_streams_from_a_compiled_library(self):
        self.cc("libmlxtf.dylib" if sys.platform == "darwin" else "libvulkantf.so", "-shared", "-fPIC", FAKE_ENGINE)
        rust, crate = ROOT / "bindings" / "rust", self.folder / "libtensorfold_abi.rlib"
        flags = ["--edition", "2021", "-D", "warnings", "-L", self.folder]
        library = ["--crate-type", "rlib", "--crate-name", "tensorfold_abi"]
        self.run_ok(*RUSTC, *flags, *library, rust / "lib.rs", "-o", crate)
        check = self.folder / "check"
        self.run_ok(*RUSTC, *flags, "--extern", f"tensorfold_abi={crate}", rust / "native_check.rs", "-o", check)
        found = {"LD_LIBRARY_PATH": str(self.folder), "DYLD_LIBRARY_PATH": str(self.folder)}
        self.assertIn(b"passed", self.run_ok(check, env={**os.environ, **found}).stdout)

    @unittest.skipUnless(CC and SWIFTC and os.name == "posix", "needs a C compiler and Swift")
    def test_swift_streams_from_a_compiled_library(self):
        swift, engine = ROOT / "bindings" / "swift", self.cc("fake_engine.o", "-c", "-fPIC", FAKE_ENGINE)
        flags = ["-parse-as-library", "-module-cache-path", self.folder / "cache", "-I", swift / "Sources/CTensorfold"]
        sources = [swift / "Sources/Tensorfold/Tensorfold.swift", swift / "Tests/Checks.swift"]
        self.run_ok(*SWIFTC, *flags, *sources, engine, "-o", self.folder / "checks")
        self.assertIn(b"passed", self.run_ok(self.folder / "checks").stdout)

    @unittest.skipUnless(CC and SWIFT and SWIFTC and os.name == "posix", "needs a C compiler and Swift")
    def test_an_app_can_use_the_swift_package(self):
        """The app names the package, its product and the linker flags as README.md does."""
        self.cc("libmlxtf.dylib" if sys.platform == "darwin" else "libvulkantf.so", "-shared", "-fPIC", FAKE_ENGINE)
        app = self.folder / "app"
        (app / "Sources" / "App").mkdir(parents=True)
        (app / "Package.swift").write_text(f"""// swift-tools-version: 5.9
import PackageDescription

let package = Package(
    name: "App",
    platforms: [.macOS(.v14)],
    dependencies: [.package(path: "{ROOT}/bindings/swift")],
    targets: [.executableTarget(name: "App", dependencies: [.product(name: "Tensorfold", package: "swift")])]
)
""", encoding="utf-8")
        main = 'import Tensorfold\n\nprint(try Engine(model: "/model").generate("Hi").text)\n'
        (app / "Sources" / "App" / "main.swift").write_text(main, encoding="utf-8")
        flags = ["-Xlinker", f"-L{self.folder}", "-Xlinker", "-rpath", "-Xlinker", self.folder]
        self.assertIn(REPLY + b"\n", self.run_ok(*SWIFT, "run", "--package-path", app, *flags, "App").stdout)

    def test_qwen4_folders_open_on_the_native_engine(self):
        """Both opens fail before Metal, so this needs the built library but no model or GPU."""
        library = tf.library_path()
        if not library.is_file() or b"Qwen4TokenizerMissing" not in library.read_bytes():
            self.skipTest("needs libmlxtf from zig build mlx-qwen4-build")
        (self.folder / "config.json").write_text('{"model_type": "qwen4_moe"}', encoding="utf-8")
        for draft, reason in ((None, "Qwen4TokenizerMissing"), ("/draft", "DrafterNotSupported")):
            with self.subTest(reason), self.assertRaisesRegex(tf.TensorfoldError, reason):
                tf.Engine(self.folder, draft, library=library)

    @unittest.skipUnless(NODE, "needs Node.js")
    def test_javascript_streaming(self):
        major = int(self.run_ok(*NODE, "--version").stdout.decode().lstrip("v").split(".")[0])
        if major < 22:
            self.skipTest("the tests use Node.js 22's test runner")
        self.run_ok(*NODE, "--test", ROOT / "bindings" / "node" / "tensorfold.test.mjs", cwd=self.folder)


if __name__ == "__main__":
    unittest.main()
