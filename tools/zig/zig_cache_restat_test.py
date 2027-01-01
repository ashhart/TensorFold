"""A restored build cache stays cached when only file ids changed, and still misses when contents changed."""
import ast
import os
import re
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
import unittest

ROOT = Path(__file__).resolve().parents[2]
TOOL = ROOT / "tools/zig/zig_cache_restat.zig"
# One fixed CPU: a compile's cache key carries the CPU of the core Zig runs on, and a GB10 has two kinds of core.
BUILD = """const std = @import("std");

pub fn build(b: *std.Build) void {
    const target = b.resolveTargetQuery(.{ .cpu_model = .baseline });
    const from_c = b.addObject(.{ .name = "from_c", .root_module = b.createModule(.{ .target = target }) });
    from_c.root_module.addCSourceFile(.{ .file = b.path("src/hello.c") });
    b.getInstallStep().dependOn(&from_c.step);
    const from_zig = b.addExecutable(.{ .name = "from_zig", .root_module = b.createModule(.{
        .root_source_file = b.path("src/hello.zig"),
        .target = target,
    }) });
    const run = b.addRunArtifact(from_zig);
    run.addFileInput(b.path("src/input.txt"));
    run.expectExitCode(0);
    b.getInstallStep().dependOn(&run.step);
}
"""
# The same steps, but the executable links the C object, so a changed C file reaches all three.
LINKED = BUILD.replace("    const run = b.addRunArtifact",
                       "    from_zig.root_module.addObject(from_c);\n    const run = b.addRunArtifact")
# A step writes a large output that a second step reads, so a manifest records that output in o/.
BLOB_BUILD = """const std = @import("std");

pub fn build(b: *std.Build) void {
    const target = b.resolveTargetQuery(.{ .cpu_model = .baseline });
    const tool = b.addExecutable(.{ .name = "blob", .root_module = b.createModule(.{
        .root_source_file = b.path("src/blob.zig"),
        .target = target,
    }) });
    const make = b.addRunArtifact(tool);
    make.setName("make blob");
    make.addArg("make");
    const blob = make.addOutputFileArg("blob.bin");
    const check = b.addRunArtifact(tool);
    check.setName("check blob");
    check.addFileArg(blob);
    check.expectExitCode(0);
    b.getInstallStep().dependOn(&check.step);
}
"""
BLOB_MIB = 64
BLOB_TOOL = """const std = @import("std");

pub fn main(init: std.process.Init) !void {
    const io = init.io;
    const args = try init.minimal.args.toSlice(init.arena.allocator());
    if (args.len != 3) return (try std.Io.Dir.cwd().openFile(io, args[1], .{})).close(io);
    const file = try std.Io.Dir.cwd().createFile(io, args[2], .{});
    defer file.close(io);
    const chunk = try init.arena.allocator().alloc(u8, 1 << 20);
    for (chunk, 0..) |*byte, i| byte.* = @truncate(i *% 31);
    for (0..MIB) |i| try file.writePositionalAll(io, chunk, i << 20);
}
""".replace("MIB", str(BLOB_MIB))
SOURCES = {
    "src/hello.c": "int hello(void) { return 7; }\n",
    "src/hello.zig": "pub fn main() void {}\n",
    "src/input.txt": "same contents\n",
}


class RestatTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.zig = os.environ.get("ZIG") or shutil.which("zig")
        if not cls.zig:
            raise unittest.SkipTest("no Zig compiler found (set ZIG, or put zig on PATH)")
        cls._tool_dir = tempfile.TemporaryDirectory(prefix="tensorfold-restat-bin-")
        cls.addClassCleanup(cls._tool_dir.cleanup)
        info = subprocess.run([cls.zig, "env"], capture_output=True, text=True, timeout=60, check=True).stdout
        lib = re.search(r'^\s*\.lib_dir = ("(?:[^"\\]|\\.)*"),$', info, re.MULTILINE)
        if not lib:
            raise AssertionError("zig env did not report .lib_dir")
        cls.zig_lib = ast.literal_eval(lib[1])
        exe_name = "zig_cache_restat.exe" if sys.platform == "win32" else "zig_cache_restat"
        cls.tool_bin = str(Path(cls._tool_dir.name) / exe_name)
        cls.warm_global = Path(cls._tool_dir.name) / "zg"
        build_env = {
            **os.environ,
            "ZIG_LOCAL_CACHE_DIR": str(Path(cls._tool_dir.name) / "zl"),
            "ZIG_GLOBAL_CACHE_DIR": str(cls.warm_global),
        }
        res = subprocess.run(
            [cls.zig, "build-exe", "-ODebug", f"-femit-bin={cls.tool_bin}", str(TOOL)],
            cwd=ROOT, env=build_env, capture_output=True, text=True, timeout=300,
        )
        if res.returncode != 0:
            raise AssertionError(res.stdout + res.stderr)

    def setUp(self):
        temporary = tempfile.TemporaryDirectory(prefix="tensorfold-restat-")
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.cache = self.root / ".zig-cache"
        self.global_cache = self.warm_global
        self.env = {**os.environ, "ZIG_LOCAL_CACHE_DIR": str(self.cache), "ZIG_GLOBAL_CACHE_DIR": str(self.global_cache)}
        (self.root / "src").mkdir()
        (self.root / "build.zig").write_text(BUILD, newline="\n")
        for path, text in SOURCES.items():
            (self.root / path).write_text(text, newline="\n")
        self.restat_command = [self.tool_bin, str(self.cache), self.zig_lib]

    def run_zig(self, command):
        result = subprocess.run(command, cwd=self.root, env=self.env, capture_output=True, text=True, timeout=300)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        return result.stdout + result.stderr

    def restat_then_build(self, *extra):
        self.restat_line = self.run_zig(self.restat_command + list(extra)).strip().splitlines()[-1]
        print(self.restat_line)
        summary = self.run_zig([self.zig, "build", "--summary", "all"]).splitlines()
        steps = {}
        for name, marker in (("c", "compile obj from_c"), ("zig", "compile exe from_zig"), ("run", "run exe from_zig")):
            line = next(line for line in summary if marker in line and "(reused)" not in line)
            steps[name] = " cached" in line
        return steps

    def new_ids(self):
        for path in SOURCES:
            file = self.root / path
            copy = file.with_suffix(".copy")
            shutil.copyfile(file, copy)
            file.unlink()
            copy.rename(file)

    def restore_cache(self):
        saved = self.root / "saved-cache"
        shutil.copytree(self.cache, saved)
        shutil.rmtree(self.cache)
        saved.rename(self.cache)

    def test_only_a_real_change_misses(self):
        self.run_zig([self.zig, "build"])
        all_cached = {"c": True, "zig": True, "run": True}
        self.new_ids()
        self.assertEqual(self.restat_then_build(), all_cached, "a new file id alone must not miss")
        self.new_ids()
        self.restore_cache()
        self.assertEqual(self.restat_then_build(), all_cached, "a restored cache must not miss")
        (self.root / "src/input.txt").write_text("other contents\n", newline="\n")
        self.assertEqual(self.restat_then_build(), {"c": True, "zig": True, "run": False}, "a changed input reruns")
        (self.root / "src/hello.c").write_text("int hello(void) { return 8; }\n", newline="\n")
        self.assertEqual(self.restat_then_build(), {"c": False, "zig": True, "run": True}, "changed C compiles")
        (self.root / "src/hello.zig").write_text("pub fn main() void {\n    _ = 1;\n}\n", newline="\n")
        self.assertEqual(self.restat_then_build(), {"c": True, "zig": False, "run": False}, "changed Zig compiles, runs")

    def test_prune_keeps_one_build(self):
        (self.root / "build.zig").write_text(LINKED, newline="\n")
        calls = "extern fn hello() c_int;\n\npub fn main() void {\n    _ = hello();\n}\n"
        (self.root / "src/hello.zig").write_text(calls, newline="\n")
        self.run_zig([self.zig, "build"])
        self.new_ids()
        self.restore_cache()
        all_cached = {"c": True, "zig": True, "run": True}
        self.assertEqual(self.restat_then_build("--prune"), all_cached, "pruning keeps what can still hit")
        self.assertIn(", 0 pruned", self.restat_line)
        before = {path.name for path in (self.cache / "o").iterdir()}
        (self.root / "src/hello.c").write_text("int hello(void) { return 8; }\n", newline="\n")
        none_cached = {"c": False, "zig": False, "run": False}
        self.assertEqual(self.restat_then_build("--prune"), none_cached, "a changed C file reaches all three")
        found = re.search(r"(\d+) pruned with (\d+) output folders", self.restat_line)
        pruned, folders = int(found[1]), int(found[2])
        self.assertGreaterEqual(pruned, 3, self.restat_line)
        self.assertGreaterEqual(folders, 2, self.restat_line)
        after = {path.name for path in (self.cache / "o").iterdir()}
        self.assertEqual(len(before - after), folders, "the pruned folders are the ones gone")
        self.assertEqual(len(after), len(before), "each pruned folder's build replaced it, so the cache didn't grow")

    def test_prune_keeps_separate_global_cache(self):
        self.assertNotEqual(self.global_cache.resolve(), self.cache.resolve())
        (self.root / "build.zig").write_text(LINKED, newline="\n")
        calls = "extern fn hello() c_int;\n\npub fn main() void {\n    _ = hello();\n}\n"
        (self.root / "src/hello.zig").write_text(calls, newline="\n")
        self.run_zig([self.zig, "build"])
        self.new_ids()
        self.restore_cache()
        all_cached = {"c": True, "zig": True, "run": True}
        self.assertEqual(self.restat_then_build("--prune"), all_cached, "separate global cache must stay cached under --prune")
        self.assertIn(", 0 pruned", self.restat_line)

    def restat_counts(self, *extra):
        started = time.perf_counter()
        line = self.run_zig(self.restat_command + list(extra)).strip().splitlines()[-1]
        print(f"{line} ({time.perf_counter() - started:.3f}s)")
        counts = {name: int(found) for found, name in re.findall(r"(\d+) ([a-z]+(?: [a-z]+)*?)(?: with|,|$)", line)}
        self.assertTrue({"records updated", "changed", "outputs read"} <= counts.keys(), line)
        return counts

    def blob_steps(self):
        summary = self.run_zig([self.zig, "build", "--summary", "all"]).splitlines()
        return {name: " cached" in next(line for line in summary if f"{name} blob" in line) for name in ("make", "check")}

    def test_outputs_are_read_only_when_their_ids_moved(self):
        (self.root / "build.zig").write_text(BLOB_BUILD, newline="\n")
        (self.root / "src/blob.zig").write_text(BLOB_TOOL, newline="\n")
        self.run_zig([self.zig, "build"])
        blob = next((self.cache / "o").glob("*/blob.bin"))
        self.assertEqual(blob.stat().st_size, BLOB_MIB << 20)
        self.restat_counts()
        unmoved = self.restat_counts("--prune")
        self.assertEqual((unmoved["outputs read"], unmoved["records updated"], unmoved["pruned"]), (0, 0, 0))
        self.assertEqual(self.blob_steps(), {"make": True, "check": True}, "an output whose stat matches stays cached")
        self.restore_cache()
        restored = self.restat_counts("--prune")
        self.assertGreaterEqual(restored["outputs read"], 2, "a restored output is read once to prove its bytes")
        self.assertGreaterEqual(restored["records updated"], 2)
        self.assertEqual((restored["changed"], restored["pruned"]), (0, 0))
        self.assertEqual(self.restat_counts()["outputs read"], 0, "its new id was written back")
        self.assertEqual(self.blob_steps(), {"make": True, "check": True}, "a restored output stays cached")
        # A build rewrites its runner's o/<hex>/dependencies.zig, so one restat settles ids before each probe.
        self.restat_counts()
        data = blob.read_bytes()
        copy = blob.with_suffix(".copy")
        copy.write_bytes(bytes([data[0] ^ 1]) + data[1:])
        copy.replace(blob)
        corrupt = self.restat_counts("--prune")
        self.assertEqual((corrupt["outputs read"], corrupt["changed"]), (1, 1), "same size, new id, other bytes")
        self.assertGreaterEqual(corrupt["pruned"], 1)
        self.assertEqual(self.blob_steps(), {"make": True, "check": False}, "the step that read it reruns")
        self.restat_counts()
        with blob.open("ab") as grown:
            grown.write(b"!")
        grown = self.restat_counts("--prune")
        self.assertEqual((grown["outputs read"], grown["changed"]), (0, 1), "a new size misses without a read")
        self.assertGreaterEqual(grown["pruned"], 1)
        self.assertEqual(self.blob_steps(), {"make": True, "check": False})

    def outputs(self):
        return {path.name for path in (self.cache / "o").iterdir()}

    def c_output(self):
        return {path.parent.name for path in (self.cache / "o").glob("*/from_c.o")}

    def test_prune_sweeps_a_rebuilt_steps_orphaned_output(self):
        self.run_zig([self.zig, "build"])
        all_cached = {"c": True, "zig": True, "run": True}
        self.assertEqual(self.restat_then_build("--prune"), all_cached)
        self.assertNotIn("orphaned", self.restat_line, "a fresh build leaves no orphan")
        (self.cache / "o/keep-me").mkdir()
        (self.cache / "o" / ("A" * 32)).mkdir()
        before = self.outputs()
        [old] = self.c_output()
        (self.root / "src/hello.c").write_text("int hello(void) { return 8; }\n", newline="\n")
        self.run_zig([self.zig, "build"])
        [new] = self.c_output() - {old}
        rebuilt = self.outputs()
        self.assertIn(old, rebuilt, "Zig rewrote h/<name> in place and left the old folder behind")
        self.restat_counts()
        self.assertIn(old, self.outputs(), "only --prune sweeps")
        self.assertEqual(self.restat_then_build("--prune"), all_cached, "only orphans went")
        swept = int(re.search(r"(\d+) orphaned output folders", self.restat_line)[1])
        after = self.outputs()
        self.assertEqual(self.c_output(), {new})
        self.assertNotIn(old, after)
        self.assertLessEqual({"keep-me", "A" * 32}, after, "a folder Zig didn't name stays")
        self.assertEqual(len(after), len(before), "the rebuilt steps' old folders went, so the cache didn't grow")
        self.assertEqual(swept, len(rebuilt - after), self.restat_line)

    def test_prune_sweeps_no_orphan_unless_every_manifest_was_read(self):
        self.run_zig([self.zig, "build"])
        orphan = self.cache / "o" / ("0123456789abcdef" * 2)
        unknown = self.cache / "h" / ("fedcba9876543210" * 2)
        notes = self.cache / "h/notes"
        plants = (
            ("a corrupt manifest", unknown, lambda path: path.write_bytes(b"\xff" * 7), 1),
            ("a file not named like a manifest", notes, lambda path: path.write_bytes(b"\0"), 0),
            ("a zero-byte file not named like a manifest", notes, lambda path: path.write_bytes(b""), 1),
            ("an upper-case zero-byte manifest", unknown.with_name(unknown.name.upper()), lambda path: path.touch(), 1),
            ("a folder in h/", unknown, Path.mkdir, 0),
        )
        for name, planted, plant, unreadable in plants:
            with self.subTest(name):
                orphan.mkdir()
                (orphan / "out.bin").write_bytes(b"out")
                plant(planted)
                counts = self.restat_counts("--prune")
                self.assertEqual((counts["unreadable"], counts["pruned"]), (unreadable, 0))
                self.assertNotIn("orphaned output folders", counts)
                self.assertTrue(orphan.is_dir(), "an output of a manifest it couldn't read may be live")
                self.assertTrue(planted.exists(), "only a zero-byte manifest Zig named is deleted")
                if planted.is_dir():
                    planted.rmdir()
                else:
                    planted.unlink()
                self.assertEqual(self.restat_counts("--prune")["orphaned output folders"], 1, "once all are read")
                self.assertFalse(orphan.exists())

    def test_prune_deletes_a_failed_steps_zero_byte_manifest(self):
        self.run_zig([self.zig, "build"])
        orphan = self.cache / "o" / ("0123456789abcdef" * 2)
        orphan.mkdir()
        (orphan / "out.bin").write_bytes(b"out")
        empty = self.cache / "h" / ("fedcba9876543210" * 2)
        empty.touch()
        kept = self.restat_counts()
        self.assertEqual(kept["unreadable"], 1, "without --prune it is only counted")
        self.assertTrue(empty.exists())
        self.assertTrue(orphan.is_dir())
        swept = self.restat_counts("--prune")
        self.assertEqual((swept["unreadable"], swept["pruned"], swept["orphaned output folders"]), (0, 1, 1))
        self.assertFalse(empty.exists(), "a zero-byte manifest records nothing that can hit")
        self.assertFalse(orphan.exists(), "so it no longer stops the sweep")
        self.assertEqual(self.restat_then_build("--prune"), {"c": True, "zig": True, "run": True})

if __name__ == "__main__":
    unittest.main()
