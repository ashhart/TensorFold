"""Planted-fault, negative, tarball, shallow-clone, and pr_check integration tests for portability_check."""
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

TOOLS_DIR = Path(__file__).resolve().parents[1]
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))
ZIG_TOOLS_DIR = TOOLS_DIR / "zig"
if str(ZIG_TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(ZIG_TOOLS_DIR))

import portability_check as pchk
import pr_check as pc

REPO_ROOT = TOOLS_DIR.parent


def _adds(text: str) -> list[tuple[int, str]]:
    """Return every line of text as an added (lineno, line) tuple."""
    return list(enumerate(text.split("\n"), 1))


def _run_git(root: Path, *args: str) -> None:
    """Run git with isolated environment inside a temporary test repo."""
    env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
    env.update(GIT_AUTHOR_NAME="test", GIT_AUTHOR_EMAIL="test@example.invalid",
               GIT_COMMITTER_NAME="test", GIT_COMMITTER_EMAIL="test@example.invalid")
    subprocess.run(["git", "-C", str(root), *args], env=env, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)


class WindowsPosixGuardTests(unittest.TestCase):
    def _check(self, rel: str, text: str, added=None):
        adds = _adds(text) if added is None else added
        return pchk.check_changes({}, {rel: text}, {rel}, {rel: adds})

    def test_catches_unguarded_setenv_unsetenv_environ_posix_and_frommode(self):
        cases = [
            ('extern "c" fn setenv([*:0]const u8, [*:0]const u8, c_int) c_int;\n', "setenv/unsetenv"),
            ('extern "c" fn unsetenv([*:0]const u8) c_int;\n', "setenv/unsetenv"),
            ('extern "c" var environ: [*:null]?[*:0]u8;\n', "environ"),
            ('extern "c" const environ: [*:null]?[*:0]u8;\n', "environ"),
            ('extern "c" fn mmap(?*anyopaque, usize, c_int, c_int, c_int, i64) ?*anyopaque;\n', "mmap/munmap/clock_gettime"),
            ('extern "c" fn munmap(*anyopaque, usize) c_int;\n', "mmap/munmap/clock_gettime"),
            ('extern "c" fn clock_gettime(c_int, *anyopaque) c_int;\n', "mmap/munmap/clock_gettime"),
            ('try dir.writeFile(io, .{ .sub_path = "a", .data = "x", .flags = .{ .permissions = .fromMode(0o600) } });\n', ".fromMode()"),
        ]
        for src, needle in cases:
            with self.subTest(needle=needle, src=src.strip()):
                found = self._check("zig/src/core/sample.zig", src)
                self.assertEqual(len(found), 1, f"expected 1 finding, got {found}")
                self.assertEqual(found[0][0], "ERROR")
                self.assertIn(needle, found[0][1])

    def test_catches_added_test_referencing_existing_unguarded_mmap(self):
        body = (
            'extern "c" fn mmap(?*anyopaque, usize, c_int, c_int, c_int, i64) ?*anyopaque;\n'
            'test "new map" {\n'
            '    _ = mmap(null, 4096, 1, 2, 0, 0);\n'
            '}\n'
        )
        added = [(2, 'test "new map" {'), (3, '    _ = mmap(null, 4096, 1, 2, 0, 0);'), (4, "}")]
        found = self._check("zig/src/xpu/dev.zig", body, added=added)
        self.assertEqual(len(found), 1)
        self.assertIn("mmap/munmap", found[0][1])

    def test_allows_properly_guarded_and_non_windows_paths_and_comments(self):
        clean_cases = [
            ("zig/src/core/a.zig", 'const is_win = @import("builtin").os.tag == .windows;\nextern "c" fn setenv([*:0]const u8, [*:0]const u8, c_int) c_int;\n'),
            ("zig/src/core/b.zig", 'extern "c" fn _putenv_s([*:0]const u8, [*:0]const u8) c_int;\nextern "c" fn setenv([*:0]const u8, [*:0]const u8, c_int) c_int;\n'),
            ("zig/src/core/c.zig", 'extern "c" var _environ: [*:null]?[*:0]u8;\nextern "c" var environ: [*:null]?[*:0]u8;\n'),
            ("zig/src/core/d.zig", 'const is_win = @import("builtin").os.tag == .windows;\nextern "c" fn clock_gettime(c_int, *anyopaque) c_int;\n'),
            ("zig/src/core/e.zig", 'const p = if (@hasDecl(Perm, "fromMode")) Perm.fromMode(0o600) else Perm.default_file;\n'),
            ("zig/src/core/f.zig", 'const is_win = @import("builtin").os.tag == .windows;\nconst p = .fromMode(0o600);\n'),
            ("zig/src/platform/sys.zig", 'extern "c" fn setenv([*:0]const u8, [*:0]const u8, c_int) c_int;\n'),
            ("zig/src/metal/m.zig", 'const p = .fromMode(0o600);\n'),
            ("zig/src/hip_serve/h.zig", 'extern "c" fn mmap(?*anyopaque, usize, c_int, c_int, c_int, i64) ?*anyopaque;\n'),
            ("zig/src/core/comments.zig", '// extern "c" fn setenv(a: anytype) void;\n// .fromMode(0o600)\n'),
        ]
        for rel, src in clean_cases:
            with self.subTest(rel=rel):
                self.assertEqual(self._check(rel, src), [])

    def test_comment_mentioning_windows_does_not_bypass_guard(self):
        src = '// TODO: fix .windows later\nconst p = .fromMode(0o600);\n'
        found = self._check("zig/src/core/fake_guard.zig", src)
        self.assertEqual(len(found), 1)

    def test_preexisting_frommode_on_untouched_line_does_not_fail(self):
        body = 'const p = .fromMode(0o600);\nconst ok: u32 = 1;\n'
        found = self._check("zig/src/core/old.zig", body, added=[(2, "const ok: u32 = 1;")])
        self.assertEqual(found, [])


class Metal4CoopTensorGuardTests(unittest.TestCase):
    def _check(self, rel: str, text: str, added=None):
        adds = _adds(text) if added is None else added
        return pchk.check_changes({}, {rel: text}, {rel}, {rel: adds})

    def test_catches_auto_copy_init_variants_and_nested_templates(self):
        src = (
            "kernel void k() {\n"
            "    auto acc = op.template get_destination_cooperative_tensor<decltype(a), decltype(b), float>();\n"
            "    auto left = op.template get_left_input_cooperative_tensor<half, half, float>();\n"
            "    cooperative_tensor<half, dextents<int, 2>> expl;\n"
            "    auto c1 = acc;\n"
            "    const auto c2(left);\n"
            "    auto c3{expl};\n"
            "}\n"
        )
        found = self._check("zig/kernels/metal/test_nax.metal", src)
        self.assertEqual(len(found), 3, f"expected 3 findings, got {found}")
        self.assertTrue(all(lvl == "ERROR" for lvl, _ in found))
        self.assertIn(":5:", found[0][1])
        self.assertIn(":6:", found[1][1])
        self.assertIn(":7:", found[2][1])

    def test_catches_header_copy_init_and_allows_references_comments_and_direct_init(self):
        bad_h = "inline void f() {\n    auto acc = op.get_destination_cooperative_tensor<half, half, float>();\n    auto x = acc;\n}\n"
        self.assertEqual(len(self._check("zig/kernels/metal/helper.h", bad_h)), 1)
        clean = (
            "kernel void k() {\n"
            "    auto acc = op.get_destination_cooperative_tensor<half, half, float>();\n"
            "    auto& ref1 = acc;\n"
            "    auto &ref2 = acc;\n"
            "    auto val = acc.get_element(0);\n"
            "    float plain = 1.0f;\n"
            "    auto copy_plain = plain;\n"
            "    // auto commented = acc;\n"
            "    /* auto block_commented = acc; */\n"
            "}\n"
        )
        self.assertEqual(self._check("zig/kernels/metal/ok.metal", clean), [])


class TensorfoldCoreExportGuardTests(unittest.TestCase):
    BASE_ROOT = 'pub const ok_mod = @import("ok.zig");\npub const missing_mod = @import("missing.zig");\n'
    BASE_TF = 'pub const ok_mod = @import("core/ok.zig");\n'

    def _run(self, rel: str, text: str, tf_text=None, changes=None):
        current = {
            pchk.CORE_ROOT: self.BASE_ROOT,
            pchk.TENSORFOLD_ROOT: self.BASE_TF if tf_text is None else tf_text,
            rel: text,
        }
        ch = {rel} if changes is None else set(changes)
        return pchk.check_changes({}, current, ch, {rel: _adds(text)})

    def test_catches_missing_core_export_in_cli_server_aliases_and_tensorfold_removal(self):
        for rel in ("zig/src/cli/cmd.zig", "zig/src/server/route.zig"):
            src = 'const core = @import("core");\npub fn f() void { _ = core.missing_mod; }\n'
            found = self._run(rel, src)
            self.assertEqual(len(found), 1, f"{rel}: {found}")
            self.assertIn("core.missing_mod", found[0][1])
        alias_src = 'const c = @import("core");\npub fn f() void { _ = c.missing_mod; }\n'
        self.assertEqual(len(self._run("zig/src/cli/alias.zig", alias_src)), 1)
        inline_src = 'pub fn f() void { _ = @import("core").missing_mod; }\n'
        self.assertEqual(len(self._run("zig/src/server/inline.zig", inline_src)), 1)
        rm_src = 'const core = @import("core");\npub fn f() void { _ = core.ok_mod; }\n'
        rm_found = self._run("zig/src/cli/keep.zig", rm_src, tf_text="", changes={pchk.TENSORFOLD_ROOT})
        self.assertEqual(len(rm_found), 1)
        self.assertIn("core.ok_mod", rm_found[0][1])

    def test_allows_exported_hasdecl_guarded_tests_cuda_cli_and_comments(self):
        ok_src = 'const core = @import("core");\npub fn f() void { _ = core.ok_mod; }\n'
        self.assertEqual(self._run("zig/src/cli/ok.zig", ok_src), [])
        hasdecl_src = (
            'const core = @import("core");\n'
            'pub fn f() void {\n'
            '    if (@hasDecl(core, "missing_mod")) _ = core.missing_mod;\n'
            '}\n'
        )
        self.assertEqual(self._run("zig/src/cli/pull.zig", hasdecl_src), [])
        missing_src = 'const core = @import("core");\npub fn f() void { _ = core.missing_mod; }\n'
        self.assertEqual(self._run("zig/src/cli/foo_test.zig", missing_src), [])
        self.assertEqual(self._run("zig/src/cli/cuda_main.zig", missing_src), [])
        local_src = 'const core = .{ .missing_mod = 1 };\npub fn f() void { _ = core.missing_mod; }\n'
        self.assertEqual(self._run("zig/src/server/local.zig", local_src), [])
        comment_src = 'const core = @import("core");\n// _ = core.missing_mod;\n'
        self.assertEqual(self._run("zig/src/server/comment.zig", comment_src), [])


class CommonEnvCliGuardTests(unittest.TestCase):
    def _run(self, env_rel: str, env_text: str, cli_text: str, changes=None):
        current = {env_rel: env_text, pchk.SERVER_CLI: cli_text}
        ch = {env_rel} if changes is None else set(changes)
        return pchk.check_changes({}, current, ch, {env_rel: _adds(env_text)})

    def test_catches_common_env_missing_from_cli_including_nested_words_and_cli_removal(self):
        env_src = (
            "pub const rules = [_]Rule{\n"
            '    .{ .words = &.{ "a", "b" }, .name = "TF_NEW_COMMON", .scope = .common, .kind = .word },\n'
            "};\n"
        )
        cli_missing = 'pub const env = [_][]const u8{ "TF_OTHER" };\n'
        found = self._run("zig/src/platform/environment_safe_rules.zig", env_src, cli_missing)
        self.assertEqual(len(found), 1)
        self.assertIn("TF_NEW_COMMON", found[0][1])
        cli_commented = '// "TF_NEW_COMMON"\npub const env = [_][]const u8{ "TF_OTHER" };\n'
        self.assertEqual(len(self._run("zig/src/platform/environment_safe_rules.zig", env_src, cli_commented)), 1)
        rm_found = self._run("zig/src/platform/environment_safe_rules.zig", env_src, cli_missing, changes={pchk.SERVER_CLI})
        self.assertEqual(len(rm_found), 1)

    def test_allows_present_non_common_test_files_and_comments(self):
        env_src = 'pub const rules = [_]Rule{ .{ .name = "TF_NEW_COMMON", .scope = .common, .kind = .flag } };\n'
        cli_ok = 'pub const env = [_][]const u8{ "TF_NEW_COMMON" };\n'
        self.assertEqual(self._run("zig/src/platform/environment_safe_rules.zig", env_src, cli_ok), [])
        cuda_only = 'pub const rules = [_]Rule{ .{ .name = "TF_CUDA_ONLY", .scope = .cuda, .kind = .flag } };\n'
        self.assertEqual(self._run("zig/src/platform/environment_safe_rules.zig", cuda_only, cli_ok), [])
        self.assertEqual(self._run("zig/src/platform/environment_foo_test.zig", env_src, 'pub const env = .{};'), [])
        commented = '// .{ .name = "TF_COMMENTED", .scope = .common, .kind = .flag }\n'
        self.assertEqual(self._run("zig/src/platform/environment_safe_rules.zig", commented, 'pub const env = .{};'), [])


class IntegrationAndNonGitTests(unittest.TestCase):
    def _seed_tree(self, root: Path) -> None:
        (root / "zig/src/core").mkdir(parents=True)
        (root / "zig/src/cli").mkdir(parents=True)
        (root / "zig/src/server").mkdir(parents=True)
        (root / "zig/src/platform").mkdir(parents=True)
        (root / "zig/kernels/metal").mkdir(parents=True)
        (root / "zig/src/core/root.zig").write_text('pub const ok = 1;\npub const only_core = 2;\n', encoding="utf-8")
        (root / "zig/src/tensorfold.zig").write_text('pub const ok = 1;\n', encoding="utf-8")
        (root / "zig/src/server/cli.zig").write_text('pub const env = [_][]const u8{ "TF_OK_ENV" };\n', encoding="utf-8")
        (root / "zig/src/platform/environment_rules.zig").write_text(
            'pub const rules = [_]Rule{ .{ .name = "TF_OK_ENV", .scope = .common, .kind = .flag } };\n',
            encoding="utf-8",
        )

    def test_non_git_tarball_clean_and_planted_faults(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            self._seed_tree(root)
            self.assertEqual(pchk.main(["--root", str(root)]), 0)
            self.assertEqual(pchk.main(["--root", str(root), "--base", "origin/main"]), 0)
            bad_zig = root / "zig/src/core/bad_win.zig"
            bad_zig.write_text('const p = .fromMode(0o600);\n', encoding="utf-8")
            self.assertEqual(pchk.main(["--root", str(root), "--files", str(bad_zig)]), 1)
            (root / "zig/kernels/metal/bad.metal").write_text(
                "kernel void k() {\n    auto acc = op.get_destination_cooperative_tensor<half, half, float>();\n    auto x = acc;\n}\n",
                encoding="utf-8",
            )
            self.assertEqual(pchk.main(["--root", str(root)]), 1)

    def test_shallow_clone_falls_back_cleanly_and_full_repo_bogus_base_exits_two(self):
        with tempfile.TemporaryDirectory() as td:
            origin, shallow = Path(td) / "origin", Path(td) / "shallow"
            origin.mkdir()
            self._seed_tree(origin)
            _run_git(origin, "init", "-q", "-b", "main")
            _run_git(origin, "add", ".")
            _run_git(origin, "commit", "-q", "-m", "init")
            self.assertEqual(pchk.main(["--root", str(origin), "--base", "nonexistent-ref"]), 2)
            _run_git(Path(td), "clone", "-q", "--depth=1", f"file://{origin}", str(shallow))
            self.assertTrue((shallow / ".git/shallow").exists())
            self.assertEqual(pchk.main(["--root", str(shallow), "--base", "nonexistent-ref"]), 0)

    def test_pr_check_portability_issues_hook_catches_all_four_classes(self):
        current = {
            pchk.CORE_ROOT: 'pub const gap = 1;\n',
            pchk.TENSORFOLD_ROOT: "",
            pchk.SERVER_CLI: 'pub const env = [_][]const u8{};\n',
            "zig/src/core/w.zig": 'const p = .fromMode(0o600);\n',
            "zig/kernels/metal/m.metal": "kernel void k() {\n auto a = op.get_destination_cooperative_tensor<half, half, float>();\n auto b = a;\n}\n",
            "zig/src/cli/c.zig": 'const core = @import("core");\npub fn f() void { _ = core.gap; }\n',
            "zig/src/platform/environment_x.zig": 'pub const r = .{ .name = "TF_MISS", .scope = .common };\n',
        }
        changes = {"zig/src/core/w.zig", "zig/kernels/metal/m.metal", "zig/src/cli/c.zig", "zig/src/platform/environment_x.zig"}
        additions = {k: _adds(current[k]) for k in changes}
        found = pc.portability_issues({}, current, changes, additions)
        self.assertEqual(len(found), 4, f"expected 4 findings, got {found}")
        self.assertTrue(all(lvl == "ERROR" for lvl, _ in found))

    def test_live_repository_has_zero_false_positives(self):
        self.assertEqual(pchk.main(["--root", str(REPO_ROOT), "--all"]), 0)


if __name__ == "__main__":
    unittest.main()
