"""Appendable table lengths are derived; row schemas, local storage and quoted code remain explicit."""
import unittest

import lean_check
from lean_check_test import Text


class TableForms(unittest.TestCase):
    def findings(self, text, path="zig/src/table.zig"):
        return [f for f in lean_check.problems(Text(path, text)) if "table length" in f]

    def test_fixed_outer_counts(self):
        examples = (
            "const own_records = [own_count]Record{ .{}, .{} };",
            "pub const rows: [base_count + extra]Rule = .{};",
            "pub fn flags(comptime Flag: type, comptime produce: bool) [3]Flag { return .{}; }",
            "pub fn rows(\n    comptime Row: type,\n    comptime mode: bool,\n) [count]Row { return .{}; }",
            "pub fn rows(comptime Ctx: type, comptime Row: type) [count]Row { return .{}; }",
            "pub fn imports(b: *std.Build) [3]std.Build.Module.Import { return .{}; }",
            "fn modules(b: *std.Build) [count]*std.Build.Module { return .{}; }",
            "const kinds = [n_kinds]struct { mats: usize }{ .{ .mats = 1 } };",
            'const symbols = [5][2][:0]const u8{ .{ "a", "b" } };',
            'pub const fp4_symbols = [4][:0]const u8{ "a" };',
        )
        for example in examples:
            with self.subTest(example=example):
                self.assertEqual(len(self.findings(example)), 1)
                self.assertEqual(len(self.findings(example, "zig/build/table.zig")), 1)

    def test_derived_lengths_and_schemas(self):
        examples = (
            "const own_records = [_]Record{ .{} };",
            "pub const records: [rows.len]Record = rows;",
            'const symbols = [_][2][:0]const u8{ .{ "a", "b" } };',
            "fn imports(b: *std.Build) [names.len]std.Build.Module.Import { return .{}; }",
            "pub fn flags(comptime Flag: type, comptime p: bool) @TypeOf(Flags(Flag, p).all) {",
            "const vector = [3]f32{ 1, 2, 3 };",
            "fn refs3(r: [3]Ref, comptime T: type) [3]T { return .{}; }",
            "fn ptr(comptime T: type, p: u64) [*]T { return @ptrFromInt(p); }",
            "fn run() void {\n    const local = [2]Record{ a, b };\n}",
            "// const symbols = [5]Kind{};",
            'const text = "const symbols = [5]Kind{};";',
            "const text =\n    \\\\const symbols = [5]Kind{};\n;",
            "fn unrelated() void {}\npub fn flags(comptime F: type) @TypeOf(Rows(F).all) {}",
        )
        for example in examples:
            with self.subTest(example=example):
                self.assertEqual(self.findings(example), [])
        self.assertEqual(self.findings("const symbols = [5]Kind{};", "zig/tests/fixture.zig"), [])

    def test_line_numbers_and_one_finding_per_declaration(self):
        text = "// heading\n\npub const records = [2]Record{};\nconst symbols = [count][2][:0]const u8{};"
        self.assertEqual([f.split(":")[1] for f in self.findings(text)], ["3", "4"])


if __name__ == "__main__":
    unittest.main()
