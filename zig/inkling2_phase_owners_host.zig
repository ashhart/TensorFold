//! Phase-table ABI extensions retain the pinned legacy shader text after exact, counted substitutions.
const std = @import("std");
pub const Kind = enum { dspark, dflash };
const Rule = struct { from: []const u8, to: []const u8 = "", count: usize = 1 };
const abi = Rule{ .from = ", const device float* phase_words [[buffer(29)]], constant uint& phase_exact [[buffer(30)]]", .count = 2 };
const dflash = [_]Rule{
    abi,
    .{ .from = ", const device float* phase_words, uint phase_exact" },
    .{ .from = ", phase_words, phase_exact", .count = 3 },
    .{ .from = "    const ulong phase_at = ulong(pos) * 128ul + 2ul * i;\n" },
    .{ .from = "phase_exact ? 0.f : " },
    .{ .from = "phase_exact ? phase_words[phase_at] : precise::cos(angle)", .to = "precise::cos(angle)" },
    .{ .from = "phase_exact ? phase_words[phase_at + 1ul] : precise::sin(angle)", .to = "precise::sin(angle)" },
};
const dspark = [_]Rule{
    abi,
    .{ .from = "  const ulong phase_at = ulong(a.base[s] + row) * 128ul + 2ul * (d % 64u);\n" },
    .{ .from = "  const ulong phase_at = ulong(position) * 128ul + 2ul * (d % 64u);\n" },
    .{ .from = "  const float angle = phase_exact ? 0.0f : dspark_rope_angle(d, a.base[s] + row);\n  const float cs = phase_exact ? phase_words[phase_at] : cos(angle);\n  const float sn = phase_exact ? phase_words[phase_at + 1ul] : sin(angle);", .to = "  const float angle = dspark_rope_angle(d, a.base[s] + row), cs = cos(angle), sn = sin(angle);" },
    .{ .from = "  const float angle = phase_exact ? 0.0f : dspark_rope_angle(d, position);\n  const float cs = phase_exact ? phase_words[phase_at] : cos(angle);\n  const float sn = phase_exact ? phase_words[phase_at + 1ul] : sin(angle);", .to = "  const float angle = dspark_rope_angle(d, position), cs = cos(angle), sn = sin(angle);" },
};
pub fn equal(source: []const u8, kind: Kind, bytes: usize, expected: []const u8) !void {
    const a = std.testing.allocator;
    var legacy = try a.dupe(u8, source);
    defer a.free(legacy);
    const rules: []const Rule = switch (kind) {
        .dspark => &dspark,
        .dflash => &dflash,
    };
    for (rules) |rule| {
        if (std.mem.count(u8, legacy, rule.from) != rule.count) return error.UnexpectedPhaseSource;
        const next = try std.mem.replaceOwned(u8, a, legacy, rule.from, rule.to);
        a.free(legacy);
        legacy = next;
    }
    if (std.mem.indexOf(u8, legacy, "phase_exact") != null or std.mem.indexOf(u8, legacy, "phase_words") != null) return error.UnexpectedPhaseSource;
    var hash: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(legacy, &hash, .{});
    if (legacy.len != bytes or !std.mem.eql(u8, expected, &std.fmt.bytesToHex(hash, .lower))) return error.LegacySourceMismatch;
}
