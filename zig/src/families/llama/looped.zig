//! Nanbeige4.3-3B (`model_type` nanbeige) on the Llama forward: core's checkpoint contract, two passes, frozen rotary.
const std = @import("std");
const cfg = @import("config.zig");
const nb = @import("../../core/nanbeige43.zig");

/// Whether config.json names the looped family, which no other Llama reader takes.
pub fn named(gpa: std.mem.Allocator, bytes: []const u8) bool {
    const parsed = std.json.parseFromSlice(std.json.Value, gpa, bytes, .{}) catch return false;
    defer parsed.deinit();
    const root = cfg.object(parsed.value) catch return false;
    return cfg.isString(root.get("model_type"), "nanbeige");
}

/// The official two-pass config as the GB10 recipe admits it (core/nanbeige43.zig), qualified here to 8K.
pub fn parse(gpa: std.mem.Allocator, bytes: []const u8) !cfg.Config {
    try nb.admit(gpa, bytes);
    const parsed = try std.json.parseFromSlice(std.json.Value, gpa, bytes, .{});
    defer parsed.deinit();
    const root = try cfg.object(parsed.value);
    var c: cfg.Config = .{
        .hidden = nb.hidden,
        .intermediate = nb.intermediate,
        .layers = nb.physical_layers,
        .heads = nb.heads,
        .kv_heads = nb.kv_heads,
        .vocab = nb.vocab,
        .eps = nb.eps,
        .theta = nb.theta,
        .context = nb.context_limit,
        .loops = nb.passes,
        .row_prompts = true,
        .inv_table = &nb.inv_freq,
    };
    try cfg.eosIds(root.get("eos_token_id") orelse return error.BadLlamaEos, &c);
    if (c.eos_count == 0) return error.BadLlamaEos;
    return c;
}

const fixture = @embedFile("../nanbeige43/config_fixture.json");

test "looped: the official config is Nanbeige4.3-3B's row, two passes of 22 layers, prompts on the row kernels" {
    const gpa = std.testing.allocator;
    try std.testing.expect(named(gpa, fixture));
    const c = try parse(gpa, fixture);
    const q = try c.qualification();
    try std.testing.expectEqualStrings("Nanbeige4.3-3B", q.name);
    try std.testing.expect(q.role == .served and !q.drafted and q.row_prompts);
    try std.testing.expectEqual(@as(usize, 44), c.slots());
    try std.testing.expectEqual(@as(usize, 6), c.group());
    try std.testing.expectEqual(@as(usize, 8192), c.context);
    try std.testing.expectEqualSlices(u32, &.{166101}, c.eos[0..c.eos_count]);
    // the geometry the row kernels and decode attention take (config.zig's parse checks the same for a llama)
    try std.testing.expect(c.hidden % 256 == 0 and c.intermediate % 256 == 0 and c.queryWidth() % 256 == 0);
    try std.testing.expect(c.group() <= cfg.max_group and c.slots() <= cfg.max_layers);
}

test "looped: the rotary table is the author's FP32 words, 13 of which the f64 formula rounds the other way" {
    const c = try parse(std.testing.allocator, fixture);
    var got: [cfg.head_dim / 2]f32 = undefined;
    c.inverseFrequencies(&got);
    try std.testing.expectEqualSlices(f32, &nb.inv_freq, &got);
    var formula = c;
    formula.inv_table = null;
    var f64s: [cfg.head_dim / 2]f32 = undefined;
    formula.inverseFrequencies(&f64s);
    var differ: usize = 0;
    for (got, f64s) |a, b| differ += @intFromBool(a != b);
    try std.testing.expectEqual(@as(usize, 13), differ);
}

test "looped: other loop settings and formats are refused by core's contract, a llama stays a one-pass llama" {
    const gpa = std.testing.allocator;
    const cases = .{
        .{ "\"num_loops\": 2", "\"num_loops\": 3", error.UnsupportedNanbeigeConfig },
        .{ "\"skip_loop_final_norm\": false", "\"skip_loop_final_norm\": true", error.UnsupportedNanbeigeConfig },
        .{ "\"num_attention_heads\": 48", "\"num_attention_heads\": 32", error.UnsupportedNanbeigeConfig },
        .{ "\"bfloat16\"", "\"float16\"", error.NanbeigeRequiresBf16 },
    };
    inline for (cases) |k| {
        const bytes = try std.mem.replaceOwned(u8, gpa, fixture, k[0], k[1]);
        defer gpa.free(bytes);
        try std.testing.expect(!std.mem.eql(u8, bytes, fixture));
        try std.testing.expectError(k[2], parse(gpa, bytes));
    }
    const llama = try cfg.parse(gpa, @embedFile("fixtures/config.json"));
    try std.testing.expect(!named(gpa, @embedFile("fixtures/config.json")));
    try std.testing.expectEqual(@as(usize, 1), llama.loops);
    try std.testing.expectEqual(llama.layers, llama.slots());
    try std.testing.expect(!llama.row_prompts and llama.inv_table == null);
}

/// On a full prompt window, reuse each activation for two columns of K, V and down only.
pub fn pairedProjection(k: usize, n: usize) bool {
    return (k == 3072 and n == 1024) or (k == 10752 and n == 3072);
}

test "looped prompt pairs only K, V and down" {
    try std.testing.expect(pairedProjection(3072, 1024));
    try std.testing.expect(pairedProjection(10752, 3072));
    try std.testing.expect(!pairedProjection(3072, 6144));
    try std.testing.expect(!pairedProjection(6144, 3072));
    try std.testing.expect(!pairedProjection(3072, 10752));
    try std.testing.expect(!pairedProjection(3072, 166144));
}
