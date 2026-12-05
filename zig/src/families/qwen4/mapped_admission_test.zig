//! Real admission/layout checks use a conditional Ultra geometry and rounded pack sizes, without device allocation.
const std = @import("std");
const t = std.testing;
const cfg = @import("config.zig");
const fit = @import("mapped_admission.zig");
const admission = @import("native_admission.zig");
const draw = @import("metal_draw.zig");
const layout = @import("state_layout.zig");
const GiB = @as(u64, 1) << 30;
const mapped: u64 = @intFromFloat(@as(f64, 35.76) * 0x1p30);
const weights: fit.Weights = .{ .fixed = @as(u64, @intFromFloat(@as(f64, 26.92) * 0x1p30)) - 248320 * 2048 * 2 + 40 * 3 * 257 * 40, .tfp6 = true };

pub fn ultra() !cfg.Config {
    var p: cfg.Problem = .{};
    var c = try cfg.parse(t.allocator, @embedFile("fixtures/native-dense.json"), &p);
    c.hidden = 2048;
    c.vocab = 248320;
    c.layers = 40;
    c.intermediate = 512;
    c.experts = 256;
    c.top_k = 8;
    c.context = 262144;
    c.streams = 4;
    c.lowrank = 256;
    c.heads = 16;
    c.kv_heads = 2;
    c.head_dim = 256;
    c.key_heads = 16;
    c.value_heads = 32;
    c.key_dim = 128;
    c.value_dim = 128;
    c.index_heads = 4;
    c.index_dim = 128;
    c.index_budget = 2048;
    c.index_ratio = 4;
    c.rotary = 64;
    c.ple_dim = 2048;
    c.ple_conv = 4;
    c.ngram = 3;
    c.ple = @splat(false);
    c.ple[1] = true;
    c.ple_count = 1;
    for (c.kinds[0..40], 0..) |*kind, i| kind.* = if (i % 4 == 3) .indexed_attention else .linear_attention;
    return c;
}
fn request(ram: u64) fit.Request {
    const room = ram * 3 / 4 - 2 * GiB;
    return .{ .physical = .{ .ram = ram }, .room = room, .cache = @min(8 * GiB, room / 10) };
}
fn options(r: fit.Request) admission.Options {
    return .{ .capacity = 262144, .streams = 8, .budget = r.room };
}
fn held(c: *const cfg.Config, s: fit.Selection) !u64 {
    return s.plan.device + s.cache + try draw.drawBytes(c.vocab, s.plan.rows, s.options.streams);
}
fn expectReserve(c: *const cfg.Config, s: fit.Selection, r: fit.Request) !void {
    try t.expect(try held(c, s) <= r.physical.ram - r.physical.margin - fit.reserve(mapped));
    try t.expectEqual(try (try layout.Layout.of(c, s.options.capacity)).deviceBytes(16), s.plan.state);
    try t.expectEqual(@as(usize, 16), s.options.window);
    try t.expectEqual(try weights.atRows(s.plan.rows), s.plan.weights);
}
fn smaller64(c: *const cfg.Config) !void {
    var p: cfg.Problem = .{};
    const r = request(64 * GiB);
    const old = try fit.legacy(c, weights, options(r), r, &p);
    const s = try fit.select(c, .metal, weights, options(r), r, mapped, &p);
    try t.expect(try held(c, old) > fit.room(r, mapped));
    try t.expect(s.options.streams < old.options.streams);
    try t.expectEqual(old.options.capacity, s.options.capacity);
    try t.expectEqual(old.cache, s.cache);
    try t.expect(s.reduced);
    try expectReserve(c, s, r);
}
test "Qwen4 mapped admission: 64 GiB leaves the lexical reserve by reducing automatic lanes first" {
    var c = try ultra();
    defer c.deinit();
    try smaller64(&c);
}
test "Qwen4 mapped admission: explicit settings remain fixed while the automatic companion reserves RAM" {
    var c = try ultra();
    defer c.deinit();
    var p: cfg.Problem = .{};
    var r = request(64 * GiB);
    r.parallel_fixed = true;
    r.context_fixed = true;
    r.cache_fixed = true;
    var o = options(r);
    o.streams = 2;
    const old = try fit.legacy(&c, weights, o, r, &p);
    const s = try fit.select(&c, .metal, weights, o, r, mapped, &p);
    try t.expectEqualDeep(old.plan, s.plan);
    try t.expectEqualDeep(old.values(), s.values());
    try t.expect(s.reserve_unmet);
    o.streams = 8;
    try t.expectError(error.Qwen4PathDoesNotFit, fit.select(&c, .metal, weights, o, r, mapped, &p));
    try smaller64(&c);
}
test "Qwen4 mapped admission: 256 GiB is unchanged while the 64 GiB companion reserves RAM" {
    var c = try ultra();
    defer c.deinit();
    var p: cfg.Problem = .{};
    for ([_]u64{ 96, 128, 256, 512 }) |ram| {
        const r = request(ram * GiB);
        const o = options(r);
        try t.expectEqualDeep(try fit.legacy(&c, weights, o, r, &p), try fit.select(&c, .metal, weights, o, r, mapped, &p));
    }
    try smaller64(&c);
}
test "Qwen4 mapped admission: retention shrinks before automatic context and fixed lanes stay fixed" {
    var c = try ultra();
    defer c.deinit();
    var p: cfg.Problem = .{};
    var r = request(64 * GiB);
    r.parallel_fixed = true;
    var o = options(r);
    o.streams = 1;
    const old = try fit.legacy(&c, weights, o, r, &p);
    r.physical.ram = try held(&c, old) - r.cache / 2 + r.physical.margin + fit.reserve(mapped);
    const s = try fit.select(&c, .metal, weights, o, r, mapped, &p);
    try t.expectEqual(o.capacity, s.options.capacity);
    try t.expectEqual(o.streams, s.options.streams);
    try t.expect(s.cache < r.cache and s.cache > 0);
    try expectReserve(&c, s, r);
}
test "Qwen4 mapped admission: context changes last and uses the largest fitting capacity" {
    var c = try ultra();
    c.context = 1048576;
    defer c.deinit();
    var p: cfg.Problem = .{};
    const r = request(64 * GiB);
    var o = options(r);
    o.capacity = c.context;
    const s = try fit.select(&c, .metal, weights, o, r, mapped, &p);
    try t.expectEqual(@as(usize, 1), s.options.streams);
    try t.expectEqual(@as(u64, 0), s.cache);
    try t.expect(s.options.capacity < c.context);
    try expectReserve(&c, s, r);
    var next = s.options;
    next.capacity += 1;
    try t.expectError(error.Qwen4PathDoesNotFit, admission.Plan.make(&c, .metal, s.plan.weights, next, &p));
    var fixed = r;
    fixed.context_fixed = true; // Includes an explicit --context 0, which resolves to the trained context.
    try t.expectError(error.Qwen4PathDoesNotFit, fit.select(&c, .metal, weights, o, fixed, mapped, &p));
}
test "Qwen4 mapped admission: fixed retention and context survive pressure without a new refusal" {
    var c = try ultra();
    defer c.deinit();
    var p: cfg.Problem = .{};
    var r = request(64 * GiB);
    r.context_fixed = true;
    r.cache_fixed = true;
    r.physical.ram = 32 * GiB;
    const o = options(r);
    const s = try fit.select(&c, .metal, weights, o, r, mapped, &p);
    const old = try fit.legacy(&c, weights, o, r, &p);
    try t.expectEqualDeep(old.plan, s.plan);
    try t.expectEqualDeep(old.values(), s.values());
    try t.expect(s.reserve_unmet);
}
test "Qwen4 mapped admission: absent tables unknown RAM and CUDA retain their original plans" {
    var c = try ultra();
    defer c.deinit();
    var p: cfg.Problem = .{};
    var r = request(64 * GiB);
    const o = options(r);
    const old = try fit.legacy(&c, weights, o, r, &p);
    try t.expectEqualDeep(old, try fit.select(&c, .metal, weights, o, r, 0, &p));
    r.physical.ram = 0;
    try t.expectEqualDeep(old, try fit.select(&c, .metal, weights, o, r, mapped, &p));
    r = request(256 * GiB);
    const cu = try fit.select(&c, .cuda, weights, options(r), r, mapped, &p);
    try t.expectEqualDeep(try admission.Plan.make(&c, .cuda, try weights.atRows(128), options(r), &p), cu.plan);
    try t.expect(!cu.reduced);
    try t.expectEqual(@as(u64, 0), fit.reserve(0));
    try t.expectEqual(4 * GiB, fit.reserve(4 * GiB));
    try t.expectEqual(8 * GiB, fit.reserve(10 * GiB));
    try t.expectEqual(@as(u64, std.math.maxInt(u64) - std.math.maxInt(u64) / 3), fit.reserve(std.math.maxInt(u64)));
}
