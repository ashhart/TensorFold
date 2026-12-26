//! Qwen27 YaRN RoPE takes precise sine and cosine; plain and image-axis RoPE keep main's calls (#11479).
const std = @import("std");
const glue = @embedFile("kernels/metal/qwen27/glue.metal");
const qk_cache = @import("kernels/metal/qwen27/qk_cache.zig");
const rope_yarn = @import("src/core/rope_yarn.zig");

test {
    _ = rope_yarn;
}

const yarn_cos = "    const float cs = a.yarn_scale != 0.0f ? metal::precise::cos(angle) * a.yarn_scale : cos(angle);\n";
const yarn_sin = "    const float sn = a.yarn_scale != 0.0f ? metal::precise::sin(angle) * a.yarn_scale : sin(angle);\n";
const yarn_freq = "const float freq = a.yarn_scale != 0.0f ? a.yarn_freq[d] : pow(a.theta, -float(d) / float(pairs));";
const yarn_turn = "value = second ? value * cs + partner * sn : value * cs - partner * sn;";
const plain_turn = "value = second ? value * cos(angle) + partner * sin(angle) : value * cos(angle) - partner * sin(angle);";

/// One kernel's text, from its signature to the closing brace in column 0.
fn kernel(source: []const u8, name: []const u8) ![]const u8 {
    var buffer: [64]u8 = undefined;
    const head = try std.fmt.bufPrint(&buffer, "kernel void {s}(", .{name});
    if (std.mem.count(u8, source, head) != 1) return error.MissingKernel;
    const begin = std.mem.indexOf(u8, source, head).?;
    const end = std.mem.indexOfPos(u8, source, begin, "\n}\n") orelse return error.MissingKernel;
    return source[begin .. end + 3];
}

fn count(text: []const u8, needle: []const u8) usize {
    return std.mem.count(u8, text, needle);
}

/// q27_rope's contract: precise trig only on the YaRN arms, default trig on the plain arms, nothing else.
fn yarnContract(rope: []const u8) !void {
    if (count(rope, yarn_cos) != 1 or count(rope, yarn_sin) != 1) return error.YarnArms;
    if (count(rope, "precise::cos(") != 1 or count(rope, "precise::sin(") != 1) return error.PreciseOutsideYarn;
    if (count(rope, "cos(angle)") != 2 or count(rope, "sin(angle)") != 2) return error.ExtraTrig;
    for ([_][]const u8{ "fast::", "sincos(", "cospi(", "sinpi(" }) |call| if (count(rope, call) != 0) return error.ExtraTrig;
    if (count(rope, yarn_freq) != 1 or count(rope, yarn_turn) != 1) return error.RotationChanged;
}

/// Fused head-norm RoPE (plain and image-axis M-RoPE): main's default cosine and sine, no precise calls.
fn plainContract(text: []const u8) !void {
    if (count(text, plain_turn) != 1) return error.RotationChanged;
    for ([_][]const u8{ "precise::cos(", "precise::sin(", "fast::" }) |call| if (count(text, call) != 0) return error.PlainTrigChanged;
}

test "qwen27 yarn precise: q27_rope's YaRN arms call metal::precise cosine and sine, its plain arms main's" {
    try yarnContract(try kernel(glue, "q27_rope"));
    try std.testing.expectEqual(@as(usize, 1), count(glue, "metal::precise::cos("));
    try std.testing.expectEqual(@as(usize, 1), count(glue, "metal::precise::sin("));
    try std.testing.expectEqual(@as(usize, 0), count(glue, "fast::"));
}

test "qwen27 yarn precise: plain and image-axis fused RoPE kernels and their cache twins keep main's trig" {
    try plainContract(try kernel(glue, "q27_qk_norm_rope"));
    try plainContract(try kernel(comptime qk_cache.source(false), "q27_qk_cache_rope"));
    try plainContract(try kernel(comptime qk_cache.source(true), "q27_qk_cache_rope"));
}

test "qwen27 yarn precise: planted controls, main's fast YaRN arms and a precise plain arm, are refused" {
    const a = std.testing.allocator;
    const rope = try kernel(glue, "q27_rope");
    for ([_][2][]const u8{
        .{ "metal::precise::cos(angle) * a.yarn_scale", "cos(angle) * a.yarn_scale" },
        .{ "metal::precise::sin(angle) * a.yarn_scale", "sin(angle) * a.yarn_scale" },
        .{ "metal::precise::cos(angle) * a.yarn_scale", "metal::fast::cos(angle) * a.yarn_scale" },
    }) |swap| {
        const planted = try std.mem.replaceOwned(u8, a, rope, swap[0], swap[1]);
        defer a.free(planted);
        try std.testing.expectError(error.YarnArms, yarnContract(planted));
    }
    const precise_plain = try std.mem.replaceOwned(u8, a, rope, ": cos(angle);", ": metal::precise::cos(angle);");
    defer a.free(precise_plain);
    try std.testing.expectError(error.YarnArms, yarnContract(precise_plain));
    const fused = try kernel(glue, "q27_qk_norm_rope");
    const precise_fused = try std.mem.replaceOwned(u8, a, fused, "value * cos(angle) +", "value * metal::precise::cos(angle) +");
    defer a.free(precise_fused);
    try std.testing.expectError(error.RotationChanged, plainContract(precise_fused));
}

fn bf16(x: f32) u16 {
    const u: u32 = @bitCast(x);
    return @truncate((u + 0x7fff + ((u >> 16) & 1)) >> 16);
}

/// Within one BF16 step of the same sign, or both zero (the device test's bound).
fn oneStep(want: u16, got: u16) bool {
    if ((want & 0x7fff) == 0 and (got & 0x7fff) == 0) return true;
    return (want ^ got) < 0x8000 and @abs(@as(i32, want) - @as(i32, got)) <= 1;
}

/// Pairs (cosine and sine over 32 dims) beyond one BF16 step of FP64 at the rounded FP32 phase.
fn misses(table: anytype, position: i32, reduce: bool) usize {
    var n: usize = 0;
    const scale: f64 = table.scale;
    for (table.freq) |freq| {
        const phase = @as(f32, @floatFromInt(position)) * freq;
        const two_pi: f32 = 2 * std.math.pi;
        const turned = if (reduce) phase - @round(phase / two_pi) * two_pi else phase;
        const wide: f64 = phase;
        if (!oneStep(bf16(@floatCast(@cos(wide) * scale)), bf16(@cos(turned) * table.scale))) n += 1;
        if (!oneStep(bf16(@floatCast(@sin(wide) * scale)), bf16(@sin(turned) * table.scale))) n += 1;
    }
    return n;
}

test "qwen27 yarn precise: FP32 sine and cosine at the rounded phase stay one BF16 step from FP64 up to 1,048,575" {
    const half = rope_yarn.yarn(1e7, 2.0, 262144);
    const full = rope_yarn.yarn(1e7, 4.0, 262144);
    for ([_]i32{ 5, 900, 70000, 262144, 450000, 524287 }) |p| try std.testing.expectEqual(@as(usize, 0), misses(half, p, false));
    for ([_]i32{ 5, 900, 70000, 262144, 450000, 1048575 }) |p| try std.testing.expectEqual(@as(usize, 0), misses(full, p, false));
    try std.testing.expect(misses(half, 450000, true) > 0 and misses(full, 450000, true) > 0);
}
