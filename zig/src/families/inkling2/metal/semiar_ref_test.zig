//! Host references of the Semi-AR token injector and conv carry: FP64, and the BF16 arithmetic the kernels round to.
const std = @import("std");
const t = std.testing;
const bf = @import("core").bf16_round;
const c = @import("../semiar_config.zig");

/// The token injector in FP64: row `row` of a block blends the masked and token embeddings through two tanh gates.
pub fn tokenInjectF64(
    masked: []const f64,
    token: []const f64,
    projected: []const f64,
    token_gate: []const f64,
    mask_gate: []const f64,
    row: usize,
    skip_slot0: bool,
    out: []f64,
) void {
    std.debug.assert(masked.len == out.len and token.len == out.len and projected.len == out.len);
    std.debug.assert(token_gate.len == out.len and mask_gate.len == out.len);
    if (row >= c.block_size) {
        @memcpy(out, masked);
        return;
    }
    if (skip_slot0 and row == 0) {
        @memcpy(out, token);
        return;
    }
    for (out, masked, token, projected, token_gate, mask_gate) |*o, m, k, p, tg, mg| {
        o.* = (1.0 - std.math.tanh(mg)) * m + std.math.tanh(tg) * (k + p);
    }
}

/// The token injector as the kernel computes it: the gates and the sum in FP32, the output rounded once to BF16.
pub fn tokenInjectBf16(
    masked: []const u16,
    token: []const u16,
    projected: []const u16,
    token_gate: []const u16,
    mask_gate: []const u16,
    row: usize,
    skip_slot0: bool,
    out: []u16,
) void {
    std.debug.assert(masked.len == out.len and token.len == out.len and projected.len == out.len);
    std.debug.assert(token_gate.len == out.len and mask_gate.len == out.len);
    if (row >= c.block_size) {
        @memcpy(out, masked);
        return;
    }
    if (skip_slot0 and row == 0) {
        @memcpy(out, token);
        return;
    }
    for (out, masked, token, projected, token_gate, mask_gate) |*o, m, k, p, tg, mg| {
        const gate = std.math.tanh(bf.value(tg));
        const mask = std.math.tanh(bf.value(mg));
        const added = bf.value(k) + bf.value(p);
        o.* = bf.bits(@mulAdd(f32, 1.0 - mask, bf.value(m), gate * added));
    }
}

/// The conv carry in FP64: a two-tap causal conv per group whose first row reads the block before, saving row seven.
pub fn convCarryF64(
    z: []const f64,
    first: []const f64,
    second: []const f64,
    base: []const f64,
    carry_in: ?[]const f64,
    carry_out: ?[]f64,
    width: usize,
    group: usize,
    rows: usize,
    out: []f64,
) void {
    const groups = width / group;
    for (0..rows) |row| {
        if (row == c.block_size - 1) if (carry_out) |dst| @memcpy(dst[0..width], z[row * width ..][0..width]);
        for (0..width) |ch| {
            const g = ch / group;
            var y = (base[ch] + first[row * groups + g]) * z[row * width + ch];
            if (row > 0) {
                y += (base[width + ch] + second[row * groups + g]) * z[(row - 1) * width + ch];
            } else if (carry_in) |src| {
                y += (base[width + ch] + second[row * groups + g]) * src[ch];
            }
            out[row * width + ch] = y;
        }
    }
}

test "Semi-AR reference: the token injector passes the later rows and a bypassed slot zero through, and gates the rest" {
    const masked = [_]f64{ 2, 2, 2, 2 };
    const token = [_]f64{ 3, 3, 3, 3 };
    const projected = [_]f64{ 1, 1, 1, 1 };
    const shut = [_]f64{ 0, 0, 0, 0 };
    const open = [_]f64{ 8, 8, 8, 8 };
    const closed = [_]f64{ -8, -8, -8, -8 };
    var out: [4]f64 = undefined;
    tokenInjectF64(&masked, &token, &projected, &open, &open, 0, false, &out);
    for (out) |o| try t.expectApproxEqAbs(@as(f64, 4), o, 1e-6);
    tokenInjectF64(&masked, &token, &projected, &closed, &closed, 0, false, &out);
    for (out) |o| try t.expectApproxEqAbs(@as(f64, 0), o, 1e-6);
    tokenInjectF64(&masked, &token, &projected, &open, &shut, 0, false, &out);
    for (out) |o| try t.expectApproxEqAbs(@as(f64, 6), o, 1e-6);
    tokenInjectF64(&masked, &token, &projected, &shut, &shut, 7, false, &out);
    try t.expectEqualSlices(f64, &masked, &out);
    tokenInjectF64(&masked, &token, &projected, &open, &open, 0, true, &out);
    try t.expectEqualSlices(f64, &token, &out);
    tokenInjectF64(&masked, &token, &projected, &open, &open, 8, false, &out);
    try t.expectEqualSlices(f64, &masked, &out);
}

test "Semi-AR reference: the token injector's BF16 arithmetic rounds once, to the word the FP64 reference rounds to" {
    const n = c.hidden;
    var masked: [n]u16 = undefined;
    var token: [n]u16 = undefined;
    var projected: [n]u16 = undefined;
    var token_gate: [n]u16 = undefined;
    var mask_gate: [n]u16 = undefined;
    var wide: [5][n]f64 = undefined;
    for (0..n) |i| {
        const a: f32 = @floatFromInt(@as(i32, @intCast(i % 97)) - 48);
        const b: f32 = @floatFromInt(@as(i32, @intCast((i * 13 + 7) % 89)) - 44);
        masked[i] = bf.bits(a * 0.0625);
        token[i] = bf.bits(b * 0.05);
        projected[i] = bf.bits((a - b) * 0.025);
        token_gate[i] = bf.bits(a * 0.03);
        mask_gate[i] = bf.bits(b * 0.02);
        for ([5][]u16{ &masked, &token, &projected, &token_gate, &mask_gate }, 0..) |words, k| wide[k][i] = bf.value(words[i]);
    }
    var out: [n]u16 = undefined;
    var wide_out: [n]f64 = undefined;
    var zero: [n]u16 = @splat(0);
    tokenInjectBf16(&masked, &token, &projected, &zero, &zero, 3, true, &out);
    try t.expectEqualSlices(u16, &masked, &out);
    tokenInjectBf16(&masked, &token, &projected, &token_gate, &mask_gate, 8, false, &out);
    try t.expectEqualSlices(u16, &masked, &out);
    tokenInjectBf16(&masked, &token, &projected, &token_gate, &mask_gate, 0, false, &out);
    tokenInjectF64(&wide[0], &wide[1], &wide[2], &wide[3], &wide[4], 0, false, &wide_out);
    var changed: usize = 0;
    for (out, wide_out, masked) |got, want, m| {
        try t.expectEqual(bf.bits(@floatCast(want)), got);
        changed += @intFromBool(got != m);
    }
    try t.expect(changed > n / 2);
}

test "Semi-AR reference: a conv carry across two passes equals one continuous conv, and saves row seven unread at row zero" {
    const width: usize = 8;
    const group: usize = 4;
    const base0 = [_]f64{ 0.7, 0.8, 0.9, 1.0, 0.6, 1.1, 0.5, 0.95 };
    const base1 = [_]f64{ 0.3, -0.2, 0.4, 0.1, -0.15, 0.25, 0.05, -0.3 };
    var base: [2 * width]f64 = undefined;
    @memcpy(base[0..width], &base0);
    @memcpy(base[width..], &base1);
    var z: [24 * width]f64 = undefined;
    var first: [24 * 2]f64 = undefined;
    var second: [24 * 2]f64 = undefined;
    for (&z, 0..) |*v, i| v.* = @as(f64, @floatFromInt(@as(i32, @intCast(i % 13)) - 6)) * 0.25;
    for (&first, 0..) |*v, i| v.* = @as(f64, @floatFromInt(@as(i32, @intCast(i % 5)) - 2)) * 0.05;
    for (&second, 0..) |*v, i| v.* = @as(f64, @floatFromInt(@as(i32, @intCast(i % 7)) - 3)) * 0.04;
    var whole: [24 * width]f64 = undefined;
    convCarryF64(&z, &first, &second, &base, null, null, width, group, 24, &whole);
    var carry: [width]f64 = undefined;
    var first_pass: [16 * width]f64 = undefined;
    var second_pass: [16 * width]f64 = undefined;
    convCarryF64(z[0 .. 16 * width], first[0..32], second[0..32], &base, null, &carry, width, group, 16, &first_pass);
    try t.expectEqualSlices(f64, z[7 * width ..][0..width], &carry);
    try t.expectEqualSlices(f64, whole[0 .. 16 * width], &first_pass);
    convCarryF64(z[8 * width ..], first[16..], second[16..], &base, &carry, null, width, group, 16, &second_pass);
    try t.expectEqualSlices(f64, whole[8 * width ..], &second_pass);
    // Without a carry the first row has one tap only, and nothing is written where no carry is asked for.
    var bare: [width]f64 = undefined;
    convCarryF64(z[0..width], first[0..2], second[0..2], &base, null, null, width, group, 1, &bare);
    for (0..width) |ch| try t.expectEqual((base[ch] + first[ch / group]) * z[ch], bare[ch]);
}
