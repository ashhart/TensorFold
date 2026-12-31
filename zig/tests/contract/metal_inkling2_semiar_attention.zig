//! Semi-AR BF16 context writes and split attention contracts.
const std = @import("std");
const mtl = @import("metal");
const c = @import("contract").spec;
const sa = @import("tensorfold").inkling2_semiar_host;
const k = sa.kernels;
const E = mtl.ComputeEncoder;
const V = sa.config.kv_width;
const Q = sa.config.query_width;
const W = sa.config.window_size;
const bf = c.toBf16;
const nan = std.math.nan(f32);

fn phase(p: anytype) u32 {
    return if (p.op == .attn_block) 1 else 0;
}

fn frontier(p: anytype) u32 {
    // Sixteen keys in split zero; the first context tile is wholly live.
    if (p.stress) switch (p.op) {
        .attn_part => return 248,
        .attn_block => return 240,
        else => {},
    };
    return 8;
}

pub fn prepare(p: anytype) !void {
    const ctx = p.op == .ctx_kv or p.op == .block_qkv;
    const end = frontier(p);
    const rows: usize = if (phase(p) == 0) 8 else 16;
    const norm = try p.buf(0, u16, 128, bf(1), .input);
    if (p.bad and ctx) norm[0] = bf(nan);
    const keys = try p.buf(1, u16, end * V, if (ctx) bf(1) else 0, .input);
    _ = keys;
    _ = try p.buf(2, u16, end * V, bf(1), .input);
    const q = try p.buf(3, u16, rows * Q, if (ctx) bf(1) else 0, .input);
    _ = try p.buf(4, u16, rows * V, 0, .input);
    const vb = try p.buf(5, u16, rows * V, bf(2), .input);
    if (p.bad and !ctx) vb[0] = bf(nan);
    const pos = try p.buf(6, u32, rows, 0, .input);
    for (pos, 0..) |*x, i| x.* = @intCast(i + @intFromBool(p.control and p.op == .block_qkv));
    if (p.op == .block_qkv) {
        _ = try p.buf(7, u16, q.len, 0xffff, .output);
        _ = try p.buf(8, u16, rows * V, 0xffff, .output);
        _ = try p.buf(9, u16, rows * V, 0xffff, .output);
        return;
    }
    _ = try p.buf(7, u8, 4 * W * V, 0x55, .output);
    if (p.op == .ctx_kv) return;
    const carry = try p.buf(9, u16, sa.storage.carryWords(), 0, .scratch);
    @memset(carry[16 * V ..][0 .. 8 * V], bf(4));
    const splits = rows * 32 * sa.storage.attn_chunks;
    _ = try p.buf(10, f32, splits, nan, .output);
    _ = try p.buf(11, f32, splits, nan, .output);
    _ = try p.buf(12, f32, splits * 128, nan, .output);
    _ = try p.buf(13, u16, rows * Q, 0xffff, .output);
}

pub fn run(p: anytype, e: E, a: *const k.Pipelines) void {
    const b = &p.refs;
    const end = frontier(p);
    const from: u32 = if (p.control) switch (p.op) {
        .attn_part, .attn_block => 4,
        else => 0,
    } else 0;
    const args = k.AttnArgs.forPass(phase(p), end, from, 0, false);
    if (p.stress and p.op == .attn_merge) {
        k.attnMerge(E, a, e, args.rows, b[10], b[11], b[12], b[13]);
        return;
    }
    if (p.op == .block_qkv) {
        k.blockQkv(E, a, e, 8, b[3], b[1], b[2], b[0], b[0], b[6], b[7], b[8], b[9]);
        return;
    }
    k.ctxKv(E, a, e, end, @intFromBool(p.control and p.op == .ctx_kv), 0, b[1], b[2], b[0], b[7]);
    if (p.op == .ctx_kv) return;
    if (p.op == .attn_block) {
        k.attnBlock(E, a, e, b[3], b[4], b[5], b[7], b[9], b[10], b[11], b[12], args);
    } else k.attnPart(E, a, e, b[3], b[4], b[5], b[7], b[10], b[11], b[12], args);
    const masses = if (p.control and p.op == .attn_merge) b[10] else b[11];
    k.attnMerge(E, a, e, args.rows, b[10], masses, b[12], b[13]);
}

fn rope(p: anytype, out: []const u16, width: usize) bool {
    for (out, 0..) |bits, i| {
        const d = i % 128;
        const angle = @as(f64, @floatFromInt(i / width)) * std.math.pow(f64, 10000, -@as(f64, @floatFromInt(d % 64)) / 64);
        const want = if (d < 64) @cos(angle) - @sin(angle) else @cos(angle) + @sin(angle);
        const got = c.fromBf16(bits);
        if (p.bad and d % 64 == 0) {
            if (!std.math.isNan(got)) return false;
        } else if (!(@abs(got - want) <= 0.004 * @abs(want) + 1e-6)) return false;
    }
    return true;
}

pub fn check(p: anytype) ?[]const u8 {
    if (p.op == .block_qkv or p.op == .ctx_kv) {
        const block = p.op == .block_qkv;
        if (block and !rope(p, p.data(7, u16, 8 * Q), Q)) return "query RoPE";
        const keys = p.data(if (block) 8 else 7, u16, 8 * V);
        if (!rope(p, keys, V)) return "key RoPE";
        const values = if (block) p.data(9, u16, 8 * V) else p.data(7, u16, 2 * W * V)[W * V ..][0 .. 8 * V];
        for (values) |v| if (v != bf(1)) return "value row";
        return null;
    }
    const pass = phase(p);
    const rows: usize = if (pass == 0) 8 else 16;
    const output = p.data(13, u16, rows * Q);
    for (0..rows) |row| {
        const live: usize = if (row < 8) 8 else 16;
        const count = live + 8;
        const sum = 2 * live + 8;
        const expected = bf(@as(f32, @floatFromInt(sum)) / @as(f32, @floatFromInt(count)));
        for (output[row * Q ..][0..Q], 0..) |v, i| {
            if (p.bad and i < 4 * 128 and i % 128 == 0) {
                if (!std.math.isNan(c.fromBf16(v))) return "lost nonfinite attention value";
            } else if (v != expected) return "context window or block mask";
        }
    }
    return null;
}
