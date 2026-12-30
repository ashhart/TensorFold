//! Fused QK norm + RoPE + verbatim BF16 KV write launches inside Muse Glimmer decode/verify attention.

const std = @import("std");
const Launcher = @import("../launches.zig").Launcher;
const Module = @import("../module.zig").Module;
const Function = @import("../module.zig").Function;
const util = @import("util.zig");
const mg = @import("mg_attention.zig");
const S = util.S;
const Args = util.Args;
const Error = util.Error;
const dim = util.dim;
const invalid = util.invalid;

/// attention_abi.hpp's QkParams: raw K, V, optional RoPE inv_freq, qk_scale and eps.
pub const QkParams = extern struct {
    k: u64,
    v: u64,
    inv: u64 = 0,
    qk_scale: f32,
    eps: f32,
};

comptime {
    std.debug.assert(@sizeOf(QkParams) == 32);
    std.debug.assert(@offsetOf(QkParams, "inv") == 16 and @offsetOf(QkParams, "qk_scale") == 24 and @offsetOf(QkParams, "eps") == 28);
}

/// Fused QK+attention entry points for verbatim BF16 cache (loaded as part of mg_attention.Kernels).
pub const QkKernels = struct {
    decode: Function,
    decode_max: Function,
    verify: Function,
    verify_8w: Function,
    verify_max: Function,
    verify_max_8w: Function,

    pub fn load(m: Module) Error!QkKernels {
        return .{
            .decode = try m.function("tf_mg_attn_decode_bf16_qk"),
            .decode_max = try m.function("tf_mg_attn_decode_max_bf16_qk"),
            .verify = try m.function("tf_mg_attn_verify_bf16_qk"),
            .verify_8w = try m.function("tf_mg_attn_verify_bf16_8w_qk"),
            .verify_max = try m.function("tf_mg_attn_verify_max_bf16_qk"),
            .verify_max_8w = try m.function("tf_mg_attn_verify_max_bf16_8w_qk"),
        };
    }
};

fn aligned(p: u64, by: u64) bool {
    return p != 0 and p % by == 0;
}

fn qkOk(qk: QkParams) bool {
    return aligned(qk.k, 16) and aligned(qk.v, 16) and (qk.inv == 0 or aligned(qk.inv, 4));
}

fn decodeQkOk(pool: mg.Pool, r: mg.Rows, qk: QkParams) bool {
    return qkOk(qk) and mg.decodeOk(pool, r, 1);
}

fn verifyForQkOk(served: bool, max_group: u32) bool {
    return served and max_group > 0 and max_group <= mg.group_rows;
}

fn verifyQkOk(pool: mg.Pool, r: mg.Rows, qk: QkParams, groups: u64, group_count: u32, supers: u32) bool {
    return qkOk(qk) and mg.decodeOk(pool, r, mg.group_rows) and aligned(groups, 8) and
        group_count != 0 and group_count <= r.rows and group_count <= 65535 and
        supers != 0 and supers <= std.math.maxInt(c_int);
}

/// Fused QK+KV+multi-chunk BF16 decode partials (distinct sequences per row); followed by `mergeFast`.
pub fn decodeQk(l: *const Launcher, pool: mg.Pool, r: mg.Rows, qk: QkParams, scale: f32, s: S) Error!void {
    if (!l.mg_attention.served) return invalid("mg_attention decode_qk");
    try decodeQkWith(l, l.mg_attention.qk.decode, pool, r, qk, scale, s);
}

/// `decodeQk` on another kernel of the same ABI (the contract's planted controls).
pub fn decodeQkWith(l: *const Launcher, f: Function, pool: mg.Pool, r: mg.Rows, qk: QkParams, scale: f32, s: S) Error!void {
    if (!decodeQkOk(pool, r, qk)) return invalid("mg_attention decode_qk");
    const dargs = mg.decodeArgs(pool, r, 0, scale);
    const grid = dim(util.cdiv(r.max_chunks, 4), mg.kv_heads, r.rows);
    const block = dim(128, 1, 1);
    if (r.max_chunks > 1) {
        var amax: Args = .{};
        try amax.add(dargs);
        try amax.add(qk);
        try l.go(l.mg_attention.qk.decode_max, grid, block, 0, s, &amax);
        try mg.launchPrefixMax(l, dargs, r.rows, s);
    }
    var a: Args = .{};
    try a.add(dargs);
    try a.add(qk);
    try l.go(f, grid, block, 0, s, &a);
}

/// Fused QK+KV+multi-chunk BF16 verify partials (8/16 waves, distinct sequences per group); followed by `mergeFast`.
pub fn verifyForQk(l: *const Launcher, pool: mg.Pool, r: mg.Rows, qk: QkParams, groups: u64, group_count: u32, supers: u32, max_group: u32, scale: f32, s: S) Error!void {
    if (!verifyForQkOk(l.mg_attention.served, max_group)) return invalid("mg_attention verify_qk");
    const k = l.mg_attention.qk;
    const f, const blk: u32 = if (max_group <= 8 and supers <= 2) .{ k.verify_8w, 256 } else .{ k.verify, 512 };
    try verifyQkWith(l, f, blk, pool, r, qk, groups, group_count, supers, scale, s);
}

/// `verifyForQk` on another kernel of the same ABI and wave block (256 or 512 threads).
pub fn verifyQkWith(l: *const Launcher, f: Function, blk: u32, pool: mg.Pool, r: mg.Rows, qk: QkParams, groups: u64, group_count: u32, supers: u32, scale: f32, s: S) Error!void {
    if (!verifyQkOk(pool, r, qk, groups, group_count, supers))
        return invalid("mg_attention verify_qk");
    const dargs = mg.decodeArgs(pool, r, groups, scale);
    const grid = dim(supers, mg.kv_heads, group_count);
    const block = dim(blk, 1, 1);
    if (r.max_chunks > 1) {
        const k = l.mg_attention.qk;
        const max_fn = if (blk == 256) k.verify_max_8w else k.verify_max;
        var amax: Args = .{};
        try amax.add(dargs);
        try amax.add(qk);
        try l.go(max_fn, grid, block, 0, s, &amax);
        try mg.launchPrefixMax(l, dargs, r.rows, s);
    }
    var a: Args = .{};
    try a.add(dargs);
    try a.add(qk);
    try l.go(f, grid, block, 0, s, &a);
}

test "mg attention QkParams ABI and launcher validation" {
    try std.testing.expectEqual(@as(usize, 32), @sizeOf(QkParams));
    try std.testing.expectEqual(@as(usize, 16), @offsetOf(QkParams, "inv"));
    try std.testing.expectEqual(@as(usize, 24), @offsetOf(QkParams, "qk_scale"));
    try std.testing.expectEqual(@as(usize, 28), @offsetOf(QkParams, "eps"));
    const pool: mg.Pool = .{ .k = 256, .v = 512, .count = 4 };
    const good_r: mg.Rows = .{ .q = 256, .meta = 64, .tables = 64, .table_ld = 4, .rows = 2, .max_chunks = 1, .part_o = 256, .part_ml = 64 };
    const good_qk: QkParams = .{ .k = 256, .v = 512, .inv = 64, .qk_scale = 1, .eps = 1e-6 };
    try std.testing.expect(decodeQkOk(pool, good_r, good_qk));
    try std.testing.expect(verifyQkOk(pool, good_r, good_qk, 64, 1, 1));
    try std.testing.expect(verifyForQkOk(true, 1));
    try std.testing.expect(verifyForQkOk(true, mg.group_rows));
    var bad_q = good_r;
    bad_q.q = 8;
    try std.testing.expect(!decodeQkOk(pool, bad_q, good_qk));
    var bad_ld = good_r;
    bad_ld.q_ld = mg.q_width - 8;
    try std.testing.expect(!decodeQkOk(pool, bad_ld, good_qk));
    var bad_po = good_r;
    bad_po.part_o = 16;
    try std.testing.expect(!decodeQkOk(pool, bad_po, good_qk));
    var bad_pml = good_r;
    bad_pml.part_ml = 4;
    try std.testing.expect(!decodeQkOk(pool, bad_pml, good_qk));
    var bad_tld = good_r;
    bad_tld.table_ld = 0;
    try std.testing.expect(!decodeQkOk(pool, bad_tld, good_qk));
    var bad_mc = good_r;
    bad_mc.max_chunks = @as(u32, std.math.maxInt(c_int)) + 1;
    try std.testing.expect(!decodeQkOk(pool, bad_mc, good_qk));
    var bad_qk = good_qk;
    bad_qk.inv = 2;
    try std.testing.expect(!decodeQkOk(pool, good_r, bad_qk));
    try std.testing.expect(!verifyQkOk(pool, bad_po, good_qk, 64, 1, 1));
    try std.testing.expect(!verifyQkOk(pool, good_r, good_qk, 64, 1, @as(u32, std.math.maxInt(c_int)) + 1));
    try std.testing.expect(!verifyQkOk(pool, good_r, good_qk, 4, 1, 1));
    try std.testing.expect(!verifyQkOk(pool, good_r, good_qk, 64, 0, 1));
    try std.testing.expect(!verifyForQkOk(false, 1));
    try std.testing.expect(!verifyForQkOk(true, 0));
    try std.testing.expect(!verifyForQkOk(true, mg.group_rows + 1));
}
