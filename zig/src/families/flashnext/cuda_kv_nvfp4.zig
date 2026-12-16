//! Native Qwen4 NVFP4 KV Cache (gs=16, E2M1 payload + E4M3 amax/6 scale, 144 B/head/tok, 16-byte aligned)
//! and coalesced bit-exact QSA decode scoring on Jetson AGX Thor (sm_110a).
//!
//! Policy:
//!   - TF_THOR_KV_NVFP4=0 -> disabled (reverts cleanly to BF16 KV cache)
//!   - TF_THOR_KV_NVFP4=1 -> enabled (when cc 11.0, world == 1, head_dim == 256, non-slide, own glue)
//!   - Unset              -> default ON on cc 11.0 when TF_THOR_DENSE_MXFP8=1 or TF_THOR_DENSE_RHT4=1
//!                           (--mxfp8 and --eaq); strictly OFF when unset (--exact keeps 100% BF16 KV).
const std = @import("std");
const cuda = @import("cuda");
const wt = @import("cuda_prompt_wt.zig");
const Heads = @import("cuda_heads.zig").Heads;
const Pg = @import("cuda_glue.zig").Pg;

pub const env = "TF_THOR_KV_NVFP4";
pub const capability: usize = 110;
/// 128 B packed E2M1 codes + 16 B E4M3 scales per KV head (head_dim = 256, exact 16-byte multiple).
pub const head_bytes: usize = 144;
/// Minimum QSA block count to route decode selection through bit-exact thor_select radix select.
pub const decode_select_min_blocks: usize = 2048;

fn isTrue(v: ?[]const u8) bool {
    const s = v orelse return false;
    return std.mem.eql(u8, s, "1") or std.mem.eql(u8, s, "true");
}

fn isFalse(v: ?[]const u8) bool {
    const s = v orelse return false;
    return std.mem.eql(u8, s, "0") or std.mem.eql(u8, s, "false");
}

fn envSlice(name: [*:0]const u8) ?[]const u8 {
    return if (std.c.getenv(name)) |v| std.mem.span(v) else null;
}

/// Policy evaluation: explicit TF_THOR_KV_NVFP4 overrides; unset follows MXFP8/EAQ (--exact stays BF16).
pub fn wanted(explicit: ?[]const u8, dense_mxfp8: ?[]const u8, dense_rht4: ?[]const u8) bool {
    if (isFalse(explicit)) return false;
    if (isTrue(explicit)) return true;
    return isTrue(dense_mxfp8) or isTrue(dense_rht4);
}

pub fn wantedEnv() bool {
    return wanted(envSlice(env), envSlice("TF_THOR_DENSE_MXFP8"), envSlice("TF_THOR_DENSE_RHT4"));
}

/// Hardware and runtime eligibility for NVFP4 KV cache.
pub fn eligible(cap: usize, world: usize, slide: bool, captured: bool) bool {
    return cap == capability and world == 1 and !slide and !captured and wt.head_dim == 256;
}

/// Bytes per token for one layer's K (or V) at heads `h` (288 B NVFP4 vs 1024 B BF16 for 2 KV heads).
pub fn kvRowBytes(h: Heads, nvfp4: bool) usize {
    return if (nvfp4) h.kv * head_bytes else h.kvRow();
}

/// Bytes for `cap` tokens of K (or V) for one attention layer at heads `h`.
pub fn kvBytes(cap: usize, h: Heads, nvfp4: bool) usize {
    return cap * kvRowBytes(h, nvfp4);
}

fn cint(v: usize) c_int {
    return @intCast(v);
}

fn cdiv(a: usize, b: usize) usize {
    return (a + b - 1) / b;
}

pub const KvNvfp4 = struct {
    mod: cuda.Module,
    prep: cuda.Function,
    prep_paged: cuda.Function,
    prep_media: cuda.Function,
    prep_media_paged: cuda.Function,
    prep_lanes: cuda.Function,
    chunks: cuda.Function,
    chunks_paged: cuda.Function,
    chunks_lanes: cuda.Function,
    fused: cuda.Function,
    fused_paged: cuda.Function,
    scores_dec: cuda.Function,
    scores_dec_paged: cuda.Function,

    pub fn load(d: *const cuda.Driver) !?KvNvfp4 {
        if (!wantedEnv()) return null;
        if (!cuda.kernels.available or cuda.kernels.thor_lane.len == 0) return null;
        if ((try d.currentCapability()) != capability or wt.head_dim != 256) return null;
        var mod = try cuda.Module.load(d, cuda.kernels.thor_lane);
        errdefer mod.unload();
        return .{
            .mod = mod,
            .prep = mod.function("tf_thor_kv4_prep") catch return null,
            .prep_paged = mod.function("tf_thor_kv4_prep_paged") catch return null,
            .prep_media = mod.function("tf_thor_kv4_prep_media") catch return null,
            .prep_media_paged = mod.function("tf_thor_kv4_prep_media_paged") catch return null,
            .prep_lanes = mod.function("tf_thor_kv4_prep_lanes") catch return null,
            .chunks = mod.function("tf_thor_kv4_chunks") catch return null,
            .chunks_paged = mod.function("tf_thor_kv4_chunks_paged") catch return null,
            .chunks_lanes = mod.function("tf_thor_kv4_chunks_lanes") catch return null,
            .fused = mod.function("tf_thor_kv4_fused") catch return null,
            .fused_paged = mod.function("tf_thor_kv4_fused_paged") catch return null,
            .scores_dec = mod.function("tf_thor_qsa_scores_dec") catch return null,
            .scores_dec_paged = mod.function("tf_thor_qsa_scores_dec_paged") catch return null,
        };
    }

    pub fn unload(k: *KvNvfp4) void {
        k.mod.unload();
    }

    pub fn attnPrep(k: KvNvfp4, stream: cuda.Stream, proj: u64, pos: u64, qw: u64, kw: u64, iw: u64, inv: u64, q: u64, kc: u64, vc: u64, iq: u64, ikc: u64, eps: f32, rows: usize, h: Heads, pg: Pg) !void {
        if (rows == 0) return;
        var a: cuda.Args = .{};
        for ([_]u64{ proj, pos, qw, kw, iw, inv, q, kc, vc, iq, ikc }) |p| a.add(p);
        a.add(eps);
        for ([_]usize{ rows, h.projN(), h.q, h.kv, wt.index_heads, wt.index_dim, wt.half }) |v| a.add(cint(v));
        if (pg.pt != 0) a.add(pg);
        const f = if (pg.pt != 0) k.prep_paged else k.prep;
        try cuda.launch.launch(f, .{ .grid = .{ .x = @intCast(cdiv(rows, 4)), .y = @intCast(h.q + h.kv + wt.index_heads + 1), .z = 1 }, .block = .{ .x = 128 } }, stream, &a);
    }

    pub fn attnPrepLanes(k: KvNvfp4, stream: cuda.Stream, proj: u64, lp: u64, li: u64, qw: u64, kw: u64, iw: u64, inv: u64, q: u64, iq: u64, eps: f32, rows: usize) !void {
        if (rows == 0) return;
        const h: Heads = .full;
        var a: cuda.Args = .{};
        for ([_]u64{ proj, lp, li, qw, kw, iw, inv, q, iq }) |p| a.add(p);
        a.add(eps);
        for ([_]usize{ rows, h.projN(), h.q, h.kv, wt.index_heads, wt.index_dim, wt.half }) |v| a.add(cint(v));
        try cuda.launch.launch(k.prep_lanes, .{ .grid = .{ .x = @intCast(cdiv(rows, 4)), .y = @intCast(h.q + h.kv + wt.index_heads + 1), .z = 1 }, .block = .{ .x = 128 } }, stream, &a);
    }

    pub fn attnChunks(k: KvNvfp4, stream: cuda.Stream, q: u64, kc: u64, vc: u64, pos: u64, po: u64, pm: u64, pl: u64, ids: u64, nk: u64, sparse: u64, rows: usize, h: Heads, chunks: usize, qsa: bool, pg: Pg) !void {
        if (rows == 0 or chunks == 0) return;
        var a: cuda.Args = .{};
        for ([_]u64{ q, kc, vc, pos, po, pm, pl, ids, nk, sparse }) |p| a.add(p);
        for ([_]usize{ h.q, h.kv, h.q / h.kv, 512, wt.nch }) |v| a.add(cint(v));
        a.add(@as(f32, 0.0625));
        a.add(cint(wt.index_idw));
        a.add(@as(c_int, @intFromBool(qsa)));
        if (pg.pt != 0) a.add(pg);
        const f = if (pg.pt != 0) k.chunks_paged else k.chunks;
        try cuda.launch.launch(f, .{ .grid = .{ .x = @intCast(rows), .y = @intCast(h.kv), .z = @intCast(chunks) }, .block = .{ .x = 128 } }, stream, &a);
    }

    pub fn attnChunksLanes(k: KvNvfp4, stream: cuda.Stream, q: u64, lp: u64, li: u64, po: u64, pm: u64, pl: u64, ids: u64, nk: u64, sparse: u64, rows: usize, chunks: usize) !void {
        if (rows == 0 or chunks == 0) return;
        const h: Heads = .full;
        var a: cuda.Args = .{};
        for ([_]u64{ q, lp, li, po, pm, pl, ids, nk, sparse }) |p| a.add(p);
        for ([_]usize{ h.q, h.kv, h.q / h.kv, 512, wt.nch }) |v| a.add(cint(v));
        a.add(@as(f32, 0.0625));
        a.add(cint(wt.index_idw));
        a.add(@as(c_int, 1));
        try cuda.launch.launch(k.chunks_lanes, .{ .grid = .{ .x = @intCast(rows), .y = @intCast(h.kv), .z = @intCast(chunks) }, .block = .{ .x = 128 } }, stream, &a);
    }

    pub fn attnFused(k: KvNvfp4, stream: cuda.Stream, q: u64, kc: u64, vc: u64, pos: u64, out: u64, ids: u64, nk: u64, sparse: u64, rows: usize, h: Heads, pg: Pg) !void {
        if (rows == 0) return;
        var a: cuda.Args = .{};
        for ([_]u64{ q, kc, vc, pos, out, ids, nk, sparse }) |p| a.add(p);
        for ([_]usize{ h.q, h.kv, h.q / h.kv, 512 }) |v| a.add(cint(v));
        a.add(@as(f32, 0.0625));
        a.add(cint(wt.index_idw));
        a.add(@as(c_int, 1));
        if (pg.pt != 0) a.add(pg);
        const f = if (pg.pt != 0) k.fused_paged else k.fused;
        try cuda.launch.launch(f, .{ .grid = .{ .x = @intCast(rows), .y = @intCast(h.kv), .z = 1 }, .block = .{ .x = 128 } }, stream, &a);
    }

    pub fn qsaScoresDec(k: KvNvfp4, stream: cuda.Stream, iq: u64, pooled: u64, pos: u64, sc: u64, nb: usize, rows: usize, blocks: usize, pg: Pg) !void {
        if (rows == 0 or blocks == 0) return;
        var a: cuda.Args = .{};
        for ([_]u64{ iq, pooled, pos, sc }) |p| a.add(p);
        for ([_]usize{ nb, wt.index_ratio, wt.index_top, rows }) |v| a.add(cint(v));
        if (pg.pt != 0) a.add(pg);
        const f = if (pg.pt != 0) k.scores_dec_paged else k.scores_dec;
        try cuda.launch.launch(f, .{ .grid = .{ .x = @intCast(cdiv(blocks, 4)), .y = 1, .z = 1 }, .block = .{ .x = 128 } }, stream, &a);
    }
};

test "TF_THOR_KV_NVFP4 policy: --exact stays BF16, --mxfp8/--eaq default ON, =0 kill-switch works" {
    try std.testing.expect(!wanted(null, null, null)); // --exact: strictly OFF
    try std.testing.expect(!wanted(null, "0", "0")); // explicit 0: OFF
    try std.testing.expect(wanted(null, "1", null)); // --mxfp8: default ON
    try std.testing.expect(wanted(null, "1", "1")); // --eaq: default ON
    try std.testing.expect(wanted(null, null, "1")); // rht4 only: default ON
    try std.testing.expect(!wanted("0", "1", "1")); // explicit kill-switch: OFF
    try std.testing.expect(wanted("1", null, null)); // explicit opt-in: ON
}

test "NVFP4 KV geometry: 16-byte aligned 144 B/head, 3.556x K+V compression, 1M fits under 9 GiB" {
    try std.testing.expectEqual(@as(usize, 0), head_bytes % 16);
    try std.testing.expectEqual(@as(usize, 288), kvRowBytes(.full, true));
    try std.testing.expectEqual(@as(usize, 1024), kvRowBytes(.full, false));
    // 1M single-stream 10-layer total KV (K + V + IKC + POOLED): 10 * 1,048,576 * 896 B = 8.75 GiB
    const per_tok_nvfp4: usize = 2 * kvRowBytes(.full, true) + wt.index_dim * 2 + (wt.index_dim * 2) / wt.index_ratio;
    try std.testing.expectEqual(@as(usize, 896), per_tok_nvfp4);
    try std.testing.expectEqual(@as(usize, 0), per_tok_nvfp4 % 16);
    const total_1m_10l = 10 * 1048576 * per_tok_nvfp4;
    try std.testing.expect(total_1m_10l < 9 * (1 << 30));
    try std.testing.expect(eligible(110, 1, false, false));
    try std.testing.expect(!eligible(110, 2, false, false));
    try std.testing.expect(!eligible(110, 1, true, false));
    try std.testing.expect(!eligible(110, 1, false, true));
    try std.testing.expect(!eligible(90, 1, false, false));
}
