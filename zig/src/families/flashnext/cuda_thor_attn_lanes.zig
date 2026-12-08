//! Thor (sm_110a) 64-lane mixed contiguous + paged NVFP4 attention & QSA dispatch (1 launch/op across 2..64 lanes).
//! Policy: default ON on cc 11.0 when kv_nvfp4 is active; TF_THOR_ATTN_LANES=0 disables cleanly.
const std = @import("std");
const cuda = @import("cuda");
const state = @import("cuda_batch_state.zig");
const wt = @import("cuda_prompt_wt.zig");

pub const env = "TF_THOR_ATTN_LANES";
pub const capability: usize = 110;
pub const max_lanes: usize = 64;

pub const LaneMeta = extern struct {
    pg_pt: u64 = 0,
    pg_ps: i64 = 0,
    pg_ptok: c_int = 0,
    shift: c_int = 0,
    pos: c_int = 0,
    rows: c_int = 0,
    row0: c_int = 0,
    _pad: c_int = 0,
};

pub const ptrs_bytes: usize = (wt.layers_n / 4) * max_lanes * 4 * 8;
pub const meta_off: usize = ptrs_bytes;
pub const meta_bytes: usize = max_lanes * @sizeOf(LaneMeta);
pub const rlane_off: usize = meta_off + meta_bytes;
pub const rlane_bytes: usize = state.att_rows * 4;
pub const lanes_bytes: usize = rlane_off + rlane_bytes;

comptime {
    std.debug.assert(@sizeOf(LaneMeta) == 40);
    std.debug.assert(meta_off % 8 == 0);
    std.debug.assert(rlane_off % 4 == 0);
}

fn isFalse(v: ?[]const u8) bool {
    const s = v orelse return false;
    return std.mem.eql(u8, s, "0") or std.mem.eql(u8, s, "false");
}

pub fn wanted(explicit: ?[]const u8) bool {
    return !isFalse(explicit);
}

pub fn wantedEnv() bool {
    const raw = if (std.c.getenv(env)) |v| std.mem.span(v) else null;
    return wanted(raw);
}

fn cint(v: usize) c_int {
    return @intCast(v);
}

fn cdiv(a: usize, b: usize) usize {
    return (a + b - 1) / b;
}

pub const AttnLanes64 = struct {
    mod: cuda.Module,
    prep: cuda.Function,
    pool: cuda.Function,
    scores: cuda.Function,
    select: cuda.Function,
    chunks: cuda.Function,
    chunks_g8: ?cuda.Function,
    merge: cuda.Function,

    pub fn load(d: *const cuda.Driver) !?AttnLanes64 {
        if (!wantedEnv()) return null;
        if (!cuda.kernels.available or cuda.kernels.thor_lane.len == 0) return null;
        if ((try d.currentCapability()) != capability or wt.head_dim != 256 or wt.index_heads != 4) return null;
        var mod = try cuda.Module.load(d, cuda.kernels.thor_lane);
        errdefer mod.unload();
        return .{
            .mod = mod,
            .prep = mod.function("tf_thor_kv4_prep_lanes64") catch return null,
            .pool = mod.function("tf_thor_qsa_pool_lanes64") catch return null,
            .scores = mod.function("tf_thor_qsa_scores_lanes64") catch return null,
            .select = mod.function("tf_thor_qsa_select_lanes64") catch return null,
            .chunks = mod.function("tf_thor_kv4_chunks_lanes64") catch return null,
            .chunks_g8 = mod.function("tf_thor_kv4_chunks_lanes64_g8") catch return null,
            .merge = mod.function("tf_thor_attn_merge_lanes64") catch return null,
        };
    }

    pub fn unload(a: *AttnLanes64) void {
        a.mod.unload();
    }
};

/// Whether a shared pass takes 64-lane mixed contiguous+paged NVFP4 attention on Thor.
pub fn useAttn64(pass: anytype, n: usize) bool {
    const K = switch (@typeInfo(@TypeOf(pass.k))) {
        .pointer => |p| p.child,
        else => @TypeOf(pass.k),
    };
    if (comptime !@hasField(K, "thor_attn_lanes")) return false;
    if (pass.k.thor_attn_lanes == null or pass.lanes.len < 2 or pass.lanes.len > max_lanes or n == 0 or n > state.att_rows) return false;
    if (wt.index_heads != 4 or !pass.m.layers[0].heads.eql(.full)) return false;
    for (pass.lanes) |l| {
        if (l.seq.media != null or !l.seq.kv_nvfp4 or l.rows == 0 or l.rows > 64) return false;
        if (l.seq.kc.len > wt.layers_n / 4 or l.seq.scores != pass.lanes[0].seq.scores or l.pos + l.rows > l.seq.cap) return false;
    }
    return true;
}

/// Uploads the 64-lane table (cache pointers + per-lane contiguous/paged metadata + row->lane map).
pub fn stageAttn64(pass: anytype) !void {
    const tab = pass.s.hostLanes()[0..lanes_bytes];
    @memset(tab, 0);
    const ptrs: []u64 = @alignCast(std.mem.bytesAsSlice(u64, tab[0..ptrs_bytes]));
    const metas: []LaneMeta = @alignCast(std.mem.bytesAsSlice(LaneMeta, tab[meta_off .. meta_off + meta_bytes]));
    const rlane: []i32 = @alignCast(std.mem.bytesAsSlice(i32, tab[rlane_off .. rlane_off + rlane_bytes]));
    var row0: usize = 0;
    for (pass.lanes, 0..) |l, i| {
        for (0..l.seq.kc.len) |ai| {
            ptrs[(ai * max_lanes + i) * 4 ..][0..4].* = .{ l.seq.kc[ai].ptr, l.seq.vc[ai].ptr, l.seq.ikc[ai].ptr, l.seq.pooled[ai].ptr };
        }
        metas[i] = .{
            .pg_pt = l.seq.pg.pt,
            .pg_ps = l.seq.pg.ps,
            .pg_ptok = l.seq.pg.ptok,
            .shift = @as(c_int, @intCast(l.pos)) - @as(c_int, @intCast(row0)),
            .pos = @intCast(l.pos),
            .rows = @intCast(l.rows),
            .row0 = @intCast(row0),
        };
        for (0..l.rows) |r| rlane[row0 + r] = @intCast(i);
        row0 += l.rows;
    }
    try pass.upload(pass.s.lanes_tab, tab);
}

/// Runs all 64 lanes' NVFP4 prep, QSA pool/scores/select, split-KV chunks, and merge in 5-6 launches total.
pub fn attn64(pass: anytype, lw: anytype, ai: usize, pa: u64) !void {
    const k64 = pass.k.thor_attn_lanes orelse return error.NativeGlueRequired;
    const s = pass.s;
    const n = pass.rows;
    const n_lanes = pass.lanes.len;
    const lp = s.lanes_tab + ai * max_lanes * 4 * 8;
    const meta = s.lanes_tab + meta_off;
    const rlane = s.lanes_tab + rlane_off;
    var max_rows: usize = 0;
    var max_blocks: usize = 0;
    var chunks: usize = 0;
    var cap: usize = 0;
    for (pass.lanes) |l| {
        const ends = l.pos + l.rows;
        max_rows = @max(max_rows, l.rows);
        if (ends / wt.index_ratio > wt.index_top) max_blocks = @max(max_blocks, @min(state.scoreStride(l.seq.cap), cdiv(ends, wt.index_ratio)));
        chunks = @max(chunks, cdiv(@min(ends, wt.dense_keys), 512));
        cap = @max(cap, l.seq.cap);
    }
    const nb = state.scoreStride(cap);
    const scores = pass.lanes[0].seq.scores;
    const h = lw.heads;

    // 1. NVFP4 prep (Q/IQ/IKC BF16 + K/V 144B NVFP4, mixed contiguous & paged)
    {
        var a: cuda.Args = .{};
        for ([_]u64{ pa, lp, meta, rlane, lw.q_scale.ptr, lw.k_scale.ptr, lw.i_scale.ptr, s.inv, s.q, s.iq }) |p| a.add(p);
        a.add(wt.eps);
        for ([_]usize{ n, h.projN(), h.q, h.kv, wt.index_heads, wt.index_dim, wt.half }) |v| a.add(cint(v));
        try cuda.launch.launch(k64.prep, .{ .grid = .{ .x = @intCast(cdiv(n, 4)), .y = @intCast(h.q + h.kv + wt.index_heads + 1), .z = 1 }, .block = .{ .x = 128 } }, pass.stream, &a);
    }
    // 2. QSA pool
    {
        var a: cuda.Args = .{};
        for ([_]u64{ lp, meta, lw.ik_scale.ptr, s.inv }) |p| a.add(p);
        a.add(wt.eps);
        for ([_]usize{ wt.index_dim, wt.half, wt.index_ratio }) |v| a.add(cint(v));
        try cuda.launch.launch(k64.pool, .{ .grid = .{ .x = @intCast(max_rows / wt.index_ratio + 2), .y = @intCast(n_lanes), .z = 1 }, .block = .{ .x = 128 } }, pass.stream, &a);
    }
    // 3. QSA scores (grid rounded to 64-block score_grid buckets so SharedKey graphs never replay with a stale grid)
    if (max_blocks > 0) {
        const grid_x = cdiv(max_blocks, 64) * 2;
        var a: cuda.Args = .{};
        for ([_]u64{ s.iq, lp, meta, scores }) |p| a.add(p);
        for ([_]usize{ nb, wt.index_ratio, wt.index_top }) |v| a.add(cint(v));
        try cuda.launch.launch(k64.scores, .{ .grid = .{ .x = @intCast(grid_x), .y = 1, .z = @intCast(n_lanes) }, .block = .{ .x = 128 } }, pass.stream, &a);
    }
    // 4. QSA radix select
    {
        var a: cuda.Args = .{};
        for ([_]u64{ scores, meta, rlane, s.qids, s.qnk, s.qspr }) |p| a.add(p);
        for ([_]usize{ nb, wt.index_idw, wt.index_top, wt.index_ratio }) |v| a.add(cint(v));
        try cuda.launch.launch(k64.select, .{ .grid = .{ .x = @intCast(n), .y = 1, .z = 1 }, .block = .{ .x = 128 } }, pass.stream, &a);
    }
    // 5. NVFP4 split-KV attention chunks
    {
        var a: cuda.Args = .{};
        for ([_]u64{ s.q, lp, meta, rlane, s.po, s.pm, s.pl, s.qids, s.qnk, s.qspr }) |p| a.add(p);
        for ([_]usize{ h.q, h.kv, h.q / h.kv, 512, wt.nch }) |v| a.add(cint(v));
        a.add(@as(f32, 0.0625));
        a.add(cint(wt.index_idw));
        a.add(@as(c_int, 1));
        const use_g8 = (h.q / h.kv <= 8) and (k64.chunks_g8 != null);
        const chunks_fn = if (use_g8) k64.chunks_g8.? else k64.chunks;
        const grid: cuda.launch.Dim3 = if (use_g8)
            .{ .x = @intCast(chunks), .y = @intCast(h.kv), .z = @intCast(n) }
        else
            .{ .x = @intCast(n), .y = @intCast(h.kv), .z = @intCast(chunks) };
        try cuda.launch.launch(chunks_fn, .{ .grid = grid, .block = .{ .x = 128 } }, pass.stream, &a);
    }
    // 6. Attention merge
    {
        var a: cuda.Args = .{};
        for ([_]u64{ s.po, s.pm, s.pl, meta, rlane, s.ao, s.qnk, s.qspr }) |p| a.add(p);
        for ([_]usize{ h.q, h.kv, h.q / h.kv, 512, wt.nch, 1 }) |v| a.add(cint(v));
        try cuda.launch.launch(k64.merge, .{ .grid = .{ .x = @intCast(n), .y = @intCast(h.q), .z = 1 }, .block = .{ .x = 64 } }, pass.stream, &a);
    }
}

test "TF_THOR_ATTN_LANES policy and 64-lane metadata table layout" {
    try std.testing.expect(wanted(null));
    try std.testing.expect(wanted("1"));
    try std.testing.expect(!wanted("0"));
    try std.testing.expect(!wanted("false"));
    try std.testing.expectEqual(@as(usize, 40), @sizeOf(LaneMeta));
    try std.testing.expectEqual(@as(usize, 25088), lanes_bytes);
}
