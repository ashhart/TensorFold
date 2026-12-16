//! AGX Thor's (sm_110) indexer block scores for prompt rows on tcgen05 (thor_scores.cu): qsa_tile::scores' values
//! (each sparse row's relu(q_h . k) summed over the 4 heads in order, / sqrt(128), for its complete blocks) with the dot
//! products from tensor cores: a CTA = 64 rows (N 256 = row x head) x a range of blocks (M 128 a step, K 128), a load
//! warp (TMA, 4 key stages), an MMA warp (two tensor-memory accumulators) and 8 draining warps (thread = block: 128-byte
//! stores of a row's blocks), one CTA a multiprocessor, each row group's blocks split evenly over the multiprocessors. The
//! tensor cores add the products in their own order, so the bits change: gated by G-A on real rows and the served
//! quality rule. The default on compute capability 11.0 for attnRows calls of min_rows rows or more (prompt passes) on
//! unpaged caches; TF_THOR_SCORES=0 (the kill switch), shared decode rounds, paged caches, any other GPU or build keep
//! qsa_tile::scores.
const std = @import("std");
const cuda = @import("cuda");
const wt = @import("cuda_prompt_wt.zig");

pub const env = "TF_THOR_SCORES";
pub const div_env = "TF_THOR_SCORES_DIV";
pub const wave_env = "TF_THOR_SCORES_WAVE";
pub const v15_select_bf16_env = "TF_THOR_V15_SELECT_BF16";
pub const v15_master_env = "TF_THOR_V15";
pub const v17_dsa_fused_topk_env = "TF_THOR_V17_DSA_FUSED_TOPK";
/// Tier-3 opt-in 16-query max-pooled QSA block selection (default OFF; ALDRISE Q4_QSA_BLK16_POOL parity).
pub const v17_qsa_blk16_env = "TF_THOR_V17_QSA_BLK16";
pub const bf16_blk16_symbol = "tf_thor_scores_bf16_blk16";
/// V18 opt-in Hybrid Tail-Exact QSA_BLK16 (default OFF): BLK16 body + exact per-row QSA on trailing `tail_exact` query rows.
pub const v18_qsa_hybrid_env = "TF_THOR_V18_QSA_HYBRID";
pub const v18_qsa_tail_exact_env = "TF_THOR_V18_QSA_BLK16_TAIL_EXACT";
pub const v18_default_tail_exact: usize = 64;
pub const bf16_blk16_hybrid_symbol = "tf_thor_scores_bf16_blk16_hybrid";
pub const bf16_v17_symbol = "tf_thor_scores_bf16_v17";
pub const threads_v17: u32 = 192;
pub const rows_cta_v17: usize = 32;
pub const smem_v17: u32 = 2 * 128 * 128 + 2 * 2 * 128 * 128 + 9 * 8 + 8;
pub const capability = 110;
pub const symbol = "tf_thor_scores";
pub const div_symbol = "tf_thor_scores_div";
pub const bf16_symbol = "tf_thor_scores_bf16";
pub const threads: u32 = 320;
/// attnRows calls from this many rows: a prompt pass (shared decode rounds keep qsa_tile::scores).
pub const min_rows = 256;
/// A CTA's rows (4 heads each: the MMA's N 256) and the blocks of a step (the MMA's M).
pub const rows_cta = 64;
pub const step = 128;
/// thor_scores::SMEM: the queries (two 64-input halves of 256 x 128 bytes), 4 stages of a step's keys (two halves of
/// 128 x 128 bytes), 13 barriers and the tensor-memory slot. One CTA a multiprocessor.
pub const smem: u32 = 2 * 256 * 128 + 4 * 2 * 128 * 128 + 13 * 8 + 8;

/// Legacy 1-wave chunking (kept for A/B via TF_THOR_SCORES_WAVE=0).
pub fn chunkLegacy(rows: usize, blocks: usize, sms: usize) usize {
    const groups = (rows + rows_cta - 1) / rows_cta;
    const per = @max(1, sms / @max(1, groups));
    const steps = (blocks + step - 1) / step;
    return @max(1, (steps + per - 1) / per) * step;
}

/// Blocks a CTA takes (a multiple of `step`): wave-balanced across `sms` (20 SMs on Thor -> 512 rows = 8x5 = 40 CTAs =
/// 2 exact waves; 1024 rows = 16x5 = 80 CTAs = 4 exact waves; <=256 rows = 1 wave).
pub fn chunk(rows: usize, blocks: usize, sms: usize) usize {
    const groups = @max(1, (rows + rows_cta - 1) / rows_cta);
    const steps = (blocks + step - 1) / step;
    var per: usize = @max(1, sms / groups);
    if (groups > 4 and sms > 0 and (groups * per) % sms != 0) {
        for ([_]usize{ 1, 2, 3, 4 }) |waves| {
            const total = waves * sms;
            if (total % groups == 0) {
                const cand = total / groups;
                if (steps >= cand * 2) {
                    per = cand;
                    break;
                }
            }
        }
    }
    return @max(1, (steps + per - 1) / per) * step;
}

/// On unless TF_THOR_SCORES=0 (the kill switch: qsa_tile::scores).
pub fn wanted(v: ?[]const u8) bool {
    return if (v) |s| !std.mem.eql(u8, s, "0") else true;
}

pub fn divWanted(v: ?[]const u8) bool {
    return if (v) |s| std.mem.eql(u8, s, "1") else false;
}

/// V15-P3c BF16 score+select toggle: TF_THOR_V15_SELECT_BF16=1 (or TF_THOR_V15=1 unless explicitly =0).
pub fn bf16Wanted(specific: ?[]const u8, master: ?[]const u8) bool {
    if (specific) |s| {
        if (std.mem.eql(u8, s, "0") or std.ascii.eqlIgnoreCase(s, "false") or std.ascii.eqlIgnoreCase(s, "off")) return false;
        return std.mem.eql(u8, s, "1") or std.ascii.eqlIgnoreCase(s, "true") or std.ascii.eqlIgnoreCase(s, "on");
    }
    const m = master orelse return false;
    return std.mem.eql(u8, m, "1") or std.ascii.eqlIgnoreCase(m, "true") or std.ascii.eqlIgnoreCase(m, "on");
}

/// V17 L2-hot strip-paired scores+select flag (default off).
pub fn v17FusedTopkWanted(v: ?[]const u8) bool {
    const s = v orelse return false;
    return std.mem.eql(u8, s, "1") or std.ascii.eqlIgnoreCase(s, "true") or std.ascii.eqlIgnoreCase(s, "on");
}

/// V18 Hybrid Tail-Exact QSA_BLK16 tail count (0 = OFF, strictly V17 invariant):
/// - `TF_THOR_V18_QSA_BLK16_TAIL_EXACT=N` (N > 0) enables Hybrid with tail=min(N, 512)
/// - `TF_THOR_V18_QSA_HYBRID=1` enables Hybrid with default tail=64 (unless overridden by TAIL_EXACT)
pub fn v18HybridTailExact(hybrid_v: ?[]const u8, tail_v: ?[]const u8) usize {
    if (tail_v) |sv| {
        const parsed = std.fmt.parseInt(usize, sv, 10) catch 0;
        if (parsed > 0) return @min(parsed, 512);
    }
    if (v17FusedTopkWanted(hybrid_v)) return v18_default_tail_exact;
    return 0;
}

const ChunkEndSlot = struct {
    stream_handle: usize,
    end_pos: usize,
};

var chunk_end_lock: std.atomic.Value(u32) = .init(0);
var chunk_end_slots: [4]?ChunkEndSlot = .{ null, null, null, null };

fn lockChunkEnd() void {
    while (chunk_end_lock.cmpxchgWeak(0, 1, .acquire, .monotonic) != null) {}
}

fn unlockChunkEnd() void {
    chunk_end_lock.store(0, .release);
}

/// Published by `cuda_thor_attn.prepKv4Lut` at chunk start so Hybrid QSA_BLK16 knows the exact prompt chunk end pos.
pub fn setChunkEnd(stream: cuda.Stream, end_pos: usize) void {
    const h: usize = @intFromPtr(stream.handle);
    lockChunkEnd();
    defer unlockChunkEnd();
    for (&chunk_end_slots) |*s| {
        if (s.*) |cur| if (cur.stream_handle == h) {
            s.* = .{ .stream_handle = h, .end_pos = end_pos };
            return;
        };
    }
    for (&chunk_end_slots) |*s| {
        if (s.* == null) {
            s.* = .{ .stream_handle = h, .end_pos = end_pos };
            return;
        }
    }
    chunk_end_slots[0] = .{ .stream_handle = h, .end_pos = end_pos };
}

pub fn getChunkEnd(stream: cuda.Stream) ?usize {
    const h: usize = @intFromPtr(stream.handle);
    lockChunkEnd();
    defer unlockChunkEnd();
    for (chunk_end_slots) |s| {
        if (s) |cur| if (cur.stream_handle == h) return cur.end_pos;
    }
    return null;
}

pub fn clearChunkEnd(stream: cuda.Stream) void {
    const h: usize = @intFromPtr(stream.handle);
    lockChunkEnd();
    defer unlockChunkEnd();
    for (&chunk_end_slots) |*s| {
        if (s.*) |cur| if (cur.stream_handle == h) {
            s.* = null;
            return;
        };
    }
}

pub fn hybridExactFromPos(stream: cuda.Stream, tail_exact: usize) c_int {
    if (getChunkEnd(stream)) |end_pos| {
        const start = if (end_pos > tail_exact) end_pos - tail_exact else 0;
        return @intCast(start);
    }
    return -@as(c_int, @intCast(tail_exact));
}

/// 2-CTA/SM wave-balanced block chunk for `tf_thor_scores_bf16_v17` (32 rows/CTA, 2*sms = 40 CTAs/wave on Thor).
pub fn chunkV17(rows: usize, blocks: usize, sms: usize) usize {
    const groups = @max(1, (rows + rows_cta_v17 - 1) / rows_cta_v17);
    const wave_ctas = @max(1, sms * 2);
    const steps = (blocks + step - 1) / step;
    var per: usize = @max(1, wave_ctas / groups);
    if (groups > 4 and (groups * per) % wave_ctas != 0) {
        for ([_]usize{ 1, 2, 3, 4 }) |waves| {
            const total = waves * wave_ctas;
            if (total % groups == 0) {
                const cand = total / groups;
                if (steps >= cand * 2) {
                    per = cand;
                    break;
                }
            }
        }
    }
    return @max(1, (steps + per - 1) / per) * step;
}

pub const PendingV17 = struct {
    stream_handle: usize,
    enc: Encode,
    f_v17: cuda.Function,
    sms: usize,
    iq: u64,
    pooled: u64,
    pos: u64,
    sc: u64,
    nb: usize,
    rows: usize,
    blocks: usize,
};

var pending_lock: std.atomic.Value(u32) = .init(0);
var pending_slots: [4]?PendingV17 = .{ null, null, null, null };

fn lockPending() void {
    while (pending_lock.cmpxchgWeak(0, 1, .acquire, .monotonic) != null) {}
}

fn unlockPending() void {
    pending_lock.store(0, .release);
}

fn storePendingV17(p: PendingV17) void {
    lockPending();
    defer unlockPending();
    for (&pending_slots) |*s| {
        if (s.*) |cur| if (cur.stream_handle == p.stream_handle) {
            s.* = p;
            return;
        };
    }
    for (&pending_slots) |*s| {
        if (s.* == null) {
            s.* = p;
            return;
        }
    }
    pending_slots[0] = p;
}

pub fn takePendingV17(stream: cuda.Stream, sc: u64, nb: usize, rows: usize, blocks: usize) ?PendingV17 {
    const h: usize = @intFromPtr(stream.handle);
    lockPending();
    defer unlockPending();
    for (&pending_slots) |*s| {
        if (s.*) |cur| {
            if (cur.stream_handle == h and cur.sc == sc and cur.nb == nb and cur.rows == rows and blocks <= cur.blocks and cur.blocks <= blocks + 1) {
                s.* = null;
                return cur;
            }
        }
    }
    return null;
}

pub fn runV17Strip(p: PendingV17, stream: cuda.Stream, row_off: usize, sub_rows: usize) !void {
    if (sub_rows == 0 or p.blocks == 0) return;
    const iq_sub = p.iq + row_off * wt.index_heads * wt.index_dim * 2;
    const mq = try rowsMap(p.enc, iq_sub, sub_rows * wt.index_heads, @intCast(rows_cta_v17 * 4));
    const mk = try rowsMap(p.enc, p.pooled, p.blocks, 128);
    const c = chunkV17(sub_rows, p.blocks, p.sms);
    var a: cuda.Args = .{};
    a.add(p.pos);
    a.add(p.sc);
    a.add(@as(c_int, @intCast(p.nb)));
    a.add(@as(c_int, @intCast(sub_rows)));
    a.add(@as(c_int, @intCast(row_off)));
    a.add(@as(c_int, @intCast(c)));
    a.add(mq);
    a.add(mk);
    const cfg: cuda.Config = .{
        .grid = .{ .x = @intCast((sub_rows + rows_cta_v17 - 1) / rows_cta_v17), .y = @intCast((p.blocks + c - 1) / c), .z = 1 },
        .block = .{ .x = threads_v17 },
        .shared = smem_v17,
    };
    try cuda.launch.launch(p.f_v17, cfg, stream, &a);
}

const Encode = cuda.thor_experts.Thor.Encode;
const TensorMap = cuda.thor_experts.Thor.TensorMap;

/// The map of `n` bf16 rows of 128 inputs at `x` (256 bytes apart): boxes of 64 inputs x `box` rows, 128-byte swizzle,
/// 256-byte L2 promotion, zeros past row n.
fn rowsMap(enc: Encode, x: u64, n: usize, box: u32) !TensorMap {
    var m: TensorMap = undefined;
    const dims = [2]u64{ 128, n };
    const strides = [1]u64{256};
    const boxes = [2]u32{ 64, box };
    const every = [2]u32{ 1, 1 };
    // CU_TENSOR_MAP_DATA_TYPE_BFLOAT16 9, INTERLEAVE_NONE 0, SWIZZLE_128B 3, L2_PROMOTION_L2_256B 3, OOB_FILL_NONE 0
    if (enc(&m, 9, 2, @ptrFromInt(x), &dims, &strides, &boxes, &every, 0, 3, 3, 0) != 0) return error.TensorMapRefused;
    return m;
}

pub const ThorScores = struct {
    enc: Encode,
    mod: cuda.Module,
    f: cuda.Function,
    f_bf16: ?cuda.Function = null,
    f_bf16_v17: ?cuda.Function = null,
    v17_fused_topk: bool = false,
    f_bf16_blk16: ?cuda.Function = null,
    v17_qsa_blk16: bool = false,
    f_bf16_blk16_hybrid: ?cuda.Function = null,
    v18_tail_exact: usize = 0,
    sms: usize,
    wave_balance: bool = true,

    /// The kernel on compute capability 11.0 unless TF_THOR_SCORES=0; null otherwise.
    pub fn load(d: *const cuda.Driver) !?ThorScores {
        if (!wanted(if (std.c.getenv(env)) |v| std.mem.span(v) else null)) return null;
        if (!cuda.kernels.available or cuda.kernels.thor_scores.len == 0) return null;
        if ((try d.capability(0)) != capability) return null;
        if (wt.index_heads != 4 or wt.index_dim != 128 or wt.index_ratio != 4 or wt.index_top != 512) return null;
        var lib = d.lib;
        const enc = lib.lookup(Encode, "cuTensorMapEncodeTiled") orelse return null;
        var mod = try cuda.Module.load(d, cuda.kernels.thor_scores);
        errdefer mod.unload();
        const use_div = divWanted(if (std.c.getenv(div_env)) |v| std.mem.span(v) else null);
        const f = if (use_div) (mod.function(div_symbol) catch try mod.function(symbol)) else try mod.function(symbol);
        try f.allowDynamicShared(smem);
        var f_bf16: ?cuda.Function = null;
        const spec_bf16 = if (std.c.getenv(v15_select_bf16_env)) |v| std.mem.span(v) else null;
        const mast_v15 = if (std.c.getenv(v15_master_env)) |v| std.mem.span(v) else null;
        if (!use_div and bf16Wanted(spec_bf16, mast_v15)) {
            if (mod.function(bf16_symbol)) |fb| {
                try fb.allowDynamicShared(smem);
                f_bf16 = fb;
            } else |_| {}
        }
        var f_bf16_v17: ?cuda.Function = null;
        const v17_fused_topk = !use_div and f_bf16 != null and
            v17FusedTopkWanted(if (std.c.getenv(v17_dsa_fused_topk_env)) |v| std.mem.span(v) else null);
        if (v17_fused_topk) {
            if (mod.function(bf16_v17_symbol)) |fv| {
                try fv.allowDynamicShared(smem_v17);
                fv.setAttribute(.preferred_shared_memory_carveout, 100) catch {};
                f_bf16_v17 = fv;
            } else |_| {}
        }
        var f_bf16_blk16: ?cuda.Function = null;
        const v17_qsa_blk16 = !use_div and f_bf16 != null and
            v17FusedTopkWanted(if (std.c.getenv(v17_qsa_blk16_env)) |v| std.mem.span(v) else null);
        if (v17_qsa_blk16) {
            if (mod.function(bf16_blk16_symbol)) |fb16| {
                try fb16.allowDynamicShared(smem_v17);
                fb16.setAttribute(.preferred_shared_memory_carveout, 100) catch {};
                f_bf16_blk16 = fb16;
            } else |_| {}
        }
        var f_bf16_blk16_hybrid: ?cuda.Function = null;
        const v18_tail_exact: usize = if (!use_div and f_bf16 != null)
            v18HybridTailExact(
                if (std.c.getenv(v18_qsa_hybrid_env)) |v| std.mem.span(v) else null,
                if (std.c.getenv(v18_qsa_tail_exact_env)) |v| std.mem.span(v) else null,
            )
        else
            0;
        if (v18_tail_exact > 0) {
            if (mod.function(bf16_blk16_hybrid_symbol)) |fh| {
                try fh.allowDynamicShared(smem_v17);
                fh.setAttribute(.preferred_shared_memory_carveout, 100) catch {};
                f_bf16_blk16_hybrid = fh;
            } else |_| {}
        }
        const wave_balance = wanted(if (std.c.getenv(wave_env)) |v| std.mem.span(v) else null);
        var device: c_int = 0;
        var sms: c_int = 0;
        try d.check(d.api.cuDeviceGet(&device, 0), "cuDeviceGet");
        try d.check(d.api.cuDeviceGetAttribute(&sms, .multiprocessor_count, device), "cuDeviceGetAttribute");
        return .{ .enc = enc, .mod = mod, .f = f, .f_bf16 = f_bf16, .f_bf16_v17 = f_bf16_v17, .v17_fused_topk = v17_fused_topk, .f_bf16_blk16 = f_bf16_blk16, .v17_qsa_blk16 = v17_qsa_blk16, .f_bf16_blk16_hybrid = f_bf16_blk16_hybrid, .v18_tail_exact = v18_tail_exact, .sms = @intCast(@max(1, sms)), .wave_balance = wave_balance };
    }

    pub fn unload(t: *ThorScores) void {
        t.mod.unload();
    }

    pub fn hasBf16(t: ThorScores) bool {
        return t.f_bf16 != null;
    }

    fn runFn(t: ThorScores, f: cuda.Function, stream: cuda.Stream, iq: u64, pooled: u64, pos: u64, sc: u64, nb: usize, rows: usize, blocks: usize) !void {
        if (rows == 0 or blocks == 0) return;
        const mq = try rowsMap(t.enc, iq, rows * wt.index_heads, rows_cta * 4);
        const mk = try rowsMap(t.enc, pooled, blocks, 128);
        var a: cuda.Args = .{};
        a.add(pos);
        a.add(sc);
        const c = if (t.wave_balance) chunk(rows, blocks, t.sms) else chunkLegacy(rows, blocks, t.sms);
        for ([_]usize{ nb, rows, c }) |v| a.add(@as(c_int, @intCast(v)));
        a.add(mq);
        a.add(mk);
        const cfg: cuda.Config = .{ .grid = .{ .x = @intCast((rows + rows_cta - 1) / rows_cta), .y = @intCast((blocks + c - 1) / c), .z = 1 }, .block = .{ .x = threads }, .shared = smem };
        try cuda.launch.launch(f, cfg, stream, &a);
    }

    /// qsaScores' launch (unpaged): `rows` rows' queries iq [rows][4][128] bf16 against pooled [blocks][128] bf16 (the
    /// blocks the last row may score), the first row's position at pos; SC [rows][nb] fp32.
    pub fn run(t: ThorScores, stream: cuda.Stream, iq: u64, pooled: u64, pos: u64, sc: u64, nb: usize, rows: usize, blocks: usize) !void {
        return t.runFn(t.f, stream, iq, pooled, pos, sc, nb, rows, blocks);
    }

    /// V15-P3c BF16 packed score launch (unpaged): SC [rows][nb] uint16_t BF16 (paired strictly with ThorSelect.runBf16).
    pub fn runBf16(t: ThorScores, stream: cuda.Stream, iq: u64, pooled: u64, pos: u64, sc: u64, nb: usize, rows: usize, blocks: usize) !void {
        if (t.v18_tail_exact > 0 and rows >= 16 and blocks > 0) {
            if (t.f_bf16_blk16_hybrid) |fh| {
                const mq = try rowsMap(t.enc, iq, rows * wt.index_heads, @intCast(rows_cta_v17 * 4));
                const mk = try rowsMap(t.enc, pooled, blocks, 128);
                const c = chunkV17(rows, blocks, t.sms);
                const exact_from = hybridExactFromPos(stream, t.v18_tail_exact);
                var a: cuda.Args = .{};
                a.add(pos);
                a.add(sc);
                a.add(@as(c_int, @intCast(nb)));
                a.add(@as(c_int, @intCast(rows)));
                a.add(@as(c_int, @intCast(c)));
                a.add(exact_from);
                a.add(mq);
                a.add(mk);
                const cfg: cuda.Config = .{
                    .grid = .{ .x = @intCast((rows + rows_cta_v17 - 1) / rows_cta_v17), .y = @intCast((blocks + c - 1) / c), .z = 1 },
                    .block = .{ .x = threads_v17 },
                    .shared = smem_v17,
                };
                try cuda.launch.launch(fh, cfg, stream, &a);
                return;
            }
        }
        if (t.v17_qsa_blk16 and rows >= 16 and blocks > 0) {
            if (t.f_bf16_blk16) |fb16| {
                const mq = try rowsMap(t.enc, iq, rows * wt.index_heads, @intCast(rows_cta_v17 * 4));
                const mk = try rowsMap(t.enc, pooled, blocks, 128);
                const c = chunkV17(rows, blocks, t.sms);
                var a: cuda.Args = .{};
                a.add(pos);
                a.add(sc);
                a.add(@as(c_int, @intCast(nb)));
                a.add(@as(c_int, @intCast(rows)));
                a.add(@as(c_int, @intCast(c)));
                a.add(mq);
                a.add(mk);
                const cfg: cuda.Config = .{
                    .grid = .{ .x = @intCast((rows + rows_cta_v17 - 1) / rows_cta_v17), .y = @intCast((blocks + c - 1) / c), .z = 1 },
                    .block = .{ .x = threads_v17 },
                    .shared = smem_v17,
                };
                try cuda.launch.launch(fb16, cfg, stream, &a);
                return;
            }
        }
        if (t.v17_fused_topk and rows > 0 and blocks > 0) {
            if (t.f_bf16_v17) |fv| {
                storePendingV17(.{
                    .stream_handle = @intFromPtr(stream.handle),
                    .enc = t.enc,
                    .f_v17 = fv,
                    .sms = t.sms,
                    .iq = iq,
                    .pooled = pooled,
                    .pos = pos,
                    .sc = sc,
                    .nb = nb,
                    .rows = rows,
                    .blocks = blocks,
                });
                return;
            }
        }
        const fb = t.f_bf16 orelse return error.MissingThorScoresBf16;
        return t.runFn(fb, stream, iq, pooled, pos, sc, nb, rows, blocks);
    }
};

test "TF_THOR_SCORES: on by default, only 0 turns it off" {
    try std.testing.expect(wanted(null));
    try std.testing.expect(wanted("1"));
    try std.testing.expect(!wanted("0"));
    try std.testing.expect(!divWanted(null));
    try std.testing.expect(divWanted("1"));
    try std.testing.expect(!bf16Wanted(null, null));
    try std.testing.expect(bf16Wanted("1", null));
    try std.testing.expect(bf16Wanted(null, "1"));
    try std.testing.expect(!bf16Wanted("0", "1"));
}

test "the shared bytes fit one CTA on an sm_110 multiprocessor (227 KiB a block, 1 KiB reserved)" {
    try std.testing.expectEqual(@as(u32, 196720), smem);
    try std.testing.expect(smem + 1024 <= 227 * 1024 and rows_cta * 4 == 256);
}

test "a call's CTAs: about one wave on 20 multiprocessors, every block in a range, ranges whole steps" {
    // a 256-row call at 32k (8,192 blocks): 4 groups x 5 ranges of 13 steps (the last 12)
    try std.testing.expectEqual(@as(usize, 13 * 128), chunk(256, 8192, 20));
    for ([_]usize{ 1, 127, 128, 129, 600, 2048, 8192, 32768 }) |blocks| for ([_]usize{ 1, 64, 65, 200, 256 }) |rows| {
        const c = chunk(rows, blocks, 20);
        const groups = (rows + rows_cta - 1) / rows_cta;
        try std.testing.expect(c % step == 0 and c > 0);
        try std.testing.expect(groups * ((blocks + c - 1) / c) <= 20 + groups); // at most one range a group past a wave
    };
    // 512 rows (8 groups) and 1024 rows (16 groups) at 32k (8192 blocks) hit exact 20-SM wave multiples (40 and 80 CTAs).
    const c512 = chunk(512, 8192, 20);
    try std.testing.expectEqual(@as(usize, 13 * 128), c512);
    try std.testing.expectEqual(@as(usize, 40), 8 * ((8192 + c512 - 1) / c512));
    const c1024 = chunk(1024, 8192, 20);
    try std.testing.expectEqual(@as(usize, 13 * 128), c1024);
    try std.testing.expectEqual(@as(usize, 80), 16 * ((8192 + c1024 - 1) / c1024));
}
