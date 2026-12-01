//! Pure host geometry and ABI declarations for Inkling 2 Mini Metal attention.
const std = @import("std");

pub const head_dim = 128;
pub const d_rel = 16;
pub const extent = 1024;
pub const tile_keys = 64;
pub const sliding_chunk = 32;
pub const global_chunk = 16384;
pub const global_sub = 1024;
pub const subs = global_chunk / global_sub;
pub const split_rows = 64;
pub const prompt_pairs = 128;
pub const prompt_threads = 256;
pub const prefill_m5u_pairs = 64;
pub const prefill_m5u_threads = 128;
pub const decode_threads = 192;
pub const decode_row_block = 2;
pub const decode_min_chunk = 32;
pub const decode_tile_keys = 32;
pub const decode_cap_pos: u32 = 4096;
pub const decode_base_stride: u32 = 64;
pub const decode_chunk_min_cap: u32 = 64;
pub const max_decode_stride: u32 = 1024;
pub const merge_threads = head_dim;
pub const rel_table_threads = 256;
pub const max_slots = 8;
pub const max_kv_targets = 64;
pub const max_batched_segments = 64;
pub const gqa3_threads = 32;
pub const gqa3_direct_threads = 128;
pub const direct_max_chunks: u32 = 33;
pub const direct_small_row_chunks: u32 = 8;
pub const direct_min_rows_wide: u32 = 4;

pub const Seg = extern struct { row0: i32, n: i32, p0: i32, pad: i32 = 0, off: i64 };
pub const BatchedSeg = extern struct { k_cache: u64, v_cache: u64, row0: i32, n: i32, p0: i32, ring: u32 };
pub const SlotMeta = extern struct { ring: u32, chunk: u32, chunk_max: u32 = 0, pad1: u32 = 0 };
pub const PrepArgs = extern struct {
    heads: u32,
    kv_heads: u32,
    ring: u32,
    global: u32,
    qk_clip: f32,
    rel_clip: f32,
    floor_pos: f32,
    alpha: f32,
    eps: f32,
};
pub const PrepSlotsArgs = extern struct {
    heads: u32,
    kv_heads: u32,
    global: u32,
    n_slots: u32,
    rings: [max_slots]u32,
    qk_clip: f32,
    rel_clip: f32,
    floor_pos: f32,
    alpha: f32,
    eps: f32,
};
pub const AttnArgs = extern struct {
    heads: u32,
    kv_heads: u32,
    ring: u32,
    window: u32,
    chunk: u32,
    c0: u32,
    chunks: u32,
    scale: f32,
    rows: u32,
    chunk_max: u32 = 0,
};
pub const AttnSlotsArgs = extern struct {
    heads: u32,
    kv_heads: u32,
    window: u32,
    c0: u32,
    chunks: u32,
    n_slots: u32,
    scale: f32,
    rows: u32,
    slots: [max_slots]SlotMeta,
};
pub const MergeArgs = extern struct { heads: u32, window: u32, chunk: u32, c0: u32, chunks: u32, subs: u32 = 1, chunk_max: u32 = 0 };
pub const w4_min_keys: u32 = 4096;
pub const PromptArgs = extern struct { heads: u32, kv_heads: u32, ring: u32, window: u32 = 0, chunk: u32, c0: u32, chunks: u32, scale: f32 };
pub const SwaPromptArgs = extern struct { heads: u32, kv_heads: u32, ring: u32, window: u32 = 0, chunk: u32, c0: u32, chunks: u32, scale: f32, persist_lo: u32, swa_stride: u32, pad0: u32 = 0, pad1: u32 = 0 };
pub const RelTableFromRawArgs = extern struct {
    heads: u32,
    global: u32,
    rel_clip: f32,
    floor_pos: f32,
    alpha: f32,
};
pub const RelTableFromRawV4Args = extern struct {
    rows: u32,
    heads: u32,
    global: u32,
    rel_clip: f32,
    floor_pos: f32,
    alpha: f32,
};
pub const rel_table_v4_threads: usize = 128;
pub const KvTarget = extern struct {
    kc: u64,
    vc: u64,
    row0: u32,
    ring: u32,
};
pub const StaticKvConvPrepArgs = extern struct {
    heads: u32,
    kv_heads: u32,
    global: u32,
    write_rel: u32,
    n_segs: u32,
    qk_clip: f32,
    rel_clip: f32,
    floor_pos: f32,
    alpha: f32,
    eps: f32,
};
comptime {
    if (@sizeOf(Seg) != 24 or @sizeOf(PrepArgs) != 36 or @sizeOf(AttnArgs) != 40) @compileError("Inkling attention ABI drift");
    if (@sizeOf(MergeArgs) != 28 or @sizeOf(PromptArgs) != 32 or @sizeOf(SwaPromptArgs) != 48) @compileError("Inkling prompt ABI drift");
    if (@sizeOf(SlotMeta) != 16 or @sizeOf(PrepSlotsArgs) != 68 or @sizeOf(AttnSlotsArgs) != 160 or @offsetOf(AttnSlotsArgs, "slots") != 32) @compileError("Inkling slots ABI drift");
    if (@sizeOf(RelTableFromRawArgs) != 20 or @sizeOf(RelTableFromRawV4Args) != 24 or @sizeOf(KvTarget) != 24 or @sizeOf(StaticKvConvPrepArgs) != 40) @compileError("Inkling attention prep fuse ABI drift");
    if (max_kv_targets * @sizeOf(KvTarget) > 4096) @compileError("Inkling KvTarget setBytes exceeds 4 KiB");
    if (@sizeOf(BatchedSeg) != 32 or max_batched_segments * @sizeOf(BatchedSeg) > 4096) @compileError("Inkling BatchedSeg ABI drift");
}

/// Whether TF_INK_FUSE_KV_CONV_PREP can fuse static KV short-conv with Q/K/V prep for this visit.
pub fn canFuseKvConvPrep(enabled: bool, is_static: bool, n_segs: usize, total_rows: usize, window_rows: usize, is_ordered: bool) bool {
    return enabled and is_static and (n_segs > 1 or total_rows <= window_rows) and !is_ordered and n_segs > 0 and n_segs <= max_kv_targets;
}

pub const Layer = struct {
    window: u32,
    ring: u32,
    chunk: u32,
    tau: bool,
    pub fn sliding(window: u32, rows: u32) Layer {
        return .{ .window = window, .ring = ringFor(window, rows), .chunk = sliding_chunk, .tau = false };
    }
    pub fn global(capacity: u32) Layer {
        return .{ .window = 0, .ring = @intCast(std.mem.alignForward(usize, capacity, tile_keys)), .chunk = globalChunk(capacity), .tau = true };
    }
    pub fn cacheBytes(l: Layer, kv: usize) usize {
        return @as(usize, l.ring) * kv * head_dim * 2;
    }
};
pub const Prep = struct { qk_clip: f32 = 22.627416997969522, rel_clip: f32 = 8, floor: f32 = 8192, alpha: f32 = 0.1, eps: f32 = 1e-6 };
pub const Rows = struct { rows: u32, heads: u32 = 24, kv_heads: u32 = 8, last_pos: u32, streams: u32 = 1 };

/// The fewest keys a slot that fit `capacity` in 64 slots; any whole number of 1,024-key folds gives the same bits.
pub fn globalChunk(capacity: u32) u32 {
    var chunk: u32 = global_sub;
    while (@as(u64, chunk) * 64 < capacity and chunk < global_chunk) chunk *= 2;
    return chunk;
}

/// Adaptive per-row split-KV chunk size for global decode saturating cores across all context lengths.
pub fn decodeChunk(last_pos: usize, stride: u32) u32 {
    return decodeChunkCapped(last_pos, stride, 0);
}

/// Global decode split-KV chunk size with an optional ceiling applied at pos >= 4096 while fitting within stride.
pub fn decodeChunkCapped(last_pos: usize, stride: u32, chunk_max: u32) u32 {
    std.debug.assert(stride > 0);
    const base_cap: u32 = if (chunk_max > 0) @min(stride, decode_base_stride) else stride;
    var chunk: u32 = decode_min_chunk;
    while (chunk < global_chunk and last_pos / chunk >= base_cap) chunk *= 2;
    if (chunk_max > 0 and last_pos >= decode_cap_pos and chunk > chunk_max) chunk = chunk_max;
    while (chunk < global_chunk and last_pos / chunk >= stride) chunk *= 2;
    return chunk;
}

/// Upper bound on active global decode chunks across every position 0..=max_pos for grid trimming.
pub fn activeGlobalChunks(max_pos: usize, stride: u32, chunk_max: u32) u32 {
    std.debug.assert(stride > 0);
    if (chunk_max == 0) return stride;
    const cap_need: usize = max_pos / chunk_max + 1;
    return @intCast(@min(@as(usize, stride), @max(@as(usize, decode_base_stride), cap_need)));
}

pub fn ringFor(window: u32, rows: u32) u32 {
    return @intCast(std.mem.alignForward(usize, @as(usize, window) + rows - 1, tile_keys));
}
pub fn chunks(last_pos: usize, chunk: u32) u32 {
    return @intCast(last_pos / chunk + 1);
}
pub fn slotsFor(l: Layer, context: usize) u32 {
    if (l.window > 0) return (l.window - 1) / l.chunk + 2;
    if (l.chunk == 0) return chunks(context - 1, global_chunk);
    return chunks(context - 1, l.chunk);
}
pub fn split(r: Rows, stride: u32, slots: usize) bool {
    return r.rows <= split_rows and @as(usize, r.rows) * r.heads * stride * subs <= slots;
}
pub fn usePrompt(r: Rows, l: Layer, stride: u32, slots: usize) bool {
    if (r.streams != 1) return false;
    if (l.window > 0) return r.rows > split_rows or slotsFor(l, @as(usize, r.last_pos) + 1) > stride;
    return !split(r, stride, slots);
}
pub fn partialSlot(l: Layer, c: usize, pos: usize) ?usize {
    const lo = if (l.window > 0) (pos + 1) -| l.window else 0;
    if (c < lo / l.chunk or c > pos / l.chunk) return null;
    return c - lo / l.chunk;
}
pub fn tableBytes(rows: usize, heads: u32) usize {
    return rows * heads * extent * 2;
}
pub fn partialBytes(rows: usize, heads: u32, n_chunks: u32) usize {
    return rows * heads * n_chunks * (head_dim * 4 + 8);
}

pub fn useGqa3(r: Rows) bool {
    return r.kv_heads > 0 and r.heads == 3 * r.kv_heads;
}

pub fn rowActiveChunks(pos: u32, window: u32, layer_chunk: u32, stride: u32, chunk_max: u32) u32 {
    if (window > 0) {
        const lo: u32 = if (pos + 1 > window) pos + 1 - window else 0;
        return pos / layer_chunk - lo / layer_chunk + 1;
    }
    const c = decodeChunkCapped(pos, stride, chunk_max);
    return pos / c + 1;
}

pub fn segActiveChunks(pos0: u32, rows: u32, window: u32, layer_chunk: u32, stride: u32, chunk_max: u32) u32 {
    var best: u32 = 1;
    for (0..rows) |i| {
        const pos = pos0 + @as(u32, @intCast(i));
        best = @max(best, rowActiveChunks(pos, window, layer_chunk, stride, chunk_max));
    }
    return @min(best, stride);
}

pub const DirectMode = enum { none, direct1, direct4 };

/// Selects 0-ULP single-pass direct GQA3 attention (0B-TG 1-chunk or 6.1KB-TG 4-SG wave-folded).
pub fn directMode(total_rows: u32, max_chunks: u32, heads: u32, kv_heads: u32) DirectMode {
    if (total_rows == 0 or max_chunks == 0 or kv_heads == 0 or heads != 3 * kv_heads) return .none;
    if (max_chunks == 1) return .direct1;
    if (max_chunks <= direct_max_chunks and (total_rows >= direct_min_rows_wide or max_chunks <= direct_small_row_chunks)) return .direct4;
    return .none;
}

pub const BatchedSegSpec = struct {
    rows: u32,
    pos0: u32,
    last_pos: u32,
    layer: Layer,
};

pub const BatchedLaunch = struct {
    total_rows: u32,
    window: u32,
    chunk: u32,
    tau: bool,
    max_chunks: u32,
    grid: [3]u32,
    threads: u32,
    merge_grid: [3]u32,
};

/// Plans one batched GQA 3:1 decode launch when >= 2 segments share window/tau (and chunk for sliding).
pub fn planBatched(segs: []const BatchedSegSpec, heads: u32, kv_heads: u32, stride: u32, chunk_max: u32) ?BatchedLaunch {
    if (segs.len < 2 or segs.len > max_batched_segments or stride == 0) return null;
    if (!useGqa3(.{ .rows = 1, .heads = heads, .kv_heads = kv_heads, .last_pos = 0 })) return null;
    const first = segs[0].layer;
    var total_rows: u32 = 0;
    var max_chunks: u32 = 0;
    for (segs) |seg| {
        if (seg.rows == 0 or seg.layer.ring == 0) return null;
        if (seg.layer.window != first.window or seg.layer.tau != first.tau) return null;
        if (first.window > 0 and seg.layer.chunk != first.chunk) return null;
        const need = slotsFor(seg.layer, @as(usize, seg.last_pos) + 1);
        if (need > stride) return null;
        const act = segActiveChunks(seg.pos0, seg.rows, seg.layer.window, seg.layer.chunk, stride, chunk_max);
        if (act == 0 or act > stride) return null;
        total_rows += seg.rows;
        max_chunks = @max(max_chunks, act);
    }
    return .{
        .total_rows = total_rows,
        .window = first.window,
        .chunk = if (first.window == 0) 0 else first.chunk,
        .tau = first.tau,
        .max_chunks = max_chunks,
        .grid = .{ total_rows * kv_heads, max_chunks, 1 },
        .threads = gqa3_threads,
        .merge_grid = .{ total_rows * heads, 1, 1 },
    };
}

pub const Path = enum { decode, decode_gqa, prompt };
pub const AttendOpts = struct { decode_chunk_max: u32 = 0, prefill_m5u: bool = false, prefill_w4: bool = false, gqa3: bool = false };
pub const Launch = struct { path: Path, grid: [3]u32, threads: u32, merge_grid: [3]u32, partials_rh: u32, subs: u32 = 1, w4_sub: bool = false };
pub fn attend(r: Rows, l: Layer, stride: u32, slots: usize) error{Inkling2Partials}!Launch {
    return attendWith(r, l, stride, slots, .{});
}
pub fn attendWith(r: Rows, l: Layer, stride: u32, slots: usize, opts: AttendOpts) error{Inkling2Partials}!Launch {
    const prompt = usePrompt(r, l, stride, slots);
    const need = if (prompt and l.window > 0) @as(u32, 1) else slotsFor(l, @as(usize, r.last_pos) + 1);
    if (need > stride) return error.Inkling2Partials;
    const merge_grid = [3]u32{ r.rows * r.heads, 1, 1 };
    if (prompt) {
        const use_m5u = opts.prefill_m5u or opts.prefill_w4;
        const pairs: u32 = if (use_m5u) prefill_m5u_pairs else prompt_pairs;
        const threads: u32 = if (use_m5u) prefill_m5u_threads else prompt_threads;
        const blocks = std.math.divCeil(u32, r.rows * (r.heads / r.kv_heads), pairs) catch unreachable;
        if (l.window == 0 and opts.prefill_w4 and @as(usize, r.last_pos) + 1 >= w4_min_keys and l.chunk > global_sub) {
            const total_subs = chunks(r.last_pos, global_sub);
            if (total_subs <= stride) {
                return .{ .path = .prompt, .grid = .{ blocks, r.kv_heads, total_subs }, .threads = prefill_m5u_threads, .merge_grid = merge_grid, .partials_rh = stride, .subs = l.chunk / global_sub, .w4_sub = true };
            }
        }
        const parts: u32 = if (l.window > 0) 1 else stride;
        const grid_z: u32 = if (l.window > 0) 1 else if (opts.prefill_m5u) need else parts;
        return .{ .path = .prompt, .grid = .{ blocks, r.kv_heads, grid_z }, .threads = threads, .merge_grid = merge_grid, .partials_rh = parts };
    }
    if (opts.gqa3 and useGqa3(r)) {
        const pos0: u32 = r.last_pos + 1 -| r.rows;
        const act = segActiveChunks(pos0, r.rows, l.window, l.chunk, stride, opts.decode_chunk_max);
        return .{ .path = .decode_gqa, .grid = .{ r.rows * r.kv_heads, act, 1 }, .threads = gqa3_threads, .merge_grid = merge_grid, .partials_rh = stride };
    }
    const row_blocks = std.math.divCeil(u32, r.rows, decode_row_block) catch unreachable;
    const grid_chunks: u32 = if (opts.decode_chunk_max == 0)
        stride
    else if (l.window > 0)
        @min(stride, slotsFor(l, @as(usize, r.last_pos) + 1))
    else
        activeGlobalChunks(r.last_pos, stride, opts.decode_chunk_max);
    return .{ .path = .decode, .grid = .{ r.kv_heads, grid_chunks, row_blocks }, .threads = decode_threads, .merge_grid = merge_grid, .partials_rh = stride };
}

test {
    _ = @import("attention_test.zig");
}
