//! Row-invariant Metal dispatch contract and bit-exact FP32 reference evaluator for batched DFlash2 verify.
const std = @import("std");
const packer = @import("packer.zig");
const row_meta = @import("row_meta.zig");

pub const fixed_k_tile: u32 = 32;
pub const fixed_kv_tile: u32 = 16;
pub const fixed_split_k: u32 = 1;
pub const fixed_threadgroup_x: u32 = 32;

pub const ContractError = error{
    BatchDependentSplitK,
    NonFixedKTile,
    NonFixedKvTile,
    NonUnitSplitK,
    EmptyBatch,
    InvalidGrid,
    InvalidWeights,
    InvalidKvPool,
    GeometryMismatch,
    OutputBufferTooSmall,
    ExtentOverflow,
    OutOfMemory,
};

/// `ceil(n / d)` widened to u64 and narrowed back checked: no rounding addition can wrap.
pub fn ceilDiv(n: u32, d: u32) ContractError!u32 {
    if (d == 0) return error.InvalidGrid;
    return std.math.cast(u32, std.math.divCeil(u64, n, d) catch unreachable) orelse error.ExtentOverflow;
}

/// The product of `factors` as usize, or ExtentOverflow when it does not fit.
pub fn extent(factors: []const u64) ContractError!usize {
    var total: u64 = 1;
    for (factors) |f| total = std.math.mul(u64, total, f) catch return error.ExtentOverflow;
    return std.math.cast(usize, total) orelse error.ExtentOverflow;
}

pub const Faults = struct {
    batch_dependent_split_k: bool = false,
    wrong_causal_offset: i32 = 0,
    shared_readback_slot: bool = false,
};

pub const DispatchGrid = struct {
    grid_rows: u32,
    grid_vocab_tiles: u32,
    threadgroup_x: u32,
};

pub const DispatchPlan = struct {
    k_tile: u32 = fixed_k_tile,
    kv_tile: u32 = fixed_kv_tile,
    split_k: u32 = fixed_split_k,
    batch_dependent_split_k: bool = false,
    total_rows: u32,
    stream_count: u8,
    attn_grid: DispatchGrid,
    head_grid: DispatchGrid,

    pub fn build(batch: *const packer.PackedBatch, faults: Faults) ContractError!DispatchPlan {
        if (batch.row_count == 0 or batch.stream_count == 0) return error.EmptyBatch;
        const split: u32 = if (faults.batch_dependent_split_k and batch.row_count >= 4) 3 else fixed_split_k;
        const vocab_tiles = try ceilDiv(batch.geometry.vocab, fixed_threadgroup_x);
        return .{
            .k_tile = fixed_k_tile,
            .kv_tile = fixed_kv_tile,
            .split_k = split,
            .batch_dependent_split_k = faults.batch_dependent_split_k,
            .total_rows = batch.row_count,
            .stream_count = batch.stream_count,
            .attn_grid = .{
                .grid_rows = batch.row_count,
                .grid_vocab_tiles = batch.geometry.q_heads,
                .threadgroup_x = fixed_threadgroup_x,
            },
            .head_grid = .{
                .grid_rows = batch.row_count,
                .grid_vocab_tiles = vocab_tiles,
                .threadgroup_x = fixed_threadgroup_x,
            },
        };
    }
};

/// Validates that a Metal dispatch plan satisfies every row-invariant arithmetic rule.
pub fn validateContract(plan: DispatchPlan) ContractError!void {
    if (plan.total_rows == 0 or plan.stream_count == 0) return error.EmptyBatch;
    if (plan.batch_dependent_split_k) return error.BatchDependentSplitK;
    if (plan.split_k != fixed_split_k) return error.NonUnitSplitK;
    if (plan.k_tile != fixed_k_tile) return error.NonFixedKTile;
    if (plan.kv_tile != fixed_kv_tile) return error.NonFixedKvTile;
    if (plan.attn_grid.grid_rows != plan.total_rows or plan.head_grid.grid_rows != plan.total_rows) {
        return error.InvalidGrid;
    }
    if (plan.attn_grid.threadgroup_x != fixed_threadgroup_x or plan.head_grid.threadgroup_x != fixed_threadgroup_x) {
        return error.InvalidGrid;
    }
}

pub const ModelWeights = struct {
    geo: packer.Geometry,
    embed: []const f32,
    wq: []const f32,
    wk: []const f32,
    wv: []const f32,
    rms_weight: []const f32,
    lm_head: []const f32,
    rms_eps: f32 = 1e-5,

    pub fn validate(self: *const ModelWeights) ContractError!void {
        self.geo.check() catch return error.InvalidWeights;
        const g = self.geo;
        const table = try extent(&.{ g.vocab, g.hidden });
        const square = try extent(&.{ g.hidden, g.hidden });
        const kv_proj = try extent(&.{ g.kv_heads, g.head_dim, g.hidden });
        if (self.embed.len != table) return error.InvalidWeights;
        if (self.wq.len != square) return error.InvalidWeights;
        if (self.wk.len != kv_proj) return error.InvalidWeights;
        if (self.wv.len != kv_proj) return error.InvalidWeights;
        if (self.rms_weight.len != g.hidden) return error.InvalidWeights;
        if (self.lm_head.len != table) return error.InvalidWeights;
    }
};

pub const PagedKvPool = struct {
    geo: packer.Geometry,
    num_pages: u32,
    k_pages: []const f32,
    v_pages: []const f32,

    pub fn validate(self: *const PagedKvPool) ContractError!void {
        self.geo.check() catch return error.InvalidKvPool;
        const g = self.geo;
        const expected = try extent(&.{ self.num_pages, g.page_tokens, g.kv_heads, g.head_dim });
        if (self.k_pages.len != expected or self.v_pages.len != expected) return error.InvalidKvPool;
    }

    pub fn sliceKey(self: *const PagedKvPool, page_id: u32, in_page: u32, kv_head: u32) ContractError![]const f32 {
        return self.slice(self.k_pages, page_id, in_page, kv_head);
    }

    pub fn sliceVal(self: *const PagedKvPool, page_id: u32, in_page: u32, kv_head: u32) ContractError![]const f32 {
        return self.slice(self.v_pages, page_id, in_page, kv_head);
    }

    /// One head's vector, refused unless page, row and head lie inside the pool and the slice inside `pages`.
    fn slice(self: *const PagedKvPool, pages: []const f32, page_id: u32, in_page: u32, kv_head: u32) ContractError![]const f32 {
        const g = self.geo;
        if (page_id >= self.num_pages or in_page >= g.page_tokens or kv_head >= g.kv_heads) return error.InvalidKvPool;
        const row = std.math.add(usize, try extent(&.{ page_id, g.page_tokens }), in_page) catch return error.ExtentOverflow;
        const head = std.math.add(usize, try extent(&.{ row, g.kv_heads }), kv_head) catch return error.ExtentOverflow;
        const base = try extent(&.{ head, g.head_dim });
        const end = std.math.add(usize, base, g.head_dim) catch return error.ExtentOverflow;
        if (end > pages.len) return error.InvalidKvPool;
        return pages[base..end];
    }
};

fn dotFixedKTile(lhs: []const f32, rhs: []const f32, split_two: bool) f32 {
    if (!split_two) {
        var total: f32 = 0.0;
        var k: usize = 0;
        while (k < lhs.len) : (k += fixed_k_tile) {
            const end = @min(k + fixed_k_tile, lhs.len);
            var tile_acc: f32 = 0.0;
            var j = k;
            while (j < end) : (j += 1) {
                tile_acc += lhs[j] * rhs[j];
            }
            total += tile_acc;
        }
        return total;
    }
    const s1 = lhs.len / 3;
    const s2 = (lhs.len * 2) / 3;
    var p0: f32 = 0.0;
    var p1: f32 = 0.0;
    var p2: f32 = 0.0;
    for (0..s1) |i| p0 += lhs[i] * rhs[i];
    for (s1..s2) |i| p1 += lhs[i] * rhs[i];
    for (s2..lhs.len) |i| p2 += lhs[i] * rhs[i];
    return (p0 + p1) + p2;
}

fn evalOneRow(
    a: std.mem.Allocator,
    weights: *const ModelWeights,
    pool: *const PagedKvPool,
    row: packer.PackedRow,
    span: packer.RequestSpan,
    page_table: []const u32,
    window_k: []const f32,
    window_v: []const f32,
    split_two: bool,
    causal_delta: i32,
    out_logits: []f32,
) ContractError!void {
    const g = weights.geo;
    const h: usize = g.hidden;
    const hd: usize = g.head_dim;
    const qh: usize = g.q_heads;
    const kh: usize = g.kv_heads;
    const group_size: usize = qh / kh;
    const kv_dim: usize = kh * hd;

    const emb = weights.embed[@as(usize, row.token_id) * h .. (@as(usize, row.token_id) + 1) * h];
    const q_buf = try a.alloc(f32, h);
    defer a.free(q_buf);
    for (0..h) |o| {
        q_buf[o] = dotFixedKTile(emb, weights.wq[o * h .. (o + 1) * h], split_two);
    }

    const attn_out = try a.alloc(f32, h);
    defer a.free(attn_out);
    @memset(attn_out, 0.0);

    const raw_limit: i64 = @as(i64, row.causal_limit) + @as(i64, causal_delta);
    const max_possible: i64 = @as(i64, span.kv_len) + @as(i64, row.row_in_stream) + 1;
    const eff_limit = std.math.cast(u32, @max(@as(i64, 1), @min(raw_limit, max_possible))) orelse return error.ExtentOverflow;
    const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(hd)));

    for (0..qh) |head| {
        const kv_h = head / group_size;
        const q_head = q_buf[head * hd .. (head + 1) * hd];
        const o_head = attn_out[head * hd .. (head + 1) * hd];

        var running_max: f32 = -std.math.inf(f32);
        var running_sum: f32 = 0.0;

        var tile_start: u64 = 0;
        while (tile_start < eff_limit) : (tile_start += fixed_kv_tile) {
            const tile_end: u32 = @intCast(@min(tile_start + fixed_kv_tile, eff_limit));
            var scores: [fixed_kv_tile]f32 = undefined;
            var tile_max: f32 = -std.math.inf(f32);

            var t: u32 = @intCast(tile_start);
            while (t < tile_end) : (t += 1) {
                const k_vec = try keyVecAt(pool, span, page_table, window_k, kv_dim, hd, kv_h, t);
                var qk: f32 = 0.0;
                for (0..hd) |d| qk += q_head[d] * k_vec[d];
                const s = qk * scale;
                scores[t - tile_start] = s;
                if (s > tile_max) tile_max = s;
            }

            const new_max = @max(running_max, tile_max);
            const rescale = if (running_sum == 0.0) 0.0 else @exp(running_max - new_max);
            running_sum *= rescale;
            for (0..hd) |d| o_head[d] *= rescale;

            var tile_sum: f32 = 0.0;
            t = @intCast(tile_start);
            while (t < tile_end) : (t += 1) {
                const w = @exp(scores[t - tile_start] - new_max);
                tile_sum += w;
                const v_vec = try valVecAt(pool, span, page_table, window_v, kv_dim, hd, kv_h, t);
                for (0..hd) |d| o_head[d] += w * v_vec[d];
            }
            running_sum += tile_sum;
            running_max = new_max;
        }

        const inv_l = 1.0 / running_sum;
        for (0..hd) |d| o_head[d] = o_head[d] * inv_l + emb[head * hd + d];
    }

    var sq_sum: f32 = 0.0;
    var k: usize = 0;
    while (k < h) : (k += fixed_k_tile) {
        const end = @min(k + fixed_k_tile, h);
        var tile_sq: f32 = 0.0;
        for (k..end) |j| tile_sq += attn_out[j] * attn_out[j];
        sq_sum += tile_sq;
    }
    const inv_rms = 1.0 / @sqrt(sq_sum / @as(f32, @floatFromInt(h)) + weights.rms_eps);
    for (0..h) |j| attn_out[j] = attn_out[j] * inv_rms * weights.rms_weight[j];

    for (0..g.vocab) |v_idx| {
        const w_row = weights.lm_head[v_idx * h .. (v_idx + 1) * h];
        out_logits[v_idx] = dotFixedKTile(attn_out, w_row, split_two);
    }
}

fn keyVecAt(
    pool: *const PagedKvPool,
    span: packer.RequestSpan,
    page_table: []const u32,
    window_k: []const f32,
    kv_dim: usize,
    hd: usize,
    kv_h: usize,
    t: u32,
) ContractError![]const f32 {
    if (t < span.kv_len) {
        const page = page_table[t / pool.geo.page_tokens];
        const in_page = t % pool.geo.page_tokens;
        return pool.sliceKey(page, in_page, @intCast(kv_h));
    }
    const base = try extent(&.{ t - span.kv_len, kv_dim }) + kv_h * hd;
    if (base + hd > window_k.len) return error.InvalidKvPool;
    return window_k[base .. base + hd];
}

fn valVecAt(
    pool: *const PagedKvPool,
    span: packer.RequestSpan,
    page_table: []const u32,
    window_v: []const f32,
    kv_dim: usize,
    hd: usize,
    kv_h: usize,
    t: u32,
) ContractError![]const f32 {
    if (t < span.kv_len) {
        const page = page_table[t / pool.geo.page_tokens];
        const in_page = t % pool.geo.page_tokens;
        return pool.sliceVal(page, in_page, @intCast(kv_h));
    }
    const base = try extent(&.{ t - span.kv_len, kv_dim }) + kv_h * hd;
    if (base + hd > window_v.len) return error.InvalidKvPool;
    return window_v[base .. base + hd];
}

/// Evaluates an entire ragged verify batch with fixed-tile row-invariant arithmetic.
pub fn evalBatch(
    a: std.mem.Allocator,
    weights: *const ModelWeights,
    pool: *const PagedKvPool,
    batch: *const packer.PackedBatch,
    faults: Faults,
    out_logits: []f32,
) ContractError!void {
    try weights.validate();
    try pool.validate();
    if (!std.meta.eql(batch.geometry, weights.geo) or !std.meta.eql(batch.geometry, pool.geo)) {
        return error.GeometryMismatch;
    }
    const vocab: usize = weights.geo.vocab;
    if (out_logits.len < try extent(&.{ batch.row_count, vocab })) return error.OutputBufferTooSmall;
    const plan = try DispatchPlan.build(batch, faults);
    if (!faults.batch_dependent_split_k and faults.wrong_causal_offset == 0 and !faults.shared_readback_slot) {
        try validateContract(plan);
    }

    const h: usize = weights.geo.hidden;
    const kv_dim: usize = @as(usize, weights.geo.kv_heads) * weights.geo.head_dim;
    const split_two = plan.split_k > 1;

    for (batch.activeSpans()) |span| {
        const page_table = batch.pageTableFor(span);
        const window = try extent(&.{ span.row_count, kv_dim });
        const win_k = try a.alloc(f32, window);
        defer a.free(win_k);
        const win_v = try a.alloc(f32, window);
        defer a.free(win_v);

        var r: u32 = 0;
        while (r < span.row_count) : (r += 1) {
            const row = batch.rows[span.row_start + r];
            const emb = weights.embed[@as(usize, row.token_id) * h .. (@as(usize, row.token_id) + 1) * h];
            for (0..kv_dim) |o| {
                win_k[@as(usize, r) * kv_dim + o] = dotFixedKTile(emb, weights.wk[o * h .. (o + 1) * h], split_two);
                win_v[@as(usize, r) * kv_dim + o] = dotFixedKTile(emb, weights.wv[o * h .. (o + 1) * h], split_two);
            }
        }

        r = 0;
        while (r < span.row_count) : (r += 1) {
            const row_idx = span.row_start + r;
            const row = batch.rows[row_idx];
            const dst = out_logits[@as(usize, row_idx) * vocab .. (@as(usize, row_idx) + 1) * vocab];
            try evalOneRow(a, weights, pool, row, span, page_table, win_k, win_v, split_two, faults.wrong_causal_offset, dst);
        }
    }
}

/// Evaluates a single request solo under the exact same row-invariant fixed-tile contract.
pub fn evalSolo(
    a: std.mem.Allocator,
    weights: *const ModelWeights,
    pool: *const PagedKvPool,
    req: packer.RequestSpec,
    max_metal_buffer_bytes: u64,
    out_logits: []f32,
) !void {
    var solo_batch = try packer.pack(a, weights.geo, &.{req}, max_metal_buffer_bytes);
    defer solo_batch.deinit(a);
    try evalBatch(a, weights, pool, &solo_batch, .{}, out_logits);
}

/// Clean-room Metal Shading Language contract kernels enforcing fixed K=32 and KV=16 tiles with split-K=1.
pub const msl_contract_source: []const u8 =
    \\#include <metal_stdlib>
    \\using namespace metal;
    \\constant constexpr uint K_TILE = 32;
    \\constant constexpr uint KV_TILE = 16;
    \\constant constexpr uint SPLIT_K = 1;
    \\
++ row_meta.msl_declaration ++ "\n" ++
    \\kernel void tf_batched_dflash2_paged_attn(
    \\    device const float* q [[buffer(0)]],
    \\    device const float* k_pool [[buffer(1)]],
    \\    device const float* v_pool [[buffer(2)]],
    \\    device const uint* page_tables [[buffer(3)]],
    \\    device const RowMeta* rows [[buffer(4)]],
    \\    device float* out [[buffer(5)]],
    \\    constant uint& head_dim [[buffer(6)]],
    \\    constant uint& kv_heads [[buffer(7)]],
    \\    constant uint& page_tokens [[buffer(8)]],
    \\    uint2 gid [[thread_position_in_grid]]) {
    \\    RowMeta m = rows[gid.y];
    \\    uint limit = m.causal_limit;
    \\    for (uint t0 = 0; t0 < limit; t0 += KV_TILE) {
    \\        uint t1 = min(t0 + KV_TILE, limit);
    \\        for (uint t = t0; t < t1; ++t) {
    \\            uint page = page_tables[m.page_off + (t / page_tokens)];
    \\            (void)page;
    \\        }
    \\    }
    \\    (void)q; (void)k_pool; (void)v_pool; (void)out; (void)head_dim; (void)kv_heads;
    \\}
    \\kernel void tf_batched_dflash2_lm_head(
    \\    device const float* hidden [[buffer(0)]],
    \\    device const float* weight [[buffer(1)]],
    \\    device float* logits [[buffer(2)]],
    \\    constant uint& hidden_dim [[buffer(3)]],
    \\    constant uint& vocab_size [[buffer(4)]],
    \\    uint2 gid [[thread_position_in_grid]]) {
    \\    if (gid.x >= vocab_size) return;
    \\    device const float* x = hidden + gid.y * hidden_dim;
    \\    device const float* w = weight + gid.x * hidden_dim;
    \\    float total = 0.0f;
    \\    for (uint k0 = 0; k0 < hidden_dim; k0 += K_TILE) {
    \\        uint k1 = min(k0 + K_TILE, hidden_dim);
    \\        float tile_acc = 0.0f;
    \\        for (uint k = k0; k < k1; ++k) tile_acc += x[k] * w[k];
    \\        total += tile_acc;
    \\    }
    \\    logits[gid.y * vocab_size + gid.x] = total;
    \\}
;
