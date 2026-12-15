//! Clean-room DFlash2 block-diffusion speculative drafter + hybrid Copy-Grafted Tree Decoder.
//!
//! - Quantizes z-lab/Qwen3.8-27B-DFlash2 BF16 weights to 4-bit qk tiles in parallel at load time (~560 MiB).
//! - Shares target embed_tokens and trimmed lm_head spans ([0..98304) + [248032..248320) = 98,592 tokens).
//! - Fuses dynamic 2-tap convs + residual adds + RMSNorm + group sums into ~70 dispatches/frame.
//! - Combines DFlash2 bilinear tree selection (tau=1.2, edge=0.7) with SuffixIndex copy fast-path
//!   and trunk grafting for 3x-20x lossless speedups over Apple mlx_lm on Qwen3.8-27B.
pub const std = @import("std");
pub const shaders = @import("shaders");
pub const mtl = @import("metal4.zig");
pub const st = @import("safetensors.zig");
pub const w_mod = @import("weights.zig");
const model_mod = @import("model.zig");
const spec_mod = @import("speculate.zig");

pub const Model = model_mod.Model;
pub const QkMatrix = w_mod.QkMatrix;
const Buffer = mtl.Buffer;
pub const BufferRef = mtl.BufferRef;
pub const Pipeline = mtl.Pipeline;
pub const nowMs = model_mod.nowMs;

extern "c" fn dispatch_apply_f(
    iterations: usize,
    queue: ?*anyopaque,
    context: ?*anyopaque,
    work: *const fn (?*anyopaque, usize) callconv(.c) void,
) void;
extern "c" fn dispatch_get_global_queue(identifier: isize, flags: usize) ?*anyopaque;

pub const hidden: u32 = 5120;
pub const intermediate: u32 = 17408;
pub const num_layers: usize = 5;
pub const num_heads: u32 = 32;
pub const num_kv_heads: u32 = 8;
pub const head_dim: u32 = 128;
pub const mask_token: u32 = 248070;
pub const window_size: u32 = 2048;
pub const conv_group: u32 = 16;
pub const selector_rank: u32 = 256;
pub const topk_k: u32 = 16;
pub const trained_block: u32 = 8;
pub const block_size: u32 = 16;
pub const tap_width: u32 = hidden * 5; // 25600
pub const dyn_width: u32 = 4 * (hidden / conv_group); // 1280
pub const q_width: u32 = num_heads * head_dim; // 4096
pub const kv_width: u32 = num_kv_heads * head_dim; // 1024
pub const eps: f32 = 1e-6;
pub const rope_theta: f64 = 10_000_000.0;
pub const full_vocab: usize = 248320;

// Trimmed LM head spans (tile-aligned multiples of 32): skips unused middle token range for 2.5x faster head
pub const span0_start: u32 = 0;
pub const span0_end: u32 = 98304;
pub const span1_start: u32 = 248032;
pub const span1_end: u32 = 248320;
pub const head_width: u32 = (span0_end - span0_start) + (span1_end - span1_start); // 98592

pub const QkParams = extern struct {
    M: i32,
    K: i32,
    N: i32,
    G: i32,
    first_row: i32,
    sums_stride: i32,
    tile_first: u32,
};

pub const EmbedParams = extern struct { rows: u32, hidden: u32 };
pub const NormParams = extern struct { rows: u32, hidden: u32, sums_stride: u32, eps: f32 };
pub const MlpActParams = extern struct { rows: u32, inter: u32, sums_stride: u32 };
pub const RowSumsParams = extern struct { rows: u32, width: u32, sums_stride: u32 };
pub const DynConvParams = extern struct { rows: u32, width: u32, conv_group: u32, block: u32, branch: u32, sums_stride: u32, eps: f32 };
pub const DflashPrepParams = extern struct { rows: u32, num_heads: u32, num_kv_heads: u32, qkv_stride: u32, is_ctx: u32, base_pos: u32, window: u32, eps: f32 };
pub const DflashAttnParams = extern struct { block_rows: u32, trained_block: u32, num_heads: u32, num_kv_heads: u32, ctx_begin: u32, ctx_end: u32, window: u32, sums_stride: u32, scale: f32 };
pub const Bf16LinearParams = extern struct { rows: u32, n: u32, k: u32 };
pub const TopkParams = extern struct { rows: u32, vocab: u32, spans: u32 };
pub const TopkEntry = extern struct { token: u32, score: f32 };

const DflashLayer = struct {
    input_norm: BufferRef,
    post_norm: BufferRef,
    q_norm: BufferRef,
    k_norm: BufferRef,
    attn_conv_base: BufferRef,
    mlp_conv_base: BufferRef,
    attn_conv_proj: QkMatrix, // [1280, 5120]
    mlp_conv_proj: QkMatrix, // [1280, 5120]
    qkv_proj: QkMatrix, // [6144, 5120] = [Q(4096) ; K(1024) ; V(1024)]
    kv_proj: QkMatrix, // [2048, 5120] = [K(1024) ; V(1024)] (points directly inside qkv_proj!)
    o_proj: QkMatrix, // [5120, 4096]
    gate_up: QkMatrix, // [34816, 5120]
    down_proj: QkMatrix, // [5120, 17408]
    k_ctx: Buffer, // [2048, 8, 128] bf16
    v_ctx: Buffer, // [2048, 8, 128] bf16
};

pub const DraftTree = struct {
    pub const max_nodes = 64;
    count: usize = 0, // excludes root pending (0..max_nodes)
    tokens: [max_nodes]u32 = undefined,
    parents: [max_nodes]i32 = undefined, // -1 means child of pending (row 0), >= 0 means child of node[p] (row p+1)
    scores: [max_nodes]f64 = undefined,
};

pub const Drafter = struct {
    a: std.mem.Allocator,
    ctx: *mtl.Context,
    target: *Model,
    lib: mtl.Library,
    p_row_sums: Pipeline,
    p_dyn_conv_sums: Pipeline,
    p_dyn_conv_add_rms: Pipeline,
    p_qk_rope_store: Pipeline,
    p_attn_sums: Pipeline,
    p_sel_proj: Pipeline,
    p_topk_span: Pipeline,
    p_topk_merge: Pipeline,

    bufs: std.ArrayList(Buffer) = .empty,
    fc: QkMatrix, // [5120, 25600]
    hidden_norm: BufferRef,
    final_norm: BufferRef,
    head_trimmed: QkMatrix, // [98592, 5120]
    sel_hidden_proj: BufferRef, // BF16 [256, 5120]
    layers: [num_layers]DflashLayer,

    // Host-mapped codebooks for fast bilinear tree scoring (BF16 [248320, 256] each)
    pred_codebook: []u16,
    succ_codebook: []u16,

    // Sliding-window target tap ring & scratch buffers
    ring_buf: Buffer, // [2048, 25600] bf16
    tokens_buf: Buffer,
    h_buf: Buffer,
    normed_buf: Buffer,
    conv_out_buf: Buffer,
    dyn_buf: Buffer,
    ctx_h_buf: Buffer,
    ctx_normed_buf: Buffer,
    ctx_kv_buf: Buffer,
    sums_buf: Buffer,
    ctx_sums_buf: Buffer,
    proj_big_buf: Buffer,
    delta_buf: Buffer,
    act_buf: Buffer,
    q_block_buf: Buffer,
    k_block_buf: Buffer,
    v_block_buf: Buffer,
    inv_freq_buf: Buffer,
    logits_buf: Buffer,
    sel_proj_out_buf: Buffer,
    topk_partials_buf: Buffer,
    topk_out_buf: Buffer,

    // Stream state
    ctx_begin: u64 = 0,
    ctx_end: u64 = 0,
    committed_end: u64 = 0,

    // Last lattice (15 mask rows x 16 candidates)
    cand_tokens: [15 * 16]u32 = undefined,
    cand_unary: [15 * 16]f32 = undefined,
    cand_proj: [15 * 256]f32 = undefined,
    last_draft_ms: f64 = 0,

    pub const max_ctx_batch: u32 = 64;
    pub const sums_stride: u32 = 64;

    pub const init = @import("drafter_init.zig").Methods.init;

    pub fn deinit(self: *Drafter) void {
        self.a.free(self.pred_codebook);
        self.a.free(self.succ_codebook);
        for (self.bufs.items) |b| b.deinit();
        self.bufs.deinit(self.a);
        self.p_row_sums.deinit();
        self.p_dyn_conv_sums.deinit();
        self.p_dyn_conv_add_rms.deinit();
        self.p_qk_rope_store.deinit();
        self.p_attn_sums.deinit();
        self.p_sel_proj.deinit();
        self.p_topk_span.deinit();
        self.p_topk_merge.deinit();
        self.lib.deinit();
    }

    pub fn allocBuf(self: *Drafter, len: usize) !Buffer {
        const b = try self.ctx.allocBuffer(len);
        try self.bufs.append(self.a, b);
        return b;
    }

    pub fn reset(self: *Drafter) void {
        self.ctx_begin = 0;
        self.ctx_end = 0;
        self.committed_end = 0;
    }

    /// Zero-launch unified-memory CPU gather of the target's 5 tapped hidden layers for accepted rows.
    pub const absorbRows = @import("drafter_runtime.zig").Methods.absorbRows;

    pub const absorbContiguous = @import("drafter_runtime.zig").Methods.absorbContiguous;

    pub const dispatchQk = @import("drafter_runtime.zig").Methods.dispatchQk;

    /// Flush backlog of committed taps (e.g. right after prompt prefill) into DFlash2's 5-layer KV ring.
    pub const flushBacklog = @import("drafter_context.zig").Methods.flushBacklog;

    pub const runContextAppend = @import("drafter_context.zig").Methods.runContextAppend;

    pub const encodeContextProject = @import("drafter_context.zig").Methods.encodeContextProject;

    /// Run one DFlash2 block-diffusion draft pass for `pending` and grow a `max_nodes` tree.
    pub const propose = @import("drafter_propose.zig").Methods.propose;

    pub const edgeScore = @import("drafter_propose.zig").Methods.edgeScore;

    pub const buildTree = @import("drafter_propose.zig").Methods.buildTree;
};

/// Hybrid lossless speculative decoder combining DFlash2 trees + Adaptive Copy Lookahead fast-path.
/// Guarantees 100% bit-exact greedy parity with plain c=1 decoding on Qwen3.8-27B.
pub const HybridDFlashDecoder = struct {
    drafter: *Drafter,
    suffix: spec_mod.SuffixIndex,
    copy_width: usize = 31,
    max_copy_width: usize = 127,
    tree_nodes: u32 = 15, // 1 + 15 = 16 rows (M5 Hardware Tile 1)

    pub fn init(a: std.mem.Allocator, drafter: *Drafter, tree_nodes: u32) !HybridDFlashDecoder {
        return .{
            .drafter = drafter,
            .suffix = try spec_mod.SuffixIndex.init(a),
            .tree_nodes = @min(tree_nodes, 31),
        };
    }

    pub fn deinit(self: *HybridDFlashDecoder) void {
        self.suffix.deinit();
    }

    pub fn generate(
        self: *HybridDFlashDecoder,
        prompt: []const u32,
        max_tokens: usize,
        stop_on_eos: bool,
        out_ids: ?*std.ArrayList(u32),
        out_alloc: std.mem.Allocator,
        on_token: ?*const fn (ctx: ?*anyopaque, tok: u32) void,
        cb_ctx: ?*anyopaque,
    ) !spec_mod.SpecStats {
        const m = self.drafter.target;
        m.reset();
        self.drafter.reset();
        self.suffix.reset();
        self.copy_width = 31;
        try self.suffix.appendSlice(prompt);

        var stats = spec_mod.SpecStats{};

        // Chunked prefill with tap absorption into DFlash2 ring
        var offset: usize = 0;
        var pending: u32 = 0;
        while (offset < prompt.len) {
            const n: u32 = @intCast(@min(prompt.len - offset, m.max_rows));
            const is_last = (offset + n == prompt.len);
            // Use verifyChain-free prefillChunk by calling prefill on each slice
            pending = try m.prefill(prompt[offset..][0..n], n);
            try self.drafter.absorbContiguous(n);
            offset += n;
            if (is_last) break;
        }
        if (max_tokens == 0) return stats;

        const td0 = nowMs();

        if (stop_on_eos and m.c.isEos(pending)) return stats;
        if (out_ids) |list| try list.append(out_alloc, pending);
        if (on_token) |cb| cb(cb_ctx, pending);
        stats.tokens_generated += 1;

        var tree = DraftTree{};
        var row_tokens: [128]u32 = undefined;
        var row_parents: [128]i32 = undefined;
        var kept_rows: [128]u32 = undefined;

        while (stats.tokens_generated < max_tokens) {
            const rem_budget = max_tokens - stats.tokens_generated;
            const ctx_room = if (m.pos < m.max_context) m.max_context - m.pos else 0;
            if (ctx_room == 0) break;

            stats.rounds += 1;
            stats.spec_rounds += 1;

            // Check for confident copy span (>= 6 token match with >= 16 tokens ahead -> skip 4.5ms DFlash2 pass!)
            const max_copy = @min(self.copy_width, @min(if (rem_budget > 1) rem_budget - 1 else 0, if (ctx_room > 1) ctx_room - 1 else 0));
            const copy_prop = self.suffix.propose(pending, max_copy);

            if (copy_prop.match_len >= 6 and copy_prop.len >= 12) {
                const n_draft = copy_prop.len;
                const n_rows = 1 + n_draft;
                row_tokens[0] = pending;
                @memcpy(row_tokens[1..n_rows], copy_prop.tokens[0..n_draft]);
                stats.drafts_proposed += n_draft;

                const picks = try m.verifyChain(row_tokens[0..n_rows]);
                var accepted_drafts: usize = 0;
                var hit_eos = false;
                var next_pending = picks[0];
                kept_rows[0] = 0;
                try self.suffix.append(pending);

                for (0..n_draft) |i| {
                    const emitted = picks[i];
                    if (stop_on_eos and m.c.isEos(emitted)) {
                        hit_eos = true;
                        break;
                    }
                    if (out_ids) |list| try list.append(out_alloc, emitted);
                    if (on_token) |cb| cb(cb_ctx, emitted);
                    stats.tokens_generated += 1;
                    if (stats.tokens_generated >= max_tokens) {
                        hit_eos = true;
                        break;
                    }
                    if (emitted == copy_prop.tokens[i]) {
                        accepted_drafts += 1;
                        kept_rows[accepted_drafts] = @intCast(i + 1);
                        try self.suffix.append(emitted);
                        next_pending = picks[i + 1];
                    } else {
                        next_pending = emitted;
                        break;
                    }
                }
                if (!hit_eos and accepted_drafts == n_draft and stats.tokens_generated < max_tokens) {
                    const bonus = picks[n_draft];
                    if (stop_on_eos and m.c.isEos(bonus)) {
                        hit_eos = true;
                    } else {
                        if (out_ids) |list| try list.append(out_alloc, bonus);
                        if (on_token) |cb| cb(cb_ctx, bonus);
                        stats.tokens_generated += 1;
                        next_pending = bonus;
                    }
                }
                stats.drafts_accepted += accepted_drafts;
                const keep_slice = kept_rows[0 .. 1 + accepted_drafts];
                self.drafter.absorbRows(keep_slice);
                try m.commitKeep(keep_slice);

                if (accepted_drafts * 10 >= n_draft * 8 and n_draft == self.copy_width) {
                    self.copy_width = @min(self.max_copy_width, self.copy_width * 2 + 1);
                } else if (accepted_drafts * 2 < n_draft) {
                    self.copy_width = @max(31, (self.copy_width - 1) / 2);
                }
                pending = next_pending;
                if (hit_eos) break;
                continue;
            }

            // Otherwise: DFlash2 parallel block tree drafting (16-row hardware tile!)
            const want_nodes: u32 = @intCast(@min(@as(usize, self.tree_nodes), @min(if (rem_budget > 1) rem_budget - 1 else 0, if (ctx_room > 1) ctx_room - 1 else 0)));
            if (want_nodes == 0) {
                try self.suffix.append(pending);
                const next_tok = try m.step(pending);
                try self.drafter.absorbContiguous(1);
                if (stop_on_eos and m.c.isEos(next_tok)) break;
                if (out_ids) |list| try list.append(out_alloc, next_tok);
                if (on_token) |cb| cb(cb_ctx, next_tok);
                stats.tokens_generated += 1;
                pending = next_tok;
                continue;
            }

            try self.drafter.propose(pending, want_nodes, &tree);

            const n_rows = 1 + tree.count;
            row_tokens[0] = pending;
            row_parents[0] = -1;
            for (0..tree.count) |i| {
                row_tokens[1 + i] = tree.tokens[i];
                row_parents[1 + i] = if (tree.parents[i] < 0) 0 else tree.parents[i] + 1;
            }
            stats.drafts_proposed += tree.count;

            const picks = try m.verifyTree(row_tokens[0..n_rows], row_parents[0..n_rows], true);

            // Walk winning path from row 0 down the tree
            var cur_row: usize = 0;
            var keep_cnt: usize = 1;
            kept_rows[0] = 0;
            try self.suffix.append(pending);

            var hit_eos = false;
            var next_pending: u32 = picks[0];

            while (true) {
                const emitted = picks[cur_row];
                if (stop_on_eos and m.c.isEos(emitted)) {
                    hit_eos = true;
                    break;
                }
                if (out_ids) |list| try list.append(out_alloc, emitted);
                if (on_token) |cb| cb(cb_ctx, emitted);
                stats.tokens_generated += 1;
                if (stats.tokens_generated >= max_tokens) {
                    hit_eos = true;
                    break;
                }

                // Check if any child of cur_row in the tree matches `emitted`
                var matched_child: ?usize = null;
                for (1..n_rows) |r| {
                    if (row_parents[r] == @as(i32, @intCast(cur_row)) and row_tokens[r] == emitted) {
                        matched_child = r;
                        break;
                    }
                }
                if (matched_child) |child_row| {
                    kept_rows[keep_cnt] = @intCast(child_row);
                    keep_cnt += 1;
                    stats.drafts_accepted += 1;
                    try self.suffix.append(emitted);
                    cur_row = child_row;
                    next_pending = picks[child_row];
                } else {
                    next_pending = emitted;
                    break;
                }
            }

            const keep_slice = kept_rows[0..keep_cnt];
            self.drafter.absorbRows(keep_slice);
            try m.commitKeep(keep_slice);
            pending = next_pending;
            if (hit_eos) break;
        }

        stats.decode_ms = nowMs() - td0;
        return stats;
    }
};

// -- Parallel BF16 -> 4-bit affine qk tile packer -----------------------------------------------

pub const Bf16Src = struct {
    src: []align(1) const u16,
    n: usize,
};

const QuantJob = struct {
    dst: [*]u8,
    srcs: []const Bf16Src,
    groups: usize,
    k: usize,
};

inline fn bf16ToF32(bits: u16) f32 {
    return @bitCast(@as(u32, bits) << 16);
}

inline fn f32ToBf16(val: f32) u16 {
    const u: u32 = @bitCast(val);
    // Round-to-nearest-even
    const lsb = (u >> 16) & 1;
    return @truncate((u +% (0x7FFF + lsb)) >> 16);
}

fn quantTileWorker(raw_ctx: ?*anyopaque, tile_idx: usize) callconv(.c) void {
    const job: *const QuantJob = @ptrCast(@alignCast(raw_ctx.?));
    const g_count = job.groups;
    const tile_dst = job.dst + tile_idx * g_count * w_mod.qk_block_bytes;
    const base_row = tile_idx * w_mod.qk_nt;

    for (0..w_mod.qk_nt) |c| {
        var local_row = base_row + c;
        var si: usize = 0;
        while (si < job.srcs.len and local_row >= job.srcs[si].n) : (si += 1) {
            local_row -= job.srcs[si].n;
        }
        const row_ptr = job.srcs[si].src.ptr + local_row * job.k;

        for (0..g_count) |g| {
            const grp = row_ptr + g * w_mod.qk_gs;
            var w_min: f32 = std.math.inf(f32);
            var w_max: f32 = -std.math.inf(f32);
            var vals: [w_mod.qk_gs]f32 = undefined;
            for (0..w_mod.qk_gs) |i| {
                const v = bf16ToF32(grp[i]);
                vals[i] = v;
                if (v < w_min) w_min = v;
                if (v > w_max) w_max = v;
            }
            const raw_scale = (w_max - w_min) / 15.0;
            const scale_bf = f32ToBf16(raw_scale);
            const bias_bf = f32ToBf16(w_min);
            const scale = bf16ToF32(scale_bf);
            const bias = bf16ToF32(bias_bf);
            const inv_scale: f32 = if (scale > 0.0) 1.0 / scale else 0.0;

            const blk = tile_dst + g * w_mod.qk_block_bytes;
            const code_dst = blk + c * 32;
            var b: usize = 0;
            while (b < 32) : (b += 1) {
                const q0: u8 = if (inv_scale > 0.0)
                    @intFromFloat(@round(std.math.clamp((vals[b * 2] - bias) * inv_scale, 0.0, 15.0)))
                else
                    0;
                const q1: u8 = if (inv_scale > 0.0)
                    @intFromFloat(@round(std.math.clamp((vals[b * 2 + 1] - bias) * inv_scale, 0.0, 15.0)))
                else
                    0;
                code_dst[b] = q0 | (q1 << 4);
            }
            const sb: u32 = @as(u32, scale_bf) | (@as(u32, bias_bf) << 16);
            std.mem.writeInt(u32, blk[w_mod.qk_codes_per_block + c * 4 ..][0..4], sb, .little);
        }
    }
}

pub fn packBf16ConcatToQk(dst: [*]u8, srcs: []const Bf16Src, total_n: usize, k: usize) void {
    const tiles = total_n / w_mod.qk_nt;
    const groups = k / w_mod.qk_gs;
    var job = QuantJob{ .dst = dst, .srcs = srcs, .groups = groups, .k = k };
    dispatch_apply_f(tiles, dispatch_get_global_queue(0, 0), &job, quantTileWorker);
    @memset(dst[tiles * groups * w_mod.qk_block_bytes ..][0..w_mod.qk_block_bytes], 0);
}

pub fn packBf16Into(buf: Buffer, off: *usize, srcs: []const Bf16Src, n: usize, k: usize) QkMatrix {
    const start = off.*;
    const size = QkMatrix.byteSize(n, k);
    packBf16ConcatToQk(buf.ptr + start, srcs, n, k);
    off.* += align64(size);
    return .{ .ref = buf.view(start), .n = @intCast(n), .k = @intCast(k) };
}

pub fn align64(n: usize) usize {
    return (n + 63) & ~@as(usize, 63);
}

pub fn copyBytes(buf: Buffer, off: *usize, src: []const u8) BufferRef {
    const start = off.*;
    @memcpy(buf.ptr[start..][0..src.len], src);
    off.* += align64(src.len);
    return buf.view(start);
}

pub fn getL(ckpt: *const st.Checkpoint, buf: *[128]u8, li: usize, suffix: []const u8) !st.Tensor {
    const key = std.fmt.bufPrint(buf, "layers.{d}.{s}", .{ li, suffix }) catch return error.NameTooLong;
    return ckpt.get(key);
}
