//! Muse-Glimmer-1.5-30B CUDA tensor admission, pure BF16/FP16 KV layout, and VRAM fit calculator.
const std = @import("std");
const cfg_mod = @import("cuda_config.zig");
const Config = cfg_mod.Config;
const Dtype = cfg_mod.Dtype;

pub const kv_align: u64 = 256;
pub const default_safety_reserve: u64 = 1 << 30;
pub const default_workspace_bytes: usize = 32 << 20;
pub const max_logit_rows: usize = 128;
pub const logit_tile_rows: usize = 16;

/// Rows of ancestor masks and stream bases a verify pass can hold for draft trees.
pub const TreeTables = struct {
    mask_rows: usize,
    bases: usize,

    pub fn bytes(tt: TreeTables) [2]u64 {
        return .{ tt.mask_rows * @sizeOf(u16), tt.bases * @sizeOf(i64) };
    }
};
pub const shared_trees: TreeTables = .{ .mask_rows = max_logit_rows, .bases = 64 };

/// NVFP4 takes several streams' trees in a pass; every other format one 16-row tree.
pub fn treeTables(cfg: *const Config) TreeTables {
    return if (cfg.quant == .modelopt_nvfp4) shared_trees else .{ .mask_rows = 16, .bases = 2 };
}

pub fn logitBufferRows(cfg: *const Config, max_batch_rows: usize) usize {
    const cap = if (cfg.quant == .fractional_q4) logit_tile_rows else max_logit_rows;
    return @min(max_batch_rows, cap);
}

pub const TensorEntry = struct {
    name: []const u8,
    dtype: Dtype,
    ndim: u8,
    shape: [2]usize = .{ 0, 0 },
};

pub const ServeOptions = struct {
    context: usize,
    lanes: usize = 1,
    lanes_fixed: bool = false,
    kv8: bool = false,
    vision: bool = false,
    max_batch_rows: usize = 2048,
    safety_reserve: u64 = default_safety_reserve,
};

pub const ManifestSummary = struct {
    text_tensors: usize,
    ignored_vision_tensors: usize,
    text_bytes: u64,
};

pub const KvLayerPlan = struct {
    is_full: bool,
    slots: u64,
    k_offset: u64,
    v_offset: u64,
    tensor_bytes: u64,
};

pub const KvPlan = struct {
    context: usize,
    dtype: Dtype,
    layers: usize,
    per_layer: [cfg_mod.max_layers]KvLayerPlan = undefined,
    sliding_bytes: u64,
    full_bytes: u64,
    stream_bytes: u64,
};

pub const VramBudget = struct {
    weight_bytes: u64,
    scratch_bytes: u64,
    kv_per_stream_bytes: u64,
    kv_total_bytes: u64,
    total_bytes: u64,
    streams: usize,
};

/// Returns true for perception tower and vision adapter/projection tensors ignored in text-only mode.
pub fn isVisionTensor(name: []const u8) bool {
    const prefixes = [_][]const u8{
        "model.vision_tower.",
        "model.vision_adapter.",
        "model.vision_projection.",
        "model.multi_modal_projector.",
        "vision_tower.",
        "vision_adapter.",
        "vision_projection.",
        "multi_modal_projector.",
    };
    for (prefixes) |p| if (std.mem.startsWith(u8, name, p)) return true;
    return false;
}

/// Exact number of required text tensors for `cfg`: embed_tokens, final norm, lm_head, plus 12/layer.
pub fn expectedTextTensorCount(cfg: *const Config) usize {
    return 3 + 12 * cfg.layers;
}

/// Validate serve options before loading weights; refuses lossy FP8 KV cache and unsupported vision.
pub fn admitOptions(cfg: *const Config, opts: ServeOptions) !void {
    if (opts.kv8) return error.UnsupportedOption;
    if (opts.vision) return error.VisionNotEnabled;
    if (opts.context == 0 or opts.context > cfg.max_position) return error.ContextOverWindow;
    if (opts.lanes == 0 or opts.max_batch_rows == 0) return error.UnsupportedOption;
}

/// Exact text-only verbatim BF16/FP16 parameter bytes, excluding vision tower tensors.
pub fn q4MatrixBytes(rows: u64, cols: u64, mma_pad: bool) !u64 {
    const n_eff = if (mma_pad) try alignUpChecked(rows, 8) else rows;
    const packed_b = try std.math.mul(u64, n_eff, cols / 2);
    const so_b = try std.math.mul(u64, try std.math.mul(u64, n_eff, cols / cfg_mod.q4_group_size), 4);
    return std.math.add(u64, packed_b, so_b);
}

/// Device bytes of one lane-packed NVFP4 [n, k] projection: codes and e4m3 scales over whole 128-row blocks.
pub fn nvfp4MatrixBytes(rows: u64, cols: u64) !u64 {
    const npad = try alignUpChecked(rows, 128);
    return std.math.mul(u64, npad, cols / 2 + cols / cfg_mod.nvfp4_group_size);
}

/// Device bytes of NVFP4 text weights: raw embed table, packed lm_head and projections, BF16 norms.
fn nvfp4TextBytes(cfg: *const Config) !u64 {
    const h: u64 = cfg.hidden;
    const q_dim = try std.math.mul(u64, cfg.heads, cfg.head_dim);
    const kv_dim = try std.math.mul(u64, cfg.kv_heads, cfg.head_dim);
    const inter: u64 = cfg.intermediate;
    const embed = try std.math.mul(u64, cfg.vocab, h / 2 + h / cfg_mod.nvfp4_group_size);
    const head: u64 = if (cfg.tp.rank == 0) try nvfp4MatrixBytes(cfg.vocab, h) else 0; // rank 0's alone at --tp
    const top = try std.math.add(u64, try std.math.add(u64, embed, head), h * 2);
    var per: u64 = h * 2 * 4;
    per = try std.math.add(u64, per, 2 * try nvfp4MatrixBytes(q_dim, h) + 2 * try nvfp4MatrixBytes(kv_dim, h));
    const w: u64 = cfg.tp.world; // a rank's o and down: its share of the output rows, over every input
    per = try std.math.add(u64, per, try nvfp4MatrixBytes(h / w, q_dim * w) + try nvfp4MatrixBytes(h / w, inter * w));
    per = try std.math.add(u64, per, 2 * try nvfp4MatrixBytes(inter, h));
    return std.math.add(u64, top, try std.math.mul(u64, per, cfg.layers));
}

pub fn textWeightBytes(cfg: *const Config) !u64 {
    if (cfg.quant == .modelopt_nvfp4) return nvfp4TextBytes(cfg);
    if (cfg.quant == .fractional_q4) {
        const h: u64 = cfg.hidden;
        const v: u64 = cfg.vocab;
        const inter: u64 = cfg.intermediate;
        const q_dim = try std.math.mul(u64, cfg.heads, cfg.head_dim);
        const kv_dim = try std.math.mul(u64, cfg.kv_heads, cfg.head_dim);
        var total: u64 = 0;
        total = try std.math.add(u64, total, try q4MatrixBytes(v, h, false));
        total = try std.math.add(u64, total, try q4MatrixBytes(v, h, true));
        total = try std.math.add(u64, total, try std.math.mul(u64, h, 2));
        var per_layer: u64 = try std.math.mul(u64, try std.math.mul(u64, h, 4), 2);
        per_layer = try std.math.add(u64, per_layer, try std.math.mul(u64, try q4MatrixBytes(q_dim, h, true), 2));
        per_layer = try std.math.add(u64, per_layer, try std.math.mul(u64, try q4MatrixBytes(kv_dim, h, true), 2));
        per_layer = try std.math.add(u64, per_layer, try q4MatrixBytes(h, q_dim, true));
        per_layer = try std.math.add(u64, per_layer, try std.math.mul(u64, try q4MatrixBytes(inter, h, true), 2));
        per_layer = try std.math.add(u64, per_layer, try q4MatrixBytes(h, inter, true));
        return std.math.add(u64, total, try std.math.mul(u64, per_layer, cfg.layers));
    }
    const elem: u64 = cfg.dtype.byteSize();
    const h: u64 = cfg.hidden;
    const v: u64 = cfg.vocab;
    const inter: u64 = cfg.intermediate;
    const q_dim = try std.math.mul(u64, cfg.heads, cfg.head_dim);
    const kv_dim = try std.math.mul(u64, cfg.kv_heads, cfg.head_dim);
    const embed = try std.math.mul(u64, v, h);
    const lm_head = try std.math.mul(u64, v, h);
    const top_params = try std.math.add(u64, try std.math.add(u64, embed, lm_head), h);
    const q_params = try std.math.mul(u64, q_dim, h);
    const k_params = try std.math.mul(u64, kv_dim, h);
    const o_params = try std.math.mul(u64, h, q_dim);
    const attn_params = try std.math.add(
        u64,
        try std.math.add(u64, try std.math.mul(u64, q_params, 2), try std.math.mul(u64, k_params, 2)),
        o_params,
    );
    const mlp_one = try std.math.mul(u64, inter, h);
    const mlp_params = try std.math.mul(u64, mlp_one, 3);
    const norm_params = try std.math.mul(u64, h, 4);
    const per_layer = try std.math.add(u64, try std.math.add(u64, attn_params, mlp_params), norm_params);
    const all_layers = try std.math.mul(u64, per_layer, cfg.layers);
    const total_params = try std.math.add(u64, top_params, all_layers);
    return std.math.mul(u64, total_params, elem);
}

/// Pure BF16/FP16 per-stream KV cache layout with 64-bit aligned offsets across sliding and full layers.
pub fn kvPlan(cfg: *const Config, context: usize) !KvPlan {
    return kvPlanForChunk(cfg, context, 1);
}

/// Chunk-safe KV slots for `layer`: sliding layers add `chunk_rows` to avoid overwriting live keys.
pub fn kvSlotCountForChunk(cfg: *const Config, layer: usize, context: usize, chunk_rows: usize) !u64 {
    if (cfg.isFull(layer)) return @intCast(context);
    const extra: usize = if (chunk_rows > 1) chunk_rows else 0;
    const ring = try std.math.add(usize, cfg.sliding_window, extra);
    return @intCast(@min(context, ring));
}

/// Pure BF16/FP16 per-stream KV cache layout sized for chunked prefill up to `chunk_rows` rows at once.
pub fn kvPlanForChunk(cfg: *const Config, context: usize, chunk_rows: usize) !KvPlan {
    if (context == 0 or context > cfg.max_position) return error.ContextOverWindow;
    if (chunk_rows == 0) return error.UnsupportedOption;
    const elem: u64 = cfg.dtype.byteSize();
    const kv_dim = try std.math.mul(u64, cfg.kv_heads, cfg.head_dim);
    const row_bytes = try std.math.mul(u64, kv_dim, elem);
    var plan: KvPlan = .{
        .context = context,
        .dtype = cfg.dtype,
        .layers = cfg.layers,
        .sliding_bytes = 0,
        .full_bytes = 0,
        .stream_bytes = 0,
    };
    var cursor: u64 = 0;
    for (0..cfg.layers) |i| {
        const is_full = cfg.isFull(i);
        const slots = try kvSlotCountForChunk(cfg, i, context, chunk_rows);
        const tensor_bytes = try std.math.mul(u64, slots, row_bytes);
        const k_off = try alignUpChecked(cursor, kv_align);
        const v_off = try alignUpChecked(try std.math.add(u64, k_off, tensor_bytes), kv_align);
        cursor = try std.math.add(u64, v_off, tensor_bytes);
        plan.per_layer[i] = .{
            .is_full = is_full,
            .slots = slots,
            .k_offset = k_off,
            .v_offset = v_off,
            .tensor_bytes = tensor_bytes,
        };
        const pair_bytes = try std.math.mul(u64, tensor_bytes, 2);
        if (is_full) {
            plan.full_bytes = try std.math.add(u64, plan.full_bytes, pair_bytes);
        } else {
            plan.sliding_bytes = try std.math.add(u64, plan.sliding_bytes, pair_bytes);
        }
    }
    plan.stream_bytes = try alignUpChecked(cursor, kv_align);
    return plan;
}

/// Working scratch buffers for one forward chunk of `max_batch_rows` tokens in verbatim BF16/FP16 + FP32.
pub fn scratchBytes(cfg: *const Config, max_batch_rows: usize) !u64 {
    if (max_batch_rows == 0) return error.UnsupportedOption;
    const rows: u64 = max_batch_rows;
    const elem: u64 = cfg.dtype.byteSize();
    const h: u64 = cfg.hidden;
    const q_dim = try std.math.mul(u64, cfg.heads, cfg.head_dim);
    const kv_dim = try std.math.mul(u64, cfg.kv_heads, cfg.head_dim);
    const inter: u64 = cfg.intermediate;
    const meta = try std.math.mul(u64, rows, 12);
    const res_f32 = try std.math.mul(u64, try std.math.mul(u64, rows, h), 4);
    const normed_rows: u64 = if (cfg.quant == .exl3) try std.math.add(u64, rows, 15) else rows;
    const normed = try std.math.mul(u64, try std.math.mul(u64, normed_rows, h), elem);
    const sublayer = try std.math.mul(u64, try std.math.mul(u64, rows, h), elem);
    const q_gate_attn = try std.math.mul(u64, try std.math.mul(u64, rows, q_dim), try std.math.mul(u64, elem, 3));
    const kv_proj = try std.math.mul(u64, try std.math.mul(u64, rows, kv_dim), try std.math.mul(u64, elem, 2));
    const mlp_bufs = try std.math.mul(u64, try std.math.mul(u64, rows, inter), try std.math.mul(u64, elem, 3));
    const logits_rows: u64 = @min(rows, max_logit_rows);
    const head_rows: u64 = if (cfg.quant == .exl3) try alignUpChecked(logits_rows, 16) else logitBufferRows(cfg, max_batch_rows);
    const logits_buf_rows: u64 = if (cfg.tp.rank == 0) head_rows else 0; // rank 0 holds the lm_head
    const logits_f32 = try std.math.mul(u64, try std.math.mul(u64, logits_buf_rows, cfg.vocab), 4);
    const picks = try std.math.mul(u64, logits_rows, 8);
    var sum: u64 = 0;
    const trees: [2]u64 = if (cfg.quant == .modelopt_nvfp4) treeTables(cfg).bytes() else .{ 0, 0 };
    for ([_]u64{ meta, res_f32, normed, sublayer, q_gate_attn, kv_proj, mlp_bufs, logits_f32, picks, trees[0], trees[1] }) |part| {
        sum = try std.math.add(u64, sum, try alignUpChecked(part, kv_align));
    }
    return sum;
}

/// Compute total VRAM footprint for weights, scratch, and `streams` pure BF16/FP16 KV caches.
pub fn vramBudget(cfg: *const Config, context: usize, streams: usize, max_batch_rows: usize) !VramBudget {
    return vramBudgetForChunk(cfg, context, streams, max_batch_rows, 1);
}

/// Compute total VRAM footprint with chunk-safe sliding ring buffers for `chunk_rows`.
pub fn vramBudgetForChunk(cfg: *const Config, context: usize, streams: usize, max_batch_rows: usize, chunk_rows: usize) !VramBudget {
    const weights = try textWeightBytes(cfg);
    const scratch = try scratchBytes(cfg, max_batch_rows);
    const kv = try kvPlanForChunk(cfg, context, chunk_rows);
    const kv_total = try std.math.mul(u64, kv.stream_bytes, streams);
    const total = try std.math.add(u64, try std.math.add(u64, weights, scratch), kv_total);
    return .{
        .weight_bytes = weights,
        .scratch_bytes = scratch,
        .kv_per_stream_bytes = kv.stream_bytes,
        .kv_total_bytes = kv_total,
        .total_bytes = total,
        .streams = streams,
    };
}

/// Fit concurrent streams into `free_bytes`, honoring `lanes_fixed` and safety headroom.
pub fn fitStreams(cfg: *const Config, free_bytes: u64, opts: ServeOptions) !VramBudget {
    return fitStreamsForChunk(cfg, free_bytes, opts, 1);
}

/// Fit concurrent streams with chunk-safe sliding ring buffers into `free_bytes`.
pub fn fitStreamsForChunk(cfg: *const Config, free_bytes: u64, opts: ServeOptions, chunk_rows: usize) !VramBudget {
    try admitOptions(cfg, opts);
    const weights = try textWeightBytes(cfg);
    const scratch = try scratchBytes(cfg, opts.max_batch_rows);
    const base = try std.math.add(u64, try std.math.add(u64, weights, scratch), opts.safety_reserve);
    if (base >= free_bytes) return if (opts.lanes_fixed) error.ParallelPastMemory else error.NoStreamFits;
    const avail_kv = free_bytes - base;
    const kv = try kvPlanForChunk(cfg, opts.context, chunk_rows);
    const max_fit: usize = @intCast(avail_kv / kv.stream_bytes);
    if (max_fit == 0) return if (opts.lanes_fixed) error.ParallelPastMemory else error.NoStreamFits;
    if (opts.lanes_fixed and max_fit < opts.lanes) return error.ParallelPastMemory;
    const chosen = @min(opts.lanes, max_fit);
    return vramBudgetForChunk(cfg, opts.context, chosen, opts.max_batch_rows, chunk_rows);
}

/// Maximum context length (capped at `cfg.max_position`) that fits `streams` pure BF16/FP16 KV caches.
pub fn maxContextForStreams(cfg: *const Config, free_bytes: u64, streams: usize, max_batch_rows: usize, reserve: u64) !usize {
    if (streams == 0) return error.UnsupportedOption;
    const weights = try textWeightBytes(cfg);
    const scratch = try scratchBytes(cfg, max_batch_rows);
    const base = try std.math.add(u64, try std.math.add(u64, weights, scratch), reserve);
    if (base >= free_bytes) return 0;
    const avail_per_stream = (free_bytes - base) / @as(u64, streams);
    var lo: usize = 0;
    var hi: usize = cfg.max_position;
    while (lo < hi) {
        const mid = lo + (hi - lo + 1) / 2;
        const plan = try kvPlan(cfg, mid);
        if (plan.stream_bytes <= avail_per_stream) {
            lo = mid;
        } else {
            hi = mid - 1;
        }
    }
    return lo;
}

/// Validate a checkpoint's safetensors manifest for text-only verbatim BF16/FP16 loading.
pub fn validateManifest(gpa: std.mem.Allocator, cfg: *const Config, entries: []const TensorEntry, vision: bool) !ManifestSummary {
    if (vision) return error.VisionNotEnabled;
    const expected = expectedTextTensorCount(cfg);
    var seen = std.StringHashMap(void).init(gpa);
    defer seen.deinit();
    var ignored_vision: usize = 0;
    var text_count: usize = 0;
    var text_bytes: u64 = 0;
    for (entries) |e| {
        if (isVisionTensor(e.name)) {
            ignored_vision += 1;
            continue;
        }
        const want = expectedTensorShape(cfg, e.name) orelse return error.UnexpectedTensor;
        if (e.dtype != cfg.dtype) return error.UnsupportedDtype;
        if (e.ndim != want.ndim or e.shape[0] != want.shape[0] or (want.ndim == 2 and e.shape[1] != want.shape[1])) {
            return error.InvalidShape;
        }
        const gop = try seen.getOrPut(e.name);
        if (gop.found_existing) return error.BadConfig;
        text_count += 1;
        const elems: u64 = if (want.ndim == 1) want.shape[0] else try std.math.mul(u64, want.shape[0], want.shape[1]);
        text_bytes = try std.math.add(u64, text_bytes, try std.math.mul(u64, elems, cfg.dtype.byteSize()));
    }
    if (text_count != expected) return error.MissingTensor;
    return .{
        .text_tensors = text_count,
        .ignored_vision_tensors = ignored_vision,
        .text_bytes = text_bytes,
    };
}

pub const ShapeSpec = struct { ndim: u8, shape: [2]usize };

pub fn expectedTensorShape(cfg: *const Config, name: []const u8) ?ShapeSpec {
    if (std.mem.eql(u8, name, "lm_head.weight")) return .{ .ndim = 2, .shape = .{ cfg.vocab, cfg.hidden } };
    const prefix = cfg.tensorPrefix();
    if (!std.mem.startsWith(u8, name, prefix)) return null;
    const sub = name[prefix.len..];
    if (std.mem.eql(u8, sub, "embed_tokens.weight")) {
        return .{ .ndim = 2, .shape = .{ cfg.vocab, cfg.hidden } };
    }
    if (std.mem.eql(u8, sub, "norm.weight")) return .{ .ndim = 1, .shape = .{ cfg.hidden, 0 } };
    const layer_prefix = "layers.";
    if (!std.mem.startsWith(u8, sub, layer_prefix)) return null;
    const rest = sub[layer_prefix.len..];
    const dot = std.mem.indexOfScalar(u8, rest, '.') orelse return null;
    const layer_idx = std.fmt.parseInt(usize, rest[0..dot], 10) catch return null;
    if (layer_idx >= cfg.layers) return null;
    const tail = rest[dot + 1 ..];
    const q_dim = std.math.mul(usize, cfg.heads, cfg.head_dim) catch return null;
    const kv_dim = std.math.mul(usize, cfg.kv_heads, cfg.head_dim) catch return null;
    if (std.mem.eql(u8, tail, "input_layernorm.weight") or
        std.mem.eql(u8, tail, "post_attention_layernorm.weight") or
        std.mem.eql(u8, tail, "pre_feedforward_layernorm.weight") or
        std.mem.eql(u8, tail, "post_feedforward_layernorm.weight"))
    {
        return .{ .ndim = 1, .shape = .{ cfg.hidden, 0 } };
    }
    if (std.mem.eql(u8, tail, "self_attn.q_proj.weight") or std.mem.eql(u8, tail, "self_attn.gate_proj.weight")) {
        return .{ .ndim = 2, .shape = .{ q_dim, cfg.hidden } };
    }
    if (std.mem.eql(u8, tail, "self_attn.k_proj.weight") or std.mem.eql(u8, tail, "self_attn.v_proj.weight")) {
        return .{ .ndim = 2, .shape = .{ kv_dim, cfg.hidden } };
    }
    if (std.mem.eql(u8, tail, "self_attn.o_proj.weight")) return .{ .ndim = 2, .shape = .{ cfg.hidden, q_dim } };
    if (std.mem.eql(u8, tail, "mlp.gate_proj.weight") or std.mem.eql(u8, tail, "mlp.up_proj.weight")) {
        return .{ .ndim = 2, .shape = .{ cfg.intermediate, cfg.hidden } };
    }
    if (std.mem.eql(u8, tail, "mlp.down_proj.weight")) return .{ .ndim = 2, .shape = .{ cfg.hidden, cfg.intermediate } };
    return null;
}

pub fn alignUpChecked(value: u64, alignment: u64) !u64 {
    std.debug.assert(alignment > 0 and (alignment & (alignment - 1)) == 0);
    const bumped = try std.math.add(u64, value, alignment - 1);
    return bumped & ~(alignment - 1);
}
