//! Vulkan Qwen4-35B-A3B MLX affine 4-bit admission, pre-upload validation, and exact dequantization.
const std = @import("std");
const core = @import("core");
const st = core.safetensors;
const checkpoint = core.checkpoint;
const convert = core.quant.convert;
const mlx_affine = core.quant.mlx_affine;
const cfg = @import("config.zig");
const qsa = @import("cuda_attention.zig");

pub const bits: u8 = 4;
pub const group_size: usize = 64;
pub const codes_per_word: usize = 32 / bits;
pub const word_bytes: usize = 4;
pub const bf16_bytes: usize = 2;

pub const Error = error{
    MissingTripletTensor,
    UnsupportedBits,
    UnsupportedGroupSize,
    InvalidTripletDType,
    InvalidTripletShape,
    TripletByteMismatch,
    StorageOverflow,
    ExceedsVulkanLimits,
    InvalidSliceRange,
    InvalidShape,
};

pub const CheckpointKind = enum {
    ultra_bf16_tfp6,
    mlx4_safetensors,
    unsupported,
};

pub const TripletSpec = struct {
    stack: usize = 1,
    n: usize,
    k: usize,
};

pub const TripletOffsets = struct {
    weight_offset: u64,
    scale_offset: u64,
    bias_offset: u64,
    weight_bytes: u64,
    scale_bytes: u64,
    bias_bytes: u64,
    total_bytes: u64,
    stack: usize,
    n: usize,
    k: usize,
};

pub const Limits = struct {
    max_storage_buffer_range: u64,
    max_buffer_size: u64,
    budget: u64,
};

pub const StackedExpertLayer = struct {
    gate: TripletOffsets,
    up: TripletOffsets,
    down: TripletOffsets,
    total_bytes: u64,
};

pub const TripletViews = struct {
    weight: []const u8,
    scales: []const u8,
    biases: []const u8,
    spec: TripletSpec,
};

fn hasFile(io: std.Io, dir: []const u8, rel: []const u8) bool {
    var buf: [std.fs.max_path_bytes]u8 = undefined;
    const path = std.fmt.bufPrint(&buf, "{s}/{s}", .{ dir, rel }) catch return false;
    std.Io.Dir.cwd().access(io, path, .{}) catch return false;
    return true;
}

/// Classifies a checkpoint directory without altering Ultra BF16/TFP6 detection.
pub fn classifyDir(a: std.mem.Allocator, io: std.Io, dir: []const u8) CheckpointKind {
    if (hasFile(io, dir, "moe_L00.tffp6")) return .ultra_bf16_tfp6;
    const path = std.fs.path.join(a, &.{ dir, "config.json" }) catch return .unsupported;
    defer a.free(path);
    const bytes = std.Io.Dir.cwd().readFileAlloc(io, path, a, .limited(64 << 20)) catch return .unsupported;
    defer a.free(bytes);
    var p: cfg.Problem = .{};
    var c = cfg.parse(a, bytes, &p) catch return .unsupported;
    defer c.deinit();
    _ = admitConfig(&c, &p) catch return .unsupported;
    return .mlx4_safetensors;
}

/// Admits Qwen4-35B-A3B geometry with strict MLX affine 4-bit group-64 storage (leaving Ultra BF16 untouched).
pub fn admitConfig(c: *const cfg.Config, p: *cfg.Problem) !qsa.Geometry {
    if (c.layers != 40 or c.hidden != 2048 or c.streams != 4 or c.lowrank != 256 or
        c.vocab != 248320 or c.experts != 256 or c.top_k != 8 or c.intermediate != 512)
        return p.reject("Vulkan Qwen4 MLX4 layer geometry");
    const g = try qsa.Geometry.of(c, p);
    if (g.heads != 16 or g.kv != 2 or g.index_heads != 4 or g.rotary != 64 or
        g.ratio != 4 or g.top != 512 or c.key_heads != 16 or c.value_heads != 32)
        return p.reject("Vulkan Qwen4 MLX4 attention geometry");
    if (c.ple_count != 1 or !c.ple[1] or c.ple_dim != 2048 or c.ple_conv != 4 or
        c.ngram != 3 or c.ngram_parts != 128)
        return p.reject("Vulkan Qwen4 MLX4 lexical geometry");
    if (c.quant.mode != .mlx or c.quant.default.format != .mlx4 or c.quant.default.group != group_size)
        return p.reject("Vulkan Qwen4 MLX4 requires 4-bit affine group_size 64");
    var it = c.quant.block.iterator();
    while (it.next()) |e| {
        const name = e.key_ptr.*;
        if (std.mem.eql(u8, name, "bits") or std.mem.eql(u8, name, "group_size") or
            std.mem.eql(u8, name, "mode") or std.mem.eql(u8, name, "quant_method"))
            continue;
        const recipe = try c.quant.of(name, p);
        if (recipe.format != .bf16 and !(recipe.format == .mlx4 and recipe.group == group_size))
            return p.reject(name);
    }
    return g;
}

fn align4(n: u64) Error!u64 {
    if (n > std.math.maxInt(u64) - 3) return error.StorageOverflow;
    return std.mem.alignForward(u64, n, 4);
}

fn mulU64(x: u64, y: u64) Error!u64 {
    return std.math.mul(u64, x, y) catch error.StorageOverflow;
}

fn addU64(x: u64, y: u64) Error!u64 {
    return std.math.add(u64, x, y) catch error.StorageOverflow;
}

/// Computes checked byte extents and 4-byte aligned Vulkan descriptor offsets for one MLX4 triplet.
pub fn checkedTripletBytes(spec: TripletSpec) Error!TripletOffsets {
    if (spec.stack == 0 or spec.n == 0 or spec.k == 0) return error.InvalidTripletShape;
    if (spec.k % group_size != 0) return error.UnsupportedGroupSize;
    if (spec.k % codes_per_word != 0) return error.UnsupportedBits;
    _ = mlx_affine.dims(.{ .stack = spec.stack, .n = spec.n, .k = spec.k, .bits = bits, .group = group_size }, bits, group_size) catch return error.InvalidTripletShape;
    const words = spec.k / codes_per_word;
    const groups = spec.k / group_size;
    const rows = try mulU64(spec.stack, spec.n);
    const weight_bytes = try mulU64(try mulU64(rows, words), word_bytes);
    const table_bytes = try mulU64(try mulU64(rows, groups), bf16_bytes);
    const scale_offset = try align4(weight_bytes);
    const bias_offset = try align4(try addU64(scale_offset, table_bytes));
    const total_bytes = try align4(try addU64(bias_offset, table_bytes));
    return .{
        .weight_offset = 0,
        .scale_offset = scale_offset,
        .bias_offset = bias_offset,
        .weight_bytes = weight_bytes,
        .scale_bytes = table_bytes,
        .bias_bytes = table_bytes,
        .total_bytes = total_bytes,
        .stack = spec.stack,
        .n = spec.n,
        .k = spec.k,
    };
}

fn entryByteLen(e: st.Entry) Error!u64 {
    if (e.end < e.begin) return error.TripletByteMismatch;
    return e.end - e.begin;
}

fn checkTripletShape(w_rank: usize, w_shape: []const usize, s_rank: usize, s_shape: []const usize, b_rank: usize, b_shape: []const usize, spec: TripletSpec) Error!void {
    const want_rank: usize = if (spec.stack == 1) 2 else 3;
    if (w_rank != want_rank or s_rank != want_rank or b_rank != want_rank) return error.InvalidTripletShape;
    const want_words = spec.k / codes_per_word;
    const want_groups = spec.k / group_size;
    if (want_rank == 2) {
        if (w_shape[0] != spec.n or s_shape[0] != spec.n or b_shape[0] != spec.n) return error.InvalidTripletShape;
        if (w_shape[1] != want_words) return error.UnsupportedBits;
        if (s_shape[1] != want_groups or b_shape[1] != want_groups) return error.UnsupportedGroupSize;
    } else {
        if (w_shape[0] != spec.stack or s_shape[0] != spec.stack or b_shape[0] != spec.stack) return error.InvalidTripletShape;
        if (w_shape[1] != spec.n or s_shape[1] != spec.n or b_shape[1] != spec.n) return error.InvalidTripletShape;
        if (w_shape[2] != want_words) return error.UnsupportedBits;
        if (s_shape[2] != want_groups or b_shape[2] != want_groups) return error.UnsupportedGroupSize;
    }
}

/// Validates a 2D or 3D MLX affine 4-bit safetensors triplet in `map` before any allocation or upload.
pub fn validateHeaderTriplet(map: st.Header, stem: []const u8, spec: TripletSpec) Error!TripletOffsets {
    const offsets = try checkedTripletBytes(spec);
    var w_buf: [320]u8 = undefined;
    var s_buf: [320]u8 = undefined;
    var b_buf: [320]u8 = undefined;
    const w_name = std.fmt.bufPrint(&w_buf, "{s}.weight", .{stem}) catch return error.InvalidTripletShape;
    const s_name = std.fmt.bufPrint(&s_buf, "{s}.scales", .{stem}) catch return error.InvalidTripletShape;
    const b_name = std.fmt.bufPrint(&b_buf, "{s}.biases", .{stem}) catch return error.InvalidTripletShape;
    const w = map.get(w_name) orelse return error.MissingTripletTensor;
    const s = map.get(s_name) orelse return error.MissingTripletTensor;
    const z = map.get(b_name) orelse return error.MissingTripletTensor;
    if (w.dtype != .u32 or s.dtype != .bf16 or z.dtype != .bf16) return error.InvalidTripletDType;
    if (w.rank > w.shape.len or s.rank > s.shape.len or z.rank > z.shape.len) return error.InvalidTripletShape;
    try checkTripletShape(w.rank, w.shape[0..w.rank], s.rank, s.shape[0..s.rank], z.rank, z.shape[0..z.rank], spec);
    if (try entryByteLen(w) != offsets.weight_bytes) return error.TripletByteMismatch;
    if (try entryByteLen(s) != offsets.scale_bytes) return error.TripletByteMismatch;
    if (try entryByteLen(z) != offsets.bias_bytes) return error.TripletByteMismatch;
    return offsets;
}

/// Validates one layer of stacked routed experts (`switch_mlp.{gate_proj,up_proj,down_proj}`).
pub fn validateStackedExpertsLayer(map: st.Header, layer_mlp_prefix: []const u8, experts: usize, hidden: usize, intermediate: usize) Error!StackedExpertLayer {
    var buf: [320]u8 = undefined;
    const gate_stem = std.fmt.bufPrint(&buf, "{s}.switch_mlp.gate_proj", .{layer_mlp_prefix}) catch return error.InvalidTripletShape;
    const gate = try validateHeaderTriplet(map, gate_stem, .{ .stack = experts, .n = intermediate, .k = hidden });
    const up_stem = std.fmt.bufPrint(&buf, "{s}.switch_mlp.up_proj", .{layer_mlp_prefix}) catch return error.InvalidTripletShape;
    const up = try validateHeaderTriplet(map, up_stem, .{ .stack = experts, .n = intermediate, .k = hidden });
    const down_stem = std.fmt.bufPrint(&buf, "{s}.switch_mlp.down_proj", .{layer_mlp_prefix}) catch return error.InvalidTripletShape;
    const down = try validateHeaderTriplet(map, down_stem, .{ .stack = experts, .n = hidden, .k = intermediate });
    const total = try addU64(try addU64(gate.total_bytes, up.total_bytes), down.total_bytes);
    return .{ .gate = gate, .up = up, .down = down, .total_bytes = total };
}

/// Enforces Vulkan descriptor range, single-allocation, and memory budget bounds before allocation.
pub fn checkVulkanLimits(bytes: u64, limits: Limits) Error!void {
    if (bytes == 0) return error.InvalidTripletShape;
    if (bytes > limits.max_storage_buffer_range or bytes > limits.max_buffer_size or bytes > limits.budget)
        return error.ExceedsVulkanLimits;
}

/// Validates three live safetensors tensor views (mapped or lazy) against `spec`.
pub fn validateTripletViews(weight: st.Tensor, scales: st.Tensor, biases: st.Tensor, spec: TripletSpec) Error!TripletViews {
    const offsets = try checkedTripletBytes(spec);
    if (weight.dtype != .u32 or scales.dtype != .bf16 or biases.dtype != .bf16) return error.InvalidTripletDType;
    if (weight.rank > weight.shape.len or scales.rank > scales.shape.len or biases.rank > biases.shape.len) return error.InvalidTripletShape;
    try checkTripletShape(weight.rank, weight.shape[0..weight.rank], scales.rank, scales.shape[0..scales.rank], biases.rank, biases.shape[0..biases.rank], spec);
    if (weight.bytes.len != offsets.weight_bytes or scales.bytes.len != offsets.scale_bytes or biases.bytes.len != offsets.bias_bytes)
        return error.TripletByteMismatch;
    _ = mlx_affine.check(weight, scales, biases, .{ .stack = spec.stack, .n = spec.n, .k = spec.k, .bits = bits, .group = group_size }) catch return error.InvalidTripletShape;
    return .{ .weight = weight.bytes, .scales = scales.bytes, .biases = biases.bytes, .spec = spec };
}

/// Reads and validates an MLX affine 4-bit triplet from an open Checkpoint (mapped or lazy).
pub fn readTriplet(ck: *checkpoint.Checkpoint, stem: []const u8, spec: TripletSpec) !TripletViews {
    var w_buf: [320]u8 = undefined;
    var s_buf: [320]u8 = undefined;
    var b_buf: [320]u8 = undefined;
    const w = ck.get(try std.fmt.bufPrint(&w_buf, "{s}.weight", .{stem})) catch return error.MissingTripletTensor;
    const s = ck.get(try std.fmt.bufPrint(&s_buf, "{s}.scales", .{stem})) catch return error.MissingTripletTensor;
    const z = ck.get(try std.fmt.bufPrint(&b_buf, "{s}.biases", .{stem})) catch return error.MissingTripletTensor;
    return validateTripletViews(w, s, z, spec);
}

pub fn bf16ToF32(v: u16) f32 {
    return @bitCast(@as(u32, v) << 16);
}

pub fn f32ToBf16(v: f32) u16 {
    return convert.bf16(v);
}

pub fn unpackNibble(word: u32, lane: u3) u4 {
    return @truncate(word >> (@as(u5, lane) * 4));
}

/// Packs unsigned 4-bit codes into little-endian U32 words (8 nibbles per word, LSB-first).
pub fn packWords4(codes: []const u4, out_words: []u8) Error!void {
    if (codes.len == 0 or codes.len % codes_per_word != 0) return error.UnsupportedBits;
    const expected_bytes = (codes.len / codes_per_word) * word_bytes;
    if (out_words.len != expected_bytes) return error.TripletByteMismatch;
    var word_idx: usize = 0;
    while (word_idx * codes_per_word < codes.len) : (word_idx += 1) {
        var word: u32 = 0;
        for (0..codes_per_word) |lane| {
            word |= @as(u32, codes[word_idx * codes_per_word + lane]) << @intCast(lane * 4);
        }
        std.mem.writeInt(u32, out_words[word_idx * 4 ..][0..4], word, .little);
    }
}

/// Exact dequantization of one MLX affine 4-bit weight element in FP32: fma(code, scale, bias).
pub fn dequantElementF32(weight_bytes: []const u8, scale_bytes: []const u8, bias_bytes: []const u8, flat_row: usize, col: usize, k: usize) f32 {
    const words_per_row = k / codes_per_word;
    const groups_per_row = k / group_size;
    const word_index = flat_row * words_per_row + col / codes_per_word;
    const word = std.mem.readInt(u32, weight_bytes[word_index * 4 ..][0..4], .little);
    const code = unpackNibble(word, @intCast(col % codes_per_word));
    const g = flat_row * groups_per_row + col / group_size;
    const scale = bf16ToF32(std.mem.readInt(u16, scale_bytes[g * 2 ..][0..2], .little));
    const bias = bf16ToF32(std.mem.readInt(u16, bias_bytes[g * 2 ..][0..2], .little));
    return @mulAdd(f32, @floatFromInt(code), scale, bias);
}

/// Unpacks one row [k] into bit-exact RNE BF16 words from a 2D projection (slice_idx=0) or 3D expert stack.
pub fn dequantRowBf16(views: TripletViews, slice_idx: usize, row: usize, out_bf16: []u16) Error!void {
    if (slice_idx >= views.spec.stack or row >= views.spec.n) return error.InvalidSliceRange;
    if (out_bf16.len != views.spec.k) return error.InvalidShape;
    const flat_row = slice_idx * views.spec.n + row;
    for (out_bf16, 0..) |*dst, col| {
        dst.* = f32ToBf16(dequantElementF32(views.weight, views.scales, views.biases, flat_row, col, views.spec.k));
    }
}

/// Exact Vulkan reduction-order projection (64-element slices, 32-lane xor butterfly, BF16 output) over MLX4 weights.
pub fn projectVulkanOrderBf16(views: TripletViews, slice_idx: usize, x_bf16: []const u16, rows: usize, out_bf16: []u16) Error!void {
    if (slice_idx >= views.spec.stack) return error.InvalidSliceRange;
    if (rows == 0) return error.InvalidShape;
    const x_len = std.math.mul(usize, rows, views.spec.k) catch return error.InvalidShape;
    const out_len = std.math.mul(usize, rows, views.spec.n) catch return error.InvalidShape;
    if (x_bf16.len != x_len or out_bf16.len != out_len) return error.InvalidShape;
    const n = views.spec.n;
    const k = views.spec.k;
    for (0..rows) |r| {
        for (0..n) |col| {
            const flat_row = slice_idx * n + col;
            var total: f32 = 0.0;
            var start: usize = 0;
            while (start < k) : (start += 64) {
                const end = @min(k, start + 64);
                var lanes: [32]f32 = @splat(0.0);
                for (0..32) |lane| {
                    var part: f32 = 0.0;
                    var idx = start + lane;
                    while (idx < end) : (idx += 32) {
                        const a = bf16ToF32(x_bf16[r * k + idx]);
                        const w = bf16ToF32(f32ToBf16(dequantElementF32(views.weight, views.scales, views.biases, flat_row, idx, k)));
                        part = @mulAdd(f32, a, w, part);
                    }
                    lanes[lane] = part;
                }
                var stride: usize = 16;
                while (stride > 0) : (stride >>= 1) {
                    var next: [32]f32 = undefined;
                    for (0..32) |lane| next[lane] = lanes[lane] + lanes[lane ^ stride];
                    lanes = next;
                }
                total += lanes[0];
            }
            out_bf16[r * n + col] = f32ToBf16(total);
        }
    }
}

/// Independent float64 reference projection for MLX affine 4-bit weights (no BF16 intermediate weight rounding).
pub fn projectRefF64(views: TripletViews, slice_idx: usize, x_bf16: []const u16, rows: usize, out_f64: []f64) Error!void {
    if (slice_idx >= views.spec.stack) return error.InvalidSliceRange;
    if (rows == 0) return error.InvalidShape;
    const x_len = std.math.mul(usize, rows, views.spec.k) catch return error.InvalidShape;
    const out_len = std.math.mul(usize, rows, views.spec.n) catch return error.InvalidShape;
    if (x_bf16.len != x_len or out_f64.len != out_len) return error.InvalidShape;
    const n = views.spec.n;
    const k = views.spec.k;
    for (0..rows) |r| {
        for (0..n) |col| {
            const flat_row = slice_idx * n + col;
            var acc: f64 = 0.0;
            for (0..k) |idx| {
                const a: f64 = bf16ToF32(x_bf16[r * k + idx]);
                const w: f64 = dequantElementF32(views.weight, views.scales, views.biases, flat_row, idx, k);
                acc += a * w;
            }
            out_f64[r * n + col] = acc;
        }
    }
}

/// Exact top-K routing matching qwen4_moe.comp (strictly descending, lower index on tie, NaN precedes finite).
pub fn routeTopK(logits_bf16: []const u16, top: usize, out_ids: []u32, out_weights: []u16) Error!void {
    if (top == 0 or logits_bf16.len < top or out_ids.len != top or out_weights.len != top) return error.InvalidShape;
    var selected: [16]f32 = undefined;
    var ids: [16]i32 = undefined;
    if (top > selected.len) return error.InvalidShape;
    for (0..top) |j| {
        selected[j] = -std.math.inf(f32);
        ids[j] = -1;
    }
    for (logits_bf16, 0..) |raw, i| {
        const next = bf16ToF32(raw);
        for (0..top) |j| {
            if (ids[j] >= 0 and !(next > selected[j]) and !(std.math.isNan(next) and !std.math.isNan(selected[j]))) continue;
            var k = top - 1;
            while (k > j) : (k -= 1) {
                selected[k] = selected[k - 1];
                ids[k] = ids[k - 1];
            }
            selected[j] = next;
            ids[j] = @intCast(i);
            break;
        }
    }
    const high = selected[0];
    var sum: f32 = 0.0;
    for (0..top) |j| {
        selected[j] = @exp(selected[j] - high);
        sum += selected[j];
    }
    for (0..top) |j| {
        out_ids[j] = @intCast(ids[j]);
        out_weights[j] = f32ToBf16(selected[j] / sum);
    }
}

/// Independent float64 routed MoE layer reference over stacked MLX4 gate/up/down triplets + gated shared expert.
pub fn routedExpertRefF64(
    gate: TripletViews,
    up: TripletViews,
    down: TripletViews,
    x_bf16: []const u16,
    logits_bf16: []const u16,
    shared_out_bf16: []const u16,
    shared_gate_bf16: u16,
    top: usize,
    out_f64: []f64,
    scratch_gate: []f64,
    scratch_up: []f64,
    scratch_act_bf16: []u16,
    scratch_down: []f64,
    scratch_ids: []u32,
    scratch_weights: []u16,
) Error!void {
    const experts = gate.spec.stack;
    const inter = gate.spec.n;
    const hidden = gate.spec.k;
    if (up.spec.stack != experts or up.spec.n != inter or up.spec.k != hidden) return error.InvalidShape;
    if (down.spec.stack != experts or down.spec.n != hidden or down.spec.k != inter) return error.InvalidShape;
    if (x_bf16.len != hidden or shared_out_bf16.len != hidden or out_f64.len != hidden or logits_bf16.len != experts) return error.InvalidShape;
    if (scratch_gate.len != inter or scratch_up.len != inter or scratch_act_bf16.len != inter or scratch_down.len != hidden) return error.InvalidShape;
    try routeTopK(logits_bf16, top, scratch_ids, scratch_weights);
    @memset(out_f64, 0.0);
    for (0..top) |slot| {
        const eid = scratch_ids[slot];
        const prob: f64 = bf16ToF32(scratch_weights[slot]);
        try projectRefF64(gate, eid, x_bf16, 1, scratch_gate);
        try projectRefF64(up, eid, x_bf16, 1, scratch_up);
        for (0..inter) |j| {
            const g = scratch_gate[j];
            const silu = (g / (1.0 + @exp(-g))) * scratch_up[j];
            scratch_act_bf16[j] = f32ToBf16(@floatCast(silu));
        }
        try projectRefF64(down, eid, scratch_act_bf16, 1, scratch_down);
        for (0..hidden) |col| out_f64[col] += scratch_down[col] * prob;
    }
    const sg: f64 = bf16ToF32(shared_gate_bf16);
    const sg_act = 1.0 / (1.0 + @exp(-sg));
    for (0..hidden) |col| out_f64[col] += @as(f64, bf16ToF32(shared_out_bf16[col])) * sg_act;
}
