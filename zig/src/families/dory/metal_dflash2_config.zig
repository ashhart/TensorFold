//! 2DSD-DFlash NVFP4 drafter config and ModelOpt weight loader for Dory 1.0 on Metal.
const std = @import("std");
const lanes = @import("lanes");
const ck = @import("../../core/checkpoint_metal.zig");
const cfg = @import("config.zig");
const schedule = @import("schedule.zig");

pub const max_layers = 8;
pub const max_taps = 5;
pub const max_block = 16;
pub const max_streams = 32;
pub const global_window: u32 = 16384;

pub const Error = error{
    NotDoryDFlash2,
    UnsupportedDoryDFlash2,
    UnexpectedDoryDFlashTensor,
    UnusedDoryDFlashTensors,
} || std.mem.Allocator.Error;

/// Parsed 2DSD-DFlash drafter geometry plus mapped virtual target step indices for `target.loops`.
pub const Config = struct {
    layers: u32,
    heads: u32,
    kv_heads: u32,
    head_dim: u32,
    hidden: u32,
    ffn: u32,
    vocab: u32,
    block: u32,
    mask_token_id: u32,
    tap_count: u32,
    /// Virtual step indices into `schedule.build(target)` for tap capture.
    taps: [max_taps]u32,
    /// Virtual step indices into `schedule.build(target.withLoops(1))` for r1=1 inner cascade tap capture.
    r1_taps: [max_taps]u32 = @splat(0),
    theta: f64,
    eps: f32,

    pub fn qDim(c: *const Config) usize {
        return @as(usize, c.heads) * c.head_dim;
    }

    pub fn kvDim(c: *const Config) usize {
        return @as(usize, c.kv_heads) * c.head_dim;
    }

    pub fn ring(c: *const Config) u32 {
        return std.mem.alignForward(u32, global_window + c.block, 128);
    }

    pub fn ringFor(c: *const Config, capacity: usize) u32 {
        const cap_u32: u32 = @intCast(@min(capacity, @as(usize, global_window)));
        return std.mem.alignForward(u32, @max(cap_u32, c.block) + c.block, 128);
    }
};

/// A ModelOpt NVFP4 (g=16, rank-0/1 F32 weight_scale_2) projection [n, k].
pub const Fp4Linear = struct {
    w: ck.Tensor, // U8 [n, k/2]
    scale: ck.Tensor, // F8_E4M3 [n, k/16]
    global: f32,
    n: usize,
    k: usize,
};

pub const Layer = struct {
    in_norm: ck.Tensor,
    post_norm: ck.Tensor,
    q_norm: ck.Tensor,
    k_norm: ck.Tensor,
    q: Fp4Linear,
    k: Fp4Linear,
    v: Fp4Linear,
    o: Fp4Linear,
    gate: Fp4Linear,
    up: Fp4Linear,
    down: Fp4Linear,
};

pub const Weights = struct {
    mask_embedding: ck.Tensor, // BF16 [hidden]
    fc: Fp4Linear, // [hidden, tap_count * hidden]
    hidden_norm: ck.Tensor, // BF16 [hidden]
    norm: ck.Tensor, // BF16 [hidden]
    layers: [max_layers]Layer = undefined,
    layer_count: usize = 0,
};

pub fn wrap(gpa: std.mem.Allocator, target: lanes.backend.Backend, drafter: lanes.drafter.Drafter) !lanes.drafted.Drafted {
    var w = try lanes.drafted.Drafted.init(gpa, target, drafter);
    w.first_rows = true;
    return w;
}

/// Map a physical Dory sublayer index (`feature_layers_per_loop`) to its virtual step index on the final loop.
pub fn mapPhysicalTap(target: *const cfg.Config, sub: usize) !u32 {
    if (sub >= target.sublayers) return error.UnsupportedDoryDFlash2;
    if (sub < target.input) return @intCast(sub);
    if (sub < target.input + target.recurrent) {
        return @intCast(target.input + (target.loops - 1) * target.recurrent + (sub - target.input));
    }
    return @intCast(target.input + target.loops * target.recurrent + (sub - target.input - target.recurrent));
}

fn reqInt(o: std.json.ObjectMap, key: []const u8) Error!u32 {
    const v = o.get(key) orelse return error.NotDoryDFlash2;
    if (v != .integer or v.integer <= 0 or v.integer > std.math.maxInt(u32)) return error.UnsupportedDoryDFlash2;
    return @intCast(v.integer);
}

fn reqNum(o: std.json.ObjectMap, key: []const u8) Error!f64 {
    const v = o.get(key) orelse return error.NotDoryDFlash2;
    const f: f64 = switch (v) {
        .float => |x| x,
        .integer => |x| @floatFromInt(x),
        else => return error.UnsupportedDoryDFlash2,
    };
    if (!(f > 0) or !std.math.isFinite(f)) return error.UnsupportedDoryDFlash2;
    return f;
}

/// Parse 2DSD-DFlash `config.json` and validate compatibility with `target`.
pub fn parse(gpa: std.mem.Allocator, bytes: []const u8, target: *const cfg.Config) Error!Config {
    var doc = std.json.parseFromSlice(std.json.Value, gpa, bytes, .{}) catch return error.NotDoryDFlash2;
    defer doc.deinit();
    if (doc.value != .object) return error.NotDoryDFlash2;
    const o = doc.value.object;

    const arch = o.get("architectures") orelse return error.NotDoryDFlash2;
    if (arch != .array or arch.array.items.len != 1 or arch.array.items[0] != .string or
        !std.mem.eql(u8, arch.array.items[0].string, "DFlashDraftModel")) return error.NotDoryDFlash2;

    const mt = o.get("model_type") orelse return error.NotDoryDFlash2;
    if (mt != .string or !std.mem.eql(u8, mt.string, "qwen3")) return error.UnsupportedDoryDFlash2;

    const qc = o.get("quantization_config") orelse return error.UnsupportedDoryDFlash2;
    if (qc != .object) return error.UnsupportedDoryDFlash2;
    const qm = qc.object.get("quant_method") orelse return error.UnsupportedDoryDFlash2;
    const qa = qc.object.get("quant_algo") orelse return error.UnsupportedDoryDFlash2;
    const gs = qc.object.get("group_size") orelse return error.UnsupportedDoryDFlash2;
    if (qm != .string or !std.mem.eql(u8, qm.string, "modelopt") or
        qa != .string or !std.mem.eql(u8, qa.string, "W4A16_NVFP4") or
        gs != .integer or gs.integer != 16) return error.UnsupportedDoryDFlash2;

    const layers = try reqInt(o, "num_hidden_layers");
    const heads = try reqInt(o, "num_attention_heads");
    const kv_heads = try reqInt(o, "num_key_value_heads");
    const head_dim = try reqInt(o, "head_dim");
    const hidden = try reqInt(o, "hidden_size");
    const ffn = try reqInt(o, "intermediate_size");
    const vocab = try reqInt(o, "vocab_size");
    const block = try reqInt(o, "block_size");
    const eps: f32 = @floatCast(try reqNum(o, "rms_norm_eps"));
    const theta = try reqNum(o, "rope_theta");

    if (layers == 0 or layers > max_layers or block < 2 or block > max_block) return error.UnsupportedDoryDFlash2;
    if (hidden != target.hidden or vocab != target.vocab or head_dim != target.head_dim) return error.UnsupportedDoryDFlash2;
    if (kv_heads == 0 or heads % kv_heads != 0 or (heads / kv_heads) > 32 or head_dim % 16 != 0 or head_dim > 256 or hidden % 16 != 0 or ffn % 16 != 0) return error.UnsupportedDoryDFlash2;

    const dfc = o.get("dflash_config") orelse return error.NotDoryDFlash2;
    if (dfc != .object) return error.NotDoryDFlash2;
    const mask_id = if (dfc.object.get("mask_token_id")) |mv|
        (if (mv == .integer and mv.integer >= 0 and mv.integer < vocab) @as(u32, @intCast(mv.integer)) else return error.UnsupportedDoryDFlash2)
    else
        0;

    var taps: [max_taps]u32 = @splat(0);
    var r1_taps: [max_taps]u32 = @splat(0);
    var tap_count: u32 = 0;
    const sched = schedule.build(target.*);
    const t_r1 = target.withLoops(1) catch return error.UnsupportedDoryDFlash2;

    if (o.get("loopedtf_drafter")) |ld| if (ld == .object) if (ld.object.get("feature_layers_per_loop")) |fl| {
        if (fl != .array or fl.array.items.len == 0 or fl.array.items.len > max_taps) return error.UnsupportedDoryDFlash2;
        for (fl.array.items, 0..) |item, i| {
            if (item != .integer or item.integer < 0) return error.UnsupportedDoryDFlash2;
            taps[i] = try mapPhysicalTap(target, @intCast(item.integer));
            r1_taps[i] = try mapPhysicalTap(&t_r1, @intCast(item.integer));
        }
        tap_count = @intCast(fl.array.items.len);
    };
    if (tap_count == 0) {
        const tl = dfc.object.get("target_layer_ids") orelse return error.NotDoryDFlash2;
        if (tl != .array or tl.array.items.len == 0 or tl.array.items.len > max_taps) return error.UnsupportedDoryDFlash2;
        for (tl.array.items, 0..) |item, i| {
            if (item != .integer or item.integer < 0 or @as(usize, @intCast(item.integer)) >= sched.len) return error.UnsupportedDoryDFlash2;
            const tid: usize = @intCast(item.integer);
            taps[i] = @intCast(tid);
            if (tid < target.input) {
                r1_taps[i] = @intCast(tid);
            } else if (tid < target.input + target.loops * target.recurrent) {
                r1_taps[i] = @intCast(target.input + ((tid - target.input) % target.recurrent));
            } else {
                r1_taps[i] = @intCast(target.input + target.recurrent + (tid - target.input - target.loops * target.recurrent));
            }
        }
        tap_count = @intCast(tl.array.items.len);
    }

    return .{
        .layers = layers,
        .heads = heads,
        .kv_heads = kv_heads,
        .head_dim = head_dim,
        .hidden = hidden,
        .ffn = ffn,
        .vocab = vocab,
        .block = block,
        .mask_token_id = mask_id,
        .tap_count = tap_count,
        .taps = taps,
        .r1_taps = r1_taps,
        .theta = theta,
        .eps = eps,
    };
}

fn require(t: ck.Tensor, dtype: ck.DType, dims: []const usize) Error!void {
    if (t.dtype != dtype or t.rank != dims.len or t.rank > t.shape.len) return error.UnexpectedDoryDFlashTensor;
    if (!std.mem.eql(usize, t.shape[0..t.rank], dims)) return error.UnexpectedDoryDFlashTensor;
    var bytes: usize = dtype.size();
    for (dims) |d| bytes = std.math.mul(usize, bytes, d) catch return error.UnexpectedDoryDFlashTensor;
    if (t.bytes != bytes) return error.UnexpectedDoryDFlashTensor;
}

const Loader = struct {
    ckpt: *const ck.Checkpoint,
    used: usize = 0,
    buf: [256]u8 = undefined,

    fn get(l: *Loader, dtype: ck.DType, dims: []const usize, comptime fmt: []const u8, args: anytype) Error!ck.Tensor {
        const name = std.fmt.bufPrint(&l.buf, fmt, args) catch return error.UnexpectedDoryDFlashTensor;
        const t = l.ckpt.get(name) catch return error.UnexpectedDoryDFlashTensor;
        try require(t, dtype, dims);
        l.used += 1;
        return t;
    }

    fn bf16(l: *Loader, dims: []const usize, comptime fmt: []const u8, args: anytype) Error!ck.Tensor {
        return l.get(.bf16, dims, fmt, args);
    }

    fn fp4(l: *Loader, n: usize, k: usize, comptime fmt: []const u8, args: anytype) Error!Fp4Linear {
        if (k % 16 != 0) return error.UnsupportedDoryDFlash2;
        var base_buf: [224]u8 = undefined;
        const base = std.fmt.bufPrint(&base_buf, fmt, args) catch return error.UnexpectedDoryDFlashTensor;
        const w = try l.get(.u8, &.{ n, k / 2 }, "{s}.weight", .{base});
        const sc = try l.get(.f8_e4m3, &.{ n, k / 16 }, "{s}.weight_scale", .{base});
        const name_g = std.fmt.bufPrint(&l.buf, "{s}.weight_scale_2", .{base}) catch return error.UnexpectedDoryDFlashTensor;
        const g_t = l.ckpt.get(name_g) catch return error.UnexpectedDoryDFlashTensor;
        if (g_t.dtype != .f32 or g_t.bytes != 4 or !(g_t.rank == 0 or (g_t.rank == 1 and g_t.shape[0] == 1))) {
            return error.UnexpectedDoryDFlashTensor;
        }
        l.used += 1;
        const global = g_t.host(f32)[0];
        if (!std.math.isFinite(global) or global <= 0) return error.UnexpectedDoryDFlashTensor;
        return .{ .w = w, .scale = sc, .global = global, .n = n, .k = k };
    }
};

/// Load all 2DSD-DFlash NVFP4 + BF16 weights from `ckpt`; fails closed on missing or extra tensors.
pub fn load(ckpt: *const ck.Checkpoint, c: *const Config) Error!Weights {
    var l: Loader = .{ .ckpt = ckpt };
    const h: usize = c.hidden;
    const qd = c.qDim();
    const kvd = c.kvDim();
    const ffn: usize = c.ffn;

    var w: Weights = .{
        .mask_embedding = try l.bf16(&.{h}, "mask_embedding", .{}),
        .fc = try l.fp4(h, @as(usize, c.tap_count) * h, "fc", .{}),
        .hidden_norm = try l.bf16(&.{h}, "hidden_norm.weight", .{}),
        .norm = try l.bf16(&.{h}, "norm.weight", .{}),
        .layer_count = c.layers,
    };
    for (0..c.layers) |i| {
        w.layers[i] = .{
            .in_norm = try l.bf16(&.{h}, "layers.{d}.input_layernorm.weight", .{i}),
            .post_norm = try l.bf16(&.{h}, "layers.{d}.post_attention_layernorm.weight", .{i}),
            .q_norm = try l.bf16(&.{c.head_dim}, "layers.{d}.self_attn.q_norm.weight", .{i}),
            .k_norm = try l.bf16(&.{c.head_dim}, "layers.{d}.self_attn.k_norm.weight", .{i}),
            .q = try l.fp4(qd, h, "layers.{d}.self_attn.q_proj", .{i}),
            .k = try l.fp4(kvd, h, "layers.{d}.self_attn.k_proj", .{i}),
            .v = try l.fp4(kvd, h, "layers.{d}.self_attn.v_proj", .{i}),
            .o = try l.fp4(h, qd, "layers.{d}.self_attn.o_proj", .{i}),
            .gate = try l.fp4(ffn, h, "layers.{d}.mlp.gate_proj", .{i}),
            .up = try l.fp4(ffn, h, "layers.{d}.mlp.up_proj", .{i}),
            .down = try l.fp4(h, ffn, "layers.{d}.mlp.down_proj", .{i}),
        };
    }
    if (l.used != ckpt.tensors.count()) return error.UnusedDoryDFlashTensors;
    return w;
}

const testing = std.testing;

test "2DSD-DFlash NVFP4 config parses real 4B geometry and maps feature_layers_per_loop across R=1..4" {
    const target_txt = try cfg.pinnedText(testing.allocator);
    defer testing.allocator.free(target_txt);
    var why: cfg.Why = .{};
    const base = try cfg.parse(testing.allocator, target_txt, &why);
    const t_r4 = try base.withLoops(4);
    const df_json =
        \\{"architectures":["DFlashDraftModel"],"model_type":"qwen3","block_size":16,
        \\"hidden_size":2560,"intermediate_size":7168,"head_dim":256,
        \\"num_attention_heads":16,"num_key_value_heads":4,"num_hidden_layers":5,
        \\"rms_norm_eps":1e-6,"rope_theta":10000000,"vocab_size":131072,
        \\"dflash_config":{"mask_token_id":999,"target_layer_ids":[3,139,155,171,187]},
        \\"loopedtf_drafter":{"feature_layers_per_loop":[3,19,35,51,67],"target_loops":4},
        \\"quantization_config":{"quant_method":"modelopt","quant_algo":"W4A16_NVFP4","group_size":16}}
    ;
    const c4 = try parse(testing.allocator, df_json, &t_r4);
    try testing.expectEqual(@as(u32, 5), c4.layers);
    try testing.expectEqual(@as(u32, 16), c4.block);
    try testing.expectEqualSlices(u32, &.{ 3, 139, 155, 171, 187 }, c4.taps[0..c4.tap_count]);

    const t_r2 = try base.withLoops(2);
    const c2 = try parse(testing.allocator, df_json, &t_r2);
    try testing.expectEqualSlices(u32, &.{ 3, 59, 75, 91, 107 }, c2.taps[0..c2.tap_count]);
}
