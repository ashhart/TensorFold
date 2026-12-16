// Safetensors, GGUF, TFQ3 (.tffpw), TFQ5 (.tffp5), and QK4 (.vktf) weight loader for Vulkan GPU buffers.
const std = @import("std");
const gpu = @import("gpu.zig");
const os = @import("os.zig");
const st = @import("safetensors.zig");
const gguf = @import("gguf.zig");
const cfg_mod = @import("config.zig");
const kops = @import("kernels_ops.zig");
const kpack = @import("kernels_pack.zig");
const pcache = @import("pack_cache.zig");
const tfq3 = @import("tfq3.zig");
const tfq5 = @import("tfq5.zig");
const ergo = @import("ergo.zig");
const weights_arena = @import("weights_arena.zig");
const weights_layers = @import("weights_layers.zig");
const weights_mla = @import("weights_mla.zig");
const weights_moe = @import("weights_moe.zig");
const weights_ergo = @import("weights_ergo.zig");
const weights_gguf = @import("weights_gguf.zig");
pub const loadGgufLinear = weights_gguf.loadGgufLinear;
pub const loadGgufFullAttnLayer = weights_gguf.loadGgufFullAttnLayer;
pub const loadGgufStackedExpert = weights_gguf.loadGgufStackedExpert;
pub const loadGgufMoeLayer = weights_gguf.loadGgufMoeLayer;
pub const loadErgoLinear = weights_ergo.loadErgoLinear;
pub const loadErgoStacked3dTransposed = weights_ergo.loadErgoStacked3dTransposed;
pub const loadErgo = weights_ergo.loadErgo;
pub const loadStacked3DExpert = weights_moe.loadStacked3DExpert;
pub const loadPerExpertStacked = weights_moe.loadPerExpertStacked;
pub const loadSwigluMoeLayer = weights_moe.loadSwigluMoeLayer;
pub const loadNemotronH = weights_moe.loadNemotronH;
pub const assembleMlaKvBFromMlx = weights_mla.assembleMlaKvBFromMlx;
pub const loadMlaLayer = weights_mla.loadMlaLayer;
pub const AffineQuantLayout = weights_layers.AffineQuantLayout;
pub const validateAffineQuantGeometry = weights_layers.validateAffineQuantGeometry;
pub const dequantAffineToU16 = weights_layers.dequantAffineToU16;
pub const loadEmbed = weights_layers.loadEmbed;
pub const loadLinearFromTensors = weights_layers.loadLinearFromTensors;
pub const loadLinearLayer = weights_layers.loadLinearLayer;
pub const loadFullAttnLayer = weights_layers.loadFullAttnLayer;
pub const splitLinearByRows = weights_layers.splitLinearByRows;
pub const loadLinearAttnLayer = weights_layers.loadLinearAttnLayer;
pub const loadShortConvLayer = weights_layers.loadShortConvLayer;
pub const PackContext = weights_arena.PackContext;
pub const WeightArena = weights_arena.WeightArena;

pub const ModelConfig = cfg_mod.ModelConfig;
const LayerKind = cfg_mod.LayerKind;
pub const Buffer = gpu.Buffer;
pub const BufferRef = gpu.BufferRef;

pub const LoadOptions = struct {
    force_zero_copy: bool = false,
    no_pack: bool = false,
};

pub fn isQuantizedGgmlType(t: gguf.GgmlType) bool {
    return switch (t) {
        .q4_0, .q4_1, .q5_0, .q5_1, .q8_0, .q4_k, .q5_k, .q6_k => true,
        else => false,
    };
}

pub const LinearKind = enum {
    f16,
    bf16,
    q4,
    q8,
    qk4,
    tfq3,
    tfq5,
};

pub const LinearWeight = struct {
    kind: LinearKind,
    w: BufferRef,
    scales: BufferRef = .{},
    biases: BufferRef = .{},
    n: u32,
    k: u32,
    group_size: u16 = 64,
    scale_is_bf16: bool = true,
    bits: u8 = 4,
    fwht_rotated: bool = false,
    tfq5_mat: ?tfq5.Tfq5Matrix = null,
};

pub const NormWeight = struct {
    ref: BufferRef,
    dtype: kops.WeightDType,
};

pub const EmbedWeight = struct {
    codes: BufferRef,
    scales: BufferRef = .{},
    biases: BufferRef = .{},
    mode: kops.EmbedMode,
};

pub const FullAttnWeights = struct {
    q_proj: LinearWeight,
    k_proj: LinearWeight,
    v_proj: ?LinearWeight = null,
    o_proj: LinearWeight,
    q_bias: ?NormWeight = null,
    k_bias: ?NormWeight = null,
    v_bias: ?NormWeight = null,
    q_norm: ?NormWeight = null,
    k_norm: ?NormWeight = null,
};

pub const LinearAttnWeights = struct {
    in_proj_qkv: LinearWeight,
    in_proj_z: LinearWeight,
    in_proj_a: LinearWeight,
    in_proj_b: LinearWeight,
    out_proj: LinearWeight,
    conv_weight: NormWeight,
    a_log: BufferRef,
    dt_bias: NormWeight,
    gdn_norm: NormWeight,
};

pub const MambaLayerWeights = struct {
    in_proj: LinearWeight = undefined,
    out_proj: LinearWeight = undefined,
    conv_weight: NormWeight = .{ .ref = .{}, .dtype = .bf16 },
    conv_bias: ?NormWeight = null,
    a_log: BufferRef = .{},
    dt_bias: ?NormWeight = null,
    d_skip: ?NormWeight = null,
    mamba_norm: ?NormWeight = null,
};

pub const ShortConvLayerWeights = struct {
    in_proj: LinearWeight = undefined,
    out_proj: LinearWeight = undefined,
    conv_weight: NormWeight = .{ .ref = .{}, .dtype = .bf16 },
    in_bias: ?NormWeight = null,
    conv_bias: ?NormWeight = null,
    out_bias: ?NormWeight = null,
};

pub const MlaLayerWeights = struct {
    has_q_lora: bool = false,
    q_proj: LinearWeight = undefined,
    q_a_proj: LinearWeight = undefined,
    q_a_norm: NormWeight = .{ .ref = .{}, .dtype = .bf16 },
    q_b_proj: LinearWeight = undefined,
    kv_a_proj: LinearWeight = undefined,
    kv_a_norm: NormWeight = .{ .ref = .{}, .dtype = .bf16 },
    kv_b_proj: LinearWeight = undefined,
    o_proj: LinearWeight = undefined,
    q_a_bias: ?NormWeight = null,
    kv_a_bias: ?NormWeight = null,
};

pub const ExpertStorage = enum {
    qk4,
    q4,
    bf16,
    tfq5,
};

pub const ErgoLayerWeights = struct {
    wqkv: LinearWeight = undefined,
    wo: LinearWeight = undefined,
    q_norm: NormWeight = .{ .ref = .{}, .dtype = .bf16 },
    k_norm: NormWeight = .{ .ref = .{}, .dtype = .bf16 },
    post_attn_res: ergo.ErgoResidualCoeffs = .{},
    post_ffn_res: ergo.ErgoResidualCoeffs = .{},
    expert_output_norm: ?NormWeight = null,
    shared_output_norm: ?NormWeight = null,
    tfq5_moe: ?*const tfq5.Tfq5MoeLayer = null,
};

pub const StackedExpertWeight = struct {
    storage: ExpertStorage = .bf16,
    w: BufferRef = .{},
    scales: BufferRef = .{},
    biases: BufferRef = .{},
    n_experts: u32 = 0,
    n: u32 = 0,
    k: u32 = 0,
    group_size: u16 = 64,
    scale_is_bf16: bool = true,
};

pub const MoeWeights = struct {
    gate_proj: LinearWeight = undefined,
    gate_bias: ?NormWeight = null,
    is_relu2: bool = false,
    fc1_or_gate: StackedExpertWeight = .{},
    up: ?StackedExpertWeight = null,
    down: StackedExpertWeight = .{},
    has_shared: bool = false,
    shared_gate: ?LinearWeight = null,
    shared_up: ?LinearWeight = null,
    shared_down: ?LinearWeight = null,
    shared_gate_vec: ?LinearWeight = null,
};

pub const LayerWeights = struct {
    kind: LayerKind = .full,
    is_moe: bool = false,
    input_norm: NormWeight = .{ .ref = .{}, .dtype = .bf16 },
    post_attn_norm: NormWeight = .{ .ref = .{}, .dtype = .bf16 },
    pre_ff_norm: ?NormWeight = null,
    post_ff_norm: ?NormWeight = null,
    full: FullAttnWeights = undefined,
    linear: LinearAttnWeights = undefined,
    mamba: MambaLayerWeights = undefined,
    short_conv: ShortConvLayerWeights = undefined,
    mla: MlaLayerWeights = undefined,
    moe: MoeWeights = undefined,
    gate_proj: ?LinearWeight = null,
    up_proj: ?LinearWeight = null,
    gate_up_proj: ?LinearWeight = null,
    down_proj: LinearWeight = undefined,
};

pub const ModelWeights = struct {
    a: std.mem.Allocator,
    ctx: *gpu.Context,
    buffers: std.ArrayList(Buffer) = .empty,
    keep_maps: std.ArrayList([]const u8) = .empty,
    pack_cache: ?pcache.PackCache = null,
    tfq3_store: ?tfq3.Store = null,
    tfq5_store: ?tfq5.Store = null,
    embed: EmbedWeight,
    final_norm: NormWeight,
    lm_head: LinearWeight,
    layers: []LayerWeights,
    ergo_layers: []ErgoLayerWeights = &.{},
    inv_freq: BufferRef,
    inv_freq_local: BufferRef,
    norm_plus_one: bool = false,
    total_bytes: usize = 0,
    zero_copy_bytes: usize = 0,
    qk4_packed_tensors: usize = 0,
    qk4_cache_hits: usize = 0,
    tfq3_tensors: usize = 0,
    tfq5_tensors: usize = 0,

    pub fn deinit(self: *ModelWeights) void {
        if (self.ergo_layers.len > 0) self.a.free(self.ergo_layers);
        self.a.free(self.layers);
        for (self.buffers.items) |b| self.ctx.freeBuffer(b);
        self.buffers.deinit(self.a);
        for (self.keep_maps.items) |m| os.unmapFile(m);
        self.keep_maps.deinit(self.a);
        if (self.pack_cache) |*pc| pc.deinit();
        if (self.tfq3_store) |*ts| ts.deinit();
        if (self.tfq5_store) |*ts| ts.deinit();
    }

    pub fn load(a: std.mem.Allocator, ctx: *gpu.Context, c: ModelConfig, model_dir: []const u8, force_zero_copy: bool) !ModelWeights {
        return loadEx(a, ctx, c, model_dir, .{ .force_zero_copy = force_zero_copy });
    }

    pub const loadEx = @import("weights_load.zig").loadEx;

    pub const loadFromGguf = @import("weights_gguf_load.zig").loadFromGguf;
};

pub const ExtShard = struct {
    base: usize,
    len: usize,
    buf: Buffer,
};

pub fn align64(n: usize) usize {
    return (n + 63) & ~@as(usize, 63);
}

inline fn bf16ToF32(bits: u16) f32 {
    return @bitCast(@as(u32, bits) << 16);
}

pub inline fn f32ToBf16(x: f32) u16 {
    const u: u32 = @bitCast(x);
    if (u & 0x7FFF_FFFF > 0x7F80_0000) return @truncate((u >> 16) | 0x0040); // NaN: the bias would carry it to Inf or 0
    const lsb = (u >> 16) & 1;
    return @intCast((u +% 0x7FFF +% lsb) >> 16);
}

pub inline fn f32ToF16Bits(x: f32) u16 {
    const h: f16 = @floatCast(x);
    return @bitCast(h);
}

inline fn f16BitsToF32(bits: u16) f32 {
    const h: f16 = @bitCast(bits);
    return @floatCast(h);
}

pub fn readScalarF32(t: st.Tensor, idx: usize) f32 {
    return switch (t.dtype) {
        .f32 => t.asSlice(f32)[idx],
        .bf16 => bf16ToF32(t.asSlice(u16)[idx]),
        .f16 => f16BitsToF32(t.asSlice(u16)[idx]),
        else => 0.0,
    };
}

fn stToWeightDType(dt: st.DType) ?kops.WeightDType {
    return switch (dt) {
        .f32 => .f32,
        .f16 => .f16,
        .bf16 => .bf16,
        else => null,
    };
}

pub fn loadNorm(arena: *WeightArena, t: st.Tensor) !NormWeight {
    if (stToWeightDType(t.dtype)) |wdt| {
        return .{ .ref = try arena.uploadRaw(t.bytes), .dtype = wdt };
    }
    return error.UnsupportedDType;
}

pub fn loadAsF32(arena: *WeightArena, t: st.Tensor) !BufferRef {
    if (t.dtype == .f32) {
        return arena.uploadRaw(t.bytes);
    }
    if (stToWeightDType(t.dtype) == null) return error.UnsupportedDType;
    const n = t.elemCount();
    const tmp = try arena.a.alloc(f32, n);
    defer arena.a.free(tmp);
    for (0..n) |i| tmp[i] = readScalarF32(t, i);
    return arena.uploadBytes(std.mem.sliceAsBytes(tmp));
}

/// A converted tensor's u16 buffer as bytes, keeping its 2-byte alignment so the caller frees it as it was allocated.
const OwnedU16Bytes = ?[]align(2) u8;

pub fn loadAsBf16Bytes(a: std.mem.Allocator, t: st.Tensor) !struct { bytes: []const u8, owned: OwnedU16Bytes } {
    if (t.dtype == .bf16) return .{ .bytes = t.bytes, .owned = null };
    if (stToWeightDType(t.dtype) == null) return error.UnsupportedDType;
    const n = t.elemCount();
    const out = try a.alloc(u16, n);
    for (0..n) |i| out[i] = f32ToBf16(readScalarF32(t, i));
    const raw = std.mem.sliceAsBytes(out);
    return .{ .bytes = raw, .owned = @constCast(raw) };
}

pub fn tensorAsScaleU16Bytes(a: std.mem.Allocator, t: st.Tensor) !struct { bytes: []const u8, owned: OwnedU16Bytes, is_bf16: bool } {
    if (t.dtype == .bf16) return .{ .bytes = t.bytes, .owned = null, .is_bf16 = true };
    if (t.dtype == .f16) return .{ .bytes = t.bytes, .owned = null, .is_bf16 = false };
    if (t.dtype == .f32) {
        const n = t.elemCount();
        const out = try a.alloc(u16, n);
        const src = t.asSlice(f32);
        for (0..n) |i| out[i] = f32ToBf16(src[i]);
        const raw = std.mem.sliceAsBytes(out);
        return .{ .bytes = raw, .owned = @constCast(raw), .is_bf16 = true };
    }
    return error.UnsupportedDType;
}

pub fn loadScaleOrBiasU16(arena: *WeightArena, t: st.Tensor) !struct { ref: BufferRef, is_bf16: bool } {
    const conv = try tensorAsScaleU16Bytes(arena.a, t);
    defer if (conv.owned) |ow| arena.a.free(ow);
    const ref = if (conv.owned != null) try arena.uploadBytes(conv.bytes) else try arena.uploadRaw(conv.bytes);
    return .{ .ref = ref, .is_bf16 = conv.is_bf16 };
}

pub fn tiedLmHeadFromEmbed(embed: EmbedWeight, vocab: usize, hidden: usize) !LinearWeight {
    const n: u32 = @intCast(vocab);
    const k: u32 = @intCast(hidden);
    return switch (embed.mode) {
        .bf16 => .{ .kind = .bf16, .w = embed.codes, .n = n, .k = k },
        .f16 => .{ .kind = .f16, .w = embed.codes, .n = n, .k = k },
        .f32 => error.UnsupportedDType,
        .q4_g64_bf16 => .{ .kind = .q4, .w = embed.codes, .scales = embed.scales, .biases = embed.biases, .n = n, .k = k, .group_size = 64, .scale_is_bf16 = true },
        .q4_g64_f16 => .{ .kind = .q4, .w = embed.codes, .scales = embed.scales, .biases = embed.biases, .n = n, .k = k, .group_size = 64, .scale_is_bf16 = false },
        .q8_g64_bf16 => .{ .kind = .q8, .w = embed.codes, .scales = embed.scales, .biases = embed.biases, .n = n, .k = k, .group_size = 64, .scale_is_bf16 = true, .bits = 8 },
        .q8_g64_f16 => .{ .kind = .q8, .w = embed.codes, .scales = embed.scales, .biases = embed.biases, .n = n, .k = k, .group_size = 64, .scale_is_bf16 = false, .bits = 8 },
    };
}

pub fn gatherRowSubset(a: std.mem.Allocator, src_bytes: []const u8, row_bytes: usize, rows: []const usize) ![]u8 {
    const out = try a.alloc(u8, rows.len * row_bytes);
    for (rows, 0..) |r, di| {
        @memcpy(out[di * row_bytes ..][0..row_bytes], src_bytes[r * row_bytes ..][0..row_bytes]);
    }
    return out;
}

pub inline fn dequantAffineElem(w_u32: []align(1) const u32, s: st.Tensor, b: st.Tensor, row_idx: usize, col: usize, k: usize, bits: usize, gs: usize) f32 {
    const words_per_row = (k * bits) / 32;
    const bit_off = col * bits;
    const wi = row_idx * words_per_row + (bit_off >> 5);
    const rem: u5 = @intCast(bit_off & 31);
    const mask: u32 = (@as(u32, 1) << @intCast(bits)) - 1;
    var code: u32 = (w_u32[wi] >> rem) & mask;
    if (@as(usize, rem) + bits > 32) {
        const hi_shift: u5 = @intCast(32 - @as(usize, rem));
        code |= (w_u32[wi + 1] << hi_shift) & mask;
    }
    const groups = k / gs;
    const sb_idx = row_idx * groups + (col / gs);
    return @as(f32, @floatFromInt(code)) * readScalarF32(s, sb_idx) + readScalarF32(b, sb_idx);
}

pub fn loadErgoResidual(
    arena: *WeightArena,
    ckpt: *const st.Checkpoint,
    prefix: []const u8,
    li: usize,
    suffix: []const u8,
) !ergo.ErgoResidualCoeffs {
    var nb: [160]u8 = undefined;
    const t = try getLayer(ckpt, &nb, prefix, li, suffix);
    const n = t.elemCount();
    const s_f32 = try arena.a.alloc(f32, n);
    defer arena.a.free(s_f32);
    for (0..n) |i| s_f32[i] = readScalarF32(t, i);
    const ab = try ergo.precomputeResidualAlphaBeta(arena.a, s_f32);
    defer ab.deinit(arena.a);
    return .{
        .alpha = try arena.uploadBytes(std.mem.sliceAsBytes(ab.alpha)),
        .beta = try arena.uploadBytes(std.mem.sliceAsBytes(ab.beta)),
    };
}

pub fn loadGgufNorm(arena: *WeightArena, gf: *gguf.GgufFile, name: []const u8) !NormWeight {
    const t = gf.getTensor(name) orelse return error.MissingTensor;
    const vals = try gf.readTensorAsF32(arena.a, t);
    defer arena.a.free(vals);
    const ref = try arena.uploadBytes(std.mem.sliceAsBytes(vals));
    return .{ .ref = ref, .dtype = .f32 };
}

pub fn computeRopeInvFreqs(c: ModelConfig, rope_freqs_opt: ?[]const f32, inv_f: []f32) void {
    if (c.is_gemma4) {
        const gdim: f64 = @floatFromInt(c.maxHeadDim());
        const g_rot_pairs: usize = @intFromFloat(@round(gdim * c.global_partial_rotary / 2.0));
        for (0..inv_f.len) |i| {
            if (i < g_rot_pairs) {
                const exp_arg = (2.0 * @as(f64, @floatFromInt(i))) / gdim;
                var freq = 1.0 / std.math.pow(f64, c.rope_theta, exp_arg);
                if (rope_freqs_opt) |rf| {
                    if (i < rf.len and rf[i] > 0.0) freq /= @as(f64, rf[i]);
                }
                inv_f[i] = @floatCast(freq);
            } else {
                inv_f[i] = 0.0;
            }
        }
    } else {
        const rdims: f64 = @floatFromInt(@max(@as(usize, 2), c.rope_dims));
        for (0..inv_f.len) |i| {
            const exp_arg = (2.0 * @as(f64, @floatFromInt(i))) / rdims;
            var freq = 1.0 / std.math.pow(f64, c.rope_theta, exp_arg);
            switch (c.rope_type) {
                .default => {},
                .linear => freq /= c.rope_factor,
                .llama3 => {
                    const wavelen = 2.0 * std.math.pi / freq;
                    const low_wl = c.rope_orig_max_pos / c.rope_low_freq_factor;
                    const high_wl = c.rope_orig_max_pos / c.rope_high_freq_factor;
                    if (wavelen > low_wl) {
                        freq /= c.rope_factor;
                    } else if (wavelen >= high_wl) {
                        const smooth = (c.rope_orig_max_pos / wavelen - c.rope_low_freq_factor) /
                            (c.rope_high_freq_factor - c.rope_low_freq_factor);
                        freq = (1.0 - smooth) * (freq / c.rope_factor) + smooth * freq;
                    }
                },
                .yarn => {
                    const cd_low = (rdims * @log(c.rope_orig_max_pos / (c.rope_beta_fast * 2.0 * std.math.pi))) / (2.0 * @log(c.rope_theta));
                    const cd_high = (rdims * @log(c.rope_orig_max_pos / (c.rope_beta_slow * 2.0 * std.math.pi))) / (2.0 * @log(c.rope_theta));
                    const low_d = @max(@as(f64, 0.0), @floor(cd_low));
                    var high_d = @min(rdims - 1.0, @ceil(cd_high));
                    if (low_d == high_d) high_d += 0.001;
                    const lin = std.math.clamp((@as(f64, @floatFromInt(i)) - low_d) / (high_d - low_d), 0.0, 1.0);
                    const mask = 1.0 - lin;
                    freq = freq * ((1.0 - mask) / c.rope_factor + mask);
                },
            }
            if (rope_freqs_opt) |rf| {
                if (i < rf.len and rf[i] > 0.0) {
                    freq /= @as(f64, rf[i]);
                }
            }
            inv_f[i] = @floatCast(freq);
        }
    }
}

const RopeInvFreqRefs = struct {
    global: BufferRef,
    local: BufferRef,
};

pub fn buildRopeInvFreqsWithScale(
    a: std.mem.Allocator,
    arena: *WeightArena,
    c: ModelConfig,
    rope_freqs_opt: ?[]const f32,
) !RopeInvFreqRefs {
    const rope_pairs = @max(@as(usize, 32), @max(c.rope_dims / 2, c.maxHeadDim() / 2));
    const local_pairs = @max(@as(usize, 32), c.head_dim / 2);

    const inv_f = try a.alloc(f32, rope_pairs);
    defer a.free(inv_f);
    computeRopeInvFreqs(c, rope_freqs_opt, inv_f);

    const inv_loc = try a.alloc(f32, local_pairs);
    defer a.free(inv_loc);
    const ldims: f64 = @floatFromInt(@max(@as(usize, 2), c.head_dim));
    for (0..local_pairs) |i| {
        const exp_arg = (2.0 * @as(f64, @floatFromInt(i))) / ldims;
        inv_loc[i] = @floatCast(1.0 / std.math.pow(f64, c.rope_local_theta, exp_arg));
    }

    return .{
        .global = try arena.uploadBytes(std.mem.sliceAsBytes(inv_f)),
        .local = try arena.uploadBytes(std.mem.sliceAsBytes(inv_loc)),
    };
}

pub fn buildRopeInvFreqs(a: std.mem.Allocator, arena: *WeightArena, c: ModelConfig) !RopeInvFreqRefs {
    return buildRopeInvFreqsWithScale(a, arena, c, null);
}

pub fn getPrefixed(ckpt: *const st.Checkpoint, prefix: []const u8, suffix: []const u8) !st.Tensor {
    var buf: [160]u8 = undefined;
    const key = std.fmt.bufPrint(&buf, "{s}{s}", .{ prefix, suffix }) catch return error.NameTooLong;
    return ckpt.get(key);
}

pub fn getPrefixedOpt(ckpt: *const st.Checkpoint, prefix: []const u8, suffix: []const u8) ?st.Tensor {
    var buf: [160]u8 = undefined;
    const key = std.fmt.bufPrint(&buf, "{s}{s}", .{ prefix, suffix }) catch return null;
    return ckpt.getOptional(key);
}

pub fn getLayer(ckpt: *const st.Checkpoint, buf: *[160]u8, prefix: []const u8, layer: usize, suffix: []const u8) !st.Tensor {
    const key = std.fmt.bufPrint(buf, "{s}layers.{d}.{s}", .{ prefix, layer, suffix }) catch return error.NameTooLong;
    return ckpt.get(key);
}

pub fn getLayerOpt(ckpt: *const st.Checkpoint, buf: *[160]u8, prefix: []const u8, layer: usize, suffix: []const u8) ?st.Tensor {
    const key = std.fmt.bufPrint(buf, "{s}layers.{d}.{s}", .{ prefix, layer, suffix }) catch return null;
    return ckpt.getOptional(key);
}

fn bf16Rne(u: u32) u16 {
    return @truncate((u +% 0x7FFF +% ((u >> 16) & 1)) >> 16);
}

test "f32ToBf16 keeps every NaN a quiet NaN with its sign and rounds every other value as before" {
    const nans = [_]u32{ 0x7F80_0001, 0x7FBF_FFFF, 0x7FC0_0000, 0x7FFF_FFFF, 0xFF80_0001, 0xFFFF_FFFF, 0x7F80_8000 };
    for (nans) |u| {
        const h = f32ToBf16(@bitCast(u));
        try std.testing.expect(h & 0x7F80 == 0x7F80 and h & 0x0040 != 0);
        try std.testing.expectEqual(@as(u16, @truncate(u >> 31)), h >> 15);
        try std.testing.expectEqual(@as(u16, @truncate(u >> 16)) | 0x0040, h);
    }
    const edges = [_]u32{ 0, 0x8000_0000, 1, 0x0000_8000, 0x0001_8000, 0x3F80_8000, 0x3F81_8000, 0x7F80_0000 };
    for (edges) |u| try std.testing.expectEqual(bf16Rne(u), f32ToBf16(@bitCast(u)));
    const max_finite: f32 = @bitCast(@as(u32, 0x7F7F_FFFF));
    try std.testing.expectEqual(@as(u16, 0x7F80), f32ToBf16(max_finite)); // rounds to Inf, as before
    var u: u32 = 0;
    while (true) : (u += 0x0001_0003) {
        const h = f32ToBf16(@bitCast(u));
        if (u & 0x7FFF_FFFF > 0x7F80_0000) {
            try std.testing.expect(h & 0x7FC0 == 0x7FC0);
        } else try std.testing.expectEqual(bf16Rne(u), h);
        if (u > 0xFFFE_FFFF) break;
    }
}

test "loadAsBf16Bytes and tensorAsScaleU16Bytes upload F32 NaNs as NaNs" {
    const a = std.testing.allocator;
    const vals = [_]u32{ 0x3F80_0000, 0x7F80_0001, 0xFFFF_FFFF, 0x7FFF_FFFF, 0xFF80_0000 };
    var t = st.Tensor{ .bytes = std.mem.sliceAsBytes(&vals), .dtype = .f32, .rank = 1 };
    t.shape[0] = vals.len;
    const want = [_]u16{ 0x3F80, 0x7FC0, 0xFFFF, 0x7FFF, 0xFF80 };
    const bf = try loadAsBf16Bytes(a, t);
    defer a.free(bf.owned.?);
    try std.testing.expectEqualSlices(u8, std.mem.sliceAsBytes(&want), bf.bytes);
    const sc = try tensorAsScaleU16Bytes(a, t);
    defer a.free(sc.owned.?);
    try std.testing.expect(sc.is_bf16);
    try std.testing.expectEqualSlices(u8, std.mem.sliceAsBytes(&want), sc.bytes);
}

test "float converters refuse integer and unknown dtypes instead of zero-filling them" {
    const bytes = [_]u8{ 1, 2, 3, 4, 5, 6, 7, 8 };
    for ([_]st.DType{ .u8, .i8, .u32, .other }) |dt| {
        var t = st.Tensor{ .bytes = &bytes, .dtype = dt, .rank = 1 };
        t.shape[0] = bytes.len / dt.byteSize();
        try std.testing.expectError(error.UnsupportedDType, loadAsBf16Bytes(std.testing.allocator, t));
        try std.testing.expectError(error.UnsupportedDType, loadAsF32(undefined, t));
    }
}
