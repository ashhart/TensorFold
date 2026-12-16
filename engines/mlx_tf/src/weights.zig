//! Parallel weight loader & qk tile packer for Qwen3.5 / Qwen3.8 MLX 4-bit checkpoints.
//!
//! Fuses shared-input projections vertically at load time into single qk matrices:
//!   - GDN layers:  in_proj_all = [in_proj_qkv ; in_proj_z ; in_proj_b ; in_proj_a]
//!   - Attn layers: qkv_proj    = [q_proj ; k_proj ; v_proj]
//!   - All layers:  gate_up     = [gate_proj ; up_proj]
const std = @import("std");
const mtl = @import("metal4.zig");
const st = @import("safetensors.zig");
const cfg_mod = @import("config.zig");
const pcache = @import("pack_cache.zig");
const tfq3_mod = @import("tfq3.zig");
const tfq5_mod = @import("tfq5.zig");
const ergo_mod = @import("ergo.zig");
const weights_pack = @import("weights_pack.zig");
pub const copyRawAsBf16 = weights_pack.copyRawAsBf16;
const weights_moe = @import("weights_moe.zig");
const weights_nemotron = @import("weights_nemotron.zig");
const weights_ergo = @import("weights_ergo.zig");
const weights_mla = @import("weights_mla.zig");
pub const assembleMlaKvBFromMlx = weights_mla.assembleMlaKvBFromMlx;
pub const dequantAffineElem = weights_mla.dequantAffineElem;
pub const loadErgo = weights_ergo.loadErgo;
pub const loadNemotronH = weights_nemotron.loadNemotronH;
pub const loadSwigluMoeLayer = weights_moe.loadSwigluMoeLayer;
pub const packQkExperts = weights_moe.packQkExperts;
pub const quantizeEmbedBf16 = weights_pack.quantizeEmbedBf16;
pub const packInto = weights_pack.packInto;
pub const qk4MoeDimsOk = weights_pack.qk4MoeDimsOk;
pub const detectTensorSpec = weights_pack.detectTensorSpec;
pub const measureLinear = weights_pack.measureLinear;
pub const packAffineConcat = weights_pack.packAffineConcat;
pub const packBf16Concat = weights_pack.packBf16Concat;
pub const packLinearInto = weights_pack.packLinearInto;
pub const packQkConcat = weights_pack.packQkConcat;
pub const TensorSpec = weights_pack.TensorSpec;
pub const AffineSpec = weights_pack.AffineSpec;
pub const ModelConfig = cfg_mod.ModelConfig;
const LayerKind = cfg_mod.LayerKind;
pub const Buffer = mtl.Buffer;
pub const BufferRef = mtl.BufferRef;
pub extern "c" fn dispatch_apply_f(
    iterations: usize,
    queue: ?*anyopaque,
    context: ?*anyopaque,
    work: *const fn (?*anyopaque, usize) callconv(.c) void,
) void;
pub extern "c" fn dispatch_get_global_queue(identifier: isize, flags: usize) ?*anyopaque;
extern "c" fn getenv(name: [*:0]const u8) ?[*:0]const u8;
pub fn preferBf16() bool {
    // Raw BF16 weights always load as BF16: the engine adds no rounding of its own on load.
    return true;
}
pub const qk_nt: usize = 32;
pub const qk_gs: usize = 64;
pub const qk_codes_per_block: usize = qk_nt * qk_gs / 2; // 1024 bytes
pub const qk_block_bytes: usize = qk_codes_per_block + qk_nt * 4; // 1152 bytes (codes + interleaved scale/bias)
pub const SbDType = enum(u32) {
    bf16 = 0,
    f16 = 1,
    f32 = 2,
    pub fn elemBytes(self: SbDType) usize {
        return if (self == .f32) 4 else 2;
    }
    pub fn fromSt(dt: st.DType) SbDType {
        return switch (dt) {
            .bf16 => .bf16,
            .f16 => .f16,
            .f32 => .f32,
            else => .bf16,
        };
    }
};
pub const QkMatrix = struct {
    ref: BufferRef,
    n: u32,
    k: u32,
    pub fn groups(self: QkMatrix) u32 {
        return self.k / @as(u32, qk_gs);
    }
    pub fn tiles(self: QkMatrix) u32 {
        return self.n / @as(u32, qk_nt);
    }
    pub fn byteSize(n: usize, k: usize) usize {
        std.debug.assert(n % qk_nt == 0);
        std.debug.assert(k % qk_gs == 0);
        const tiles_n = n / qk_nt;
        const g = k / qk_gs;
        // +1 block slack for lookahead scale/bias prefetch in qk.metal
        return (tiles_n * g + 1) * qk_block_bytes;
    }
};
pub const AffineMatrix = struct {
    codes: BufferRef, // U32 [n, k * bits / 32]
    scales: BufferRef, // BF16/F16/F32 [n, k / gs]
    biases: BufferRef, // BF16/F16/F32 [n, k / gs]
    n: u32,
    k: u32,
    bits: u8, // 2, 3, 4, 5, 6, 8
    gs: u16, // 32, 64, 128
    sb_dtype: SbDType = .bf16,
};
pub const Bf16Matrix = struct {
    ref: BufferRef, // BF16 [n, k]
    n: u32,
    k: u32,
};
pub const Tfq3Matrix = struct {
    words: BufferRef, // U32 packed TFQ3 stream
    scales: BufferRef, // F16 [n/128, k/128]
    tables: BufferRef, // PWV3 16 KiB codebook
    n: u32,
    k: u32,
    bits: u8, // 3, 4, 5
    sr_split: u32 = 0, // >0 when pair-fused [R0, C] + [R1, C]
};
pub const Tfq5Matrix = tfq5_mod.Matrix;
pub const SubLinear = union(enum) {
    affine: AffineMatrix,
    bf16: Bf16Matrix,
    tfq3: Tfq3Matrix,
    tfq5: Tfq5Matrix,

    pub fn rowsOut(self: SubLinear) u32 {
        return switch (self) {
            .affine => |m| m.n,
            .bf16 => |m| m.n,
            .tfq3 => |m| m.n,
            .tfq5 => |m| m.orig_n,
        };
    }

    pub fn colsIn(self: SubLinear) u32 {
        return switch (self) {
            .affine => |m| m.k,
            .bf16 => |m| m.k,
            .tfq3 => |m| m.k,
            .tfq5 => |m| m.orig_k,
        };
    }
};

pub const ConcatLinear = struct {
    parts: [4]SubLinear = undefined,
    col_offs: [4]u32 = @splat(0),
    count: u8 = 0,
    n: u32 = 0,
    k: u32 = 0,
};

pub const LinearWeight = union(enum) {
    qk4: QkMatrix,
    affine: AffineMatrix,
    bf16: Bf16Matrix,
    tfq3: Tfq3Matrix,
    tfq5: Tfq5Matrix,
    concat: ConcatLinear,

    pub fn isQk4(self: LinearWeight) bool {
        return self == .qk4;
    }

    pub fn rowsOut(self: LinearWeight) u32 {
        return switch (self) {
            .qk4 => |m| m.n,
            .affine => |m| m.n,
            .bf16 => |m| m.n,
            .tfq3 => |m| m.n,
            .tfq5 => |m| m.orig_n,
            .concat => |m| m.n,
        };
    }

    pub fn colsIn(self: LinearWeight) u32 {
        return switch (self) {
            .qk4 => |m| m.k,
            .affine => |m| m.k,
            .bf16 => |m| m.k,
            .tfq3 => |m| m.k,
            .tfq5 => |m| m.orig_k,
            .concat => |m| m.k,
        };
    }

    pub fn tiles32(self: LinearWeight) u32 {
        return (self.rowsOut() + 31) / 32;
    }
};

pub const EmbedWeights = struct {
    codes: BufferRef, // U32 [vocab, hidden*bits/32] OR BF16/F16/F32 [vocab, hidden] when bits == 0
    scales: BufferRef, // unused when bits == 0
    biases: BufferRef, // unused when bits == 0
    bits: u8 = 4,
    gs: u16 = 64,
    sb_dtype: SbDType = .bf16,

    pub fn isFastQk4(self: EmbedWeights) bool {
        return self.bits == 4 and self.gs == 64 and self.sb_dtype == .bf16;
    }
};

pub const LinearLayerWeights = struct {
    in_proj_all: LinearWeight, // [qkv + z + b + a, hidden]
    out_proj: LinearWeight, // [hidden, gdnValDim]
    conv_weight: BufferRef, // BF16 [gdnQkvDim, 4]
    a_log: BufferRef, // F32 [gdn_v_heads]
    dt_bias: BufferRef, // BF16 [gdn_v_heads]
    gdn_norm: BufferRef, // BF16 [gdn_v_dim]
};

pub const FullLayerWeights = struct {
    qkv_proj: LinearWeight, // [q_out + k_out + v_out, hidden]
    o_proj: LinearWeight, // [hidden, num_heads * head_dim]
    q_norm: BufferRef, // BF16 [head_dim] (unused when !has_qk_norm)
    k_norm: BufferRef, // BF16 [head_dim] (unused when !has_qk_norm)
    qkv_bias: ?BufferRef = null, // Optional BF16 [q_out + k_out + v_out] (Qwen2/Qwen2.5/GLM-4)
};

pub const MlaLayerWeights = struct {
    has_q_lora: bool = false,
    q_proj: LinearWeight = undefined, // [num_heads * q_hd, hidden] when q_lora_rank == 0
    q_a_proj: LinearWeight = undefined, // [q_lora_rank, hidden] when q_lora_rank > 0
    q_a_norm: BufferRef = undefined, // BF16 [q_lora_rank]
    q_b_proj: LinearWeight = undefined, // [num_heads * q_hd, q_lora_rank]
    kv_a_proj: LinearWeight = undefined, // [kv_lora_rank + qk_rope_head_dim, hidden]
    kv_a_norm: BufferRef = undefined, // BF16 [kv_lora_rank]
    kv_b_proj: LinearWeight = undefined, // [num_heads * (qk_nope + v_dim), kv_lora_rank]
    o_proj: LinearWeight = undefined, // [hidden, num_heads * v_dim]
    q_a_bias: ?BufferRef = null,
    kv_a_bias: ?BufferRef = null,
};

pub const ShortConvLayerWeights = struct {
    in_proj: LinearWeight = undefined, // [3 * hidden, hidden]
    out_proj: LinearWeight = undefined, // [hidden, hidden]
    conv_weight: BufferRef = undefined, // BF16 [hidden, conv_l_cache]
    in_bias: ?BufferRef = null, // optional BF16 [3 * hidden]
    conv_bias: ?BufferRef = null, // optional BF16 [hidden]
    out_bias: ?BufferRef = null, // optional BF16 [hidden]
};

pub const MambaLayerWeights = struct {
    in_proj: LinearWeight, // [inter + conv_dim + num_heads, hidden]
    out_proj: LinearWeight, // [hidden, inter]
    conv_weight: BufferRef, // BF16 [conv_dim, 4]
    conv_bias: BufferRef, // BF16 [conv_dim]
    a_log: BufferRef, // F32 [num_heads]
    dt_bias: BufferRef, // BF16 [num_heads]
    d_skip: BufferRef, // BF16 [num_heads]
    mamba_norm: BufferRef, // BF16 [inter]
};

pub const MoeLayerWeights = struct {
    gate_weight: BufferRef, // BF16 [n_experts, hidden]
    gate_bias: BufferRef, // F32 [n_experts]
    shared_up: LinearWeight, // [shared_inter, hidden]
    shared_down: LinearWeight, // [hidden, shared_inter]
    fc1_experts: BufferRef, // [n_experts] packed qk [moe_inter, hidden]
    fc2_experts: BufferRef, // [n_experts] packed qk [hidden, moe_inter]
    fc1_expert_stride: usize,
    fc2_expert_stride: usize,
};

pub const ExpertStorage = enum { qk4, affine, bf16 };

pub const SwigluMoeWeights = struct {
    gate_weight: BufferRef, // BF16 [n_experts, hidden]
    gate_bias: ?BufferRef = null, // optional F32 [n_experts]
    storage: ExpertStorage = .bf16,
    bits: u8 = 4,
    gs: u16 = 64,
    sb_dtype: SbDType = .bf16,
    gate_codes: BufferRef,
    gate_scales: BufferRef,
    gate_biases: BufferRef,
    up_codes: BufferRef,
    up_scales: BufferRef,
    up_biases: BufferRef,
    down_codes: BufferRef,
    down_scales: BufferRef,
    down_biases: BufferRef,
    gu_code_stride: usize = 0,
    gu_sb_stride: usize = 0,
    dn_code_stride: usize = 0,
    dn_sb_stride: usize = 0,
    has_shared: bool = false,
    shared_gate_up: LinearWeight = undefined,
    shared_down: LinearWeight = undefined,
    shared_gate_vec: ?BufferRef = null, // optional BF16 [hidden] (Qwen3.5 MoE)
};

pub const ErgoLayerWeights = struct {
    is_local: bool = true,
    is_moe: bool = false,
    attention_norm: BufferRef = undefined, // F32 [hidden]
    wqkv: LinearWeight = undefined, // [num_heads*hd + 2*num_kv_heads*hd, hidden]
    wo: LinearWeight = undefined, // [hidden, num_heads*hd]
    q_norm: BufferRef = undefined, // F32 [head_dim]
    k_norm: BufferRef = undefined, // F32 [head_dim]
    post_attention_norm: BufferRef = undefined, // F32 [hidden]
    post_attention_residual_scale: BufferRef = undefined, // F32 [hidden]
    ffn_norm: BufferRef = undefined, // F32 [hidden]
    post_ffn_norm: BufferRef = undefined, // F32 [hidden]
    post_ffn_residual_scale: BufferRef = undefined, // F32 [hidden]
    // Dense FFN (layer < num_dense_blocks, e.g. L00)
    dense_up: LinearWeight = undefined, // [first_dense_intermediate_size, hidden]
    dense_down: LinearWeight = undefined, // [hidden, first_dense_intermediate_size]
    // MoE FFN (layer >= num_dense_blocks, e.g. L01..L63)
    gate_kernel_t: BufferRef = undefined, // BF16 [n_experts, hidden] (transposed from [H, E] on load)
    router_bias: BufferRef = undefined, // F32 [n_experts]
    expert_output_norm: BufferRef = undefined, // BF16 [n_experts, hidden]
    shared_up: LinearWeight = undefined, // BF16 [shared_inter, hidden] (transposed from [H, S] on load)
    shared_down: LinearWeight = undefined, // BF16 [hidden, shared_inter] (transposed from [S, H] on load)
    shared_output_norm: BufferRef = undefined, // F32 [hidden]
    tfq5_moe: ?*const tfq5_mod.MoeLayer = null,
};

pub const LayerWeights = struct {
    kind: LayerKind,
    is_moe: bool = false,
    input_norm: BufferRef, // BF16 [hidden]
    post_attn_norm: BufferRef, // BF16 [hidden]
    pre_ff_norm: BufferRef = undefined, // Gemma 2/3/4 pre_feedforward_layernorm
    post_ff_norm: BufferRef = undefined, // Gemma 2/3/4 post_feedforward_layernorm
    layer_scalar: BufferRef = undefined, // Gemma 4 optional layer_scalar [1]
    has_layer_scalar: bool = false,
    gate_up: LinearWeight = undefined, // [2 * intermediate, hidden] (dense MLP)
    down_proj: LinearWeight = undefined, // [hidden, intermediate] (dense MLP)
    swiglu_moe: SwigluMoeWeights = undefined,
    linear: LinearLayerWeights = undefined,
    full: FullLayerWeights = undefined,
    mla: MlaLayerWeights = undefined,
    short_conv: ShortConvLayerWeights = undefined,
    mamba: MambaLayerWeights = undefined,
    moe: MoeLayerWeights = undefined,
    ergo: ErgoLayerWeights = undefined,
};

pub const ModelWeights = struct {
    a: std.mem.Allocator,
    buffers: std.ArrayList(Buffer) = .empty,
    embed: EmbedWeights,
    final_norm: BufferRef,
    lm_head: LinearWeight,
    layers: []LayerWeights,
    total_bytes: usize = 0,
    mmap_backing: ?[]u8 = null,
    tfq3_store: ?tfq3_mod.Store = null,
    tfq5_store: ?tfq5_mod.Store = null,

    pub fn isPureQk4(self: *const ModelWeights, c: ModelConfig) bool {
        if (self.tfq3_store != null or self.tfq5_store != null or c.arch == .ergo) return false;
        if (c.moe_style == .swiglu_softmax or c.is_gemma or c.use_mla or c.has_post_norms or c.is_lfm) return false;
        if (!self.embed.isFastQk4() or !self.lm_head.isQk4()) return false;
        for (self.layers) |lw| {
            if (lw.is_moe) return false;
            if (c.arch != .nemotron_h) {
                if (!lw.gate_up.isQk4() or !lw.down_proj.isQk4()) return false;
            }
            switch (lw.kind) {
                .linear => if (!lw.linear.in_proj_all.isQk4() or !lw.linear.out_proj.isQk4()) return false,
                .full => if (!lw.full.qkv_proj.isQk4() or !lw.full.o_proj.isQk4()) return false,
                .short_conv => return false,
                .mamba => if (!lw.mamba.in_proj.isQk4() or !lw.mamba.out_proj.isQk4()) return false,
                .moe => if (!lw.moe.shared_up.isQk4() or !lw.moe.shared_down.isQk4()) return false,
            }
        }
        return true;
    }

    pub fn deinit(self: *ModelWeights) void {
        self.a.free(self.layers);
        for (self.buffers.items) |b| b.deinit();
        self.buffers.deinit(self.a);
        if (self.mmap_backing) |mb| pcache.unmap(mb);
        if (self.tfq3_store) |*ts| ts.deinit();
        if (self.tfq5_store) |*t5| t5.deinit();
    }

    pub const load = @import("weights_load.zig").load;
};

pub const RawQuant = struct {
    w: ?st.Tensor = null,
    s: ?st.Tensor = null,
    b: ?st.Tensor = null,
    tfq3: ?tfq3_mod.Found = null,
    tfq5: ?Tfq5Matrix = null,
    n: usize,
};

inline fn bf16ToF32(bits: u16) f32 {
    return @bitCast(@as(u32, bits) << 16);
}

pub inline fn f32ToBf16(x: f32) u16 {
    const u: u32 = @bitCast(x);
    if ((u & 0x7fffffff) > 0x7f800000) return @truncate((u >> 16) | 0x0040);
    const lsb = (u >> 16) & 1;
    return @intCast((u +% 0x7FFF +% lsb) >> 16);
}

pub inline fn quantGroup64Bf16(src: [*]align(1) const u16, dst_codes: [*]u8) struct { s: u16, b: u16 } {
    var vmin: f32 = std.math.inf(f32);
    var vmax: f32 = -std.math.inf(f32);
    for (0..qk_gs) |i| {
        const v = bf16ToF32(src[i]);
        if (v < vmin) vmin = v;
        if (v > vmax) vmax = v;
    }
    const span = vmax - vmin;
    const scale: f32 = if (span > 1e-12) span / 15.0 else 0.0;
    const s_bf = f32ToBf16(scale);
    const b_bf = f32ToBf16(vmin);
    const s_f = bf16ToF32(s_bf);
    const b_f = bf16ToF32(b_bf);
    const inv_s: f32 = if (s_f > 0.0) 1.0 / s_f else 0.0;

    for (0..32) |bi| {
        const v0 = bf16ToF32(src[bi * 2]);
        const v1 = bf16ToF32(src[bi * 2 + 1]);
        const q0: u8 = @intFromFloat(@round(std.math.clamp((v0 - b_f) * inv_s, 0.0, 15.0)));
        const q1: u8 = @intFromFloat(@round(std.math.clamp((v1 - b_f) * inv_s, 0.0, 15.0)));
        dst_codes[bi] = q0 | (q1 << 4);
    }
    return .{ .s = s_bf, .b = b_bf };
}

pub fn allocTracked(w: *ModelWeights, ctx: *mtl.Context, size: usize) !Buffer {
    const b = try ctx.allocBuffer(size);
    try w.buffers.append(w.a, b);
    w.total_bytes += b.len;
    return b;
}

pub fn align64(n: usize) usize {
    return (n + 63) & ~@as(usize, 63);
}

pub fn copyInto(buf: Buffer, off: *usize, src: []const u8) BufferRef {
    const start = off.*;
    @memcpy(buf.ptr[start..][0..src.len], src);
    off.* += align64(src.len);
    return buf.view(start);
}

pub fn copyNormBf16(buf: Buffer, off: *usize, t: st.Tensor, add_one: bool) !BufferRef {
    if (!add_one and t.dtype == .bf16) return copyInto(buf, off, t.bytes);
    const start = off.*;
    const n = t.elemCount();
    const dst = @as([*]u16, @ptrCast(@alignCast(buf.ptr + start)))[0..n];
    const delta: f32 = if (add_one) 1.0 else 0.0;
    if (t.dtype == .bf16) {
        const src = t.asSlice(u16);
        for (dst, src) |*d, s| d.* = f32ToBf16(bf16ToF32(s) + delta);
    } else if (t.dtype == .f16) {
        const src = t.asSlice(u16);
        for (dst, src) |*d, s| {
            const h: f16 = @bitCast(s);
            d.* = f32ToBf16(@as(f32, @floatCast(h)) + delta);
        }
    } else if (t.dtype == .f32) {
        const src = t.asSlice(f32);
        for (dst, src) |*d, s| d.* = f32ToBf16(s + delta);
    } else {
        return error.InvalidCheckpoint;
    }
    off.* += align64(n * 2);
    return buf.view(start);
}

pub fn copyAsF32(buf: Buffer, off: *usize, t: st.Tensor) !BufferRef {
    const start = off.*;
    const n = t.elemCount();
    const dst = @as([*]f32, @ptrCast(@alignCast(buf.ptr + start)))[0..n];
    if (t.dtype == .f32) {
        const src = t.asSlice(f32);
        for (dst, src) |*d, s| d.* = s;
    } else if (t.dtype == .bf16) {
        const src = t.asSlice(u16);
        for (dst, src) |*d, s| {
            const bits: u32 = @as(u32, s) << 16;
            d.* = @bitCast(bits);
        }
    } else {
        return error.InvalidCheckpoint;
    }
    off.* += align64(n * 4);
    return buf.view(start);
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

pub fn getQuantLayer(ckpt: *const st.Checkpoint, ts_opt: ?*const tfq3_mod.Store, buf: *[160]u8, prefix: []const u8, layer: usize, mod: []const u8, expected_n: usize, expected_k: usize) !RawQuant {
    if (ts_opt) |ts| {
        const mod_key = std.fmt.bufPrint(buf, "layers.{d}.{s}", .{ layer, mod }) catch return error.NameTooLong;
        if (ts.find(mod_key, expected_n, expected_k)) |found| {
            return .{ .tfq3 = found, .n = expected_n };
        }
    }
    var b1: [160]u8 = undefined;
    var b2: [160]u8 = undefined;
    const w = try ckpt.get(std.fmt.bufPrint(buf, "{s}layers.{d}.{s}.weight", .{ prefix, layer, mod }) catch return error.NameTooLong);
    const s = ckpt.getOptional(std.fmt.bufPrint(&b1, "{s}layers.{d}.{s}.scales", .{ prefix, layer, mod }) catch return error.NameTooLong);
    const b = ckpt.getOptional(std.fmt.bufPrint(&b2, "{s}layers.{d}.{s}.biases", .{ prefix, layer, mod }) catch return error.NameTooLong);
    if (w.rank == 0 or w.shape[0] != expected_n) return error.InvalidCheckpoint;
    return .{ .w = w, .s = s, .b = b, .n = expected_n };
}

pub fn copyTensorAsBf16Into(buf: Buffer, off: *usize, t: st.Tensor) !BufferRef {
    const start = off.*;
    const byte_len = t.elemCount() * 2;
    try copyRawAsBf16(buf.ptr + start, t);
    off.* += align64(byte_len);
    return buf.view(start);
}

pub fn getLayerOpt(ckpt: *const st.Checkpoint, buf: *[160]u8, prefix: []const u8, layer: usize, suffix: []const u8) ?st.Tensor {
    const key = std.fmt.bufPrint(buf, "{s}layers.{d}.{s}", .{ prefix, layer, suffix }) catch return null;
    return ckpt.getOptional(key);
}

pub inline fn readScalarAsF32(t: st.Tensor, idx: usize) f32 {
    return switch (t.dtype) {
        .bf16 => bf16ToF32(t.asSlice(u16)[idx]),
        .f16 => @floatCast(@as(f16, @bitCast(t.asSlice(u16)[idx]))),
        .f32 => t.asSlice(f32)[idx],
        else => 0.0,
    };
}

// ============================================================================
// Amazon-FMR/Ergo (ErgoForCausalLM) Weight Loader (BF16/F32 non-MoE + zero-copy TFQ5 MoE)
//   Handles verified checkpoint invariants from ERGO_TENSORFOLD_SPEC.md:
//     - `tok_embeddings.weight` kept in F32 (FP32 residual stream through all 64 layers)
//     - `norm.weight` and all sandwich/QK/residual norms kept in F32 (rms_norm_eps = 1e-12)
//     - `[in, out]` checkpoint transposes on load:
//         * `feed_forward.gate_kernel`      [H, E] -> BF16 [E, H]
//         * `feed_forward.shared_up_proj`   [H, S] -> BF16 [S, H]
//         * `feed_forward.shared_down_proj` [S, H] -> BF16 [H, S]
//     - Zero-copy `moe_L{ll}.tffp5` (2-projection Ergo routed experts `e{eee}.up` + `e{eee}.down`)
// ============================================================================

test "weight loaders refuse unsupported tensor dtypes" {
    var mem: [4096]u8 align(64) = @splat(0);
    const buf = mtl.Buffer{ .id = undefined, .gpu_addr = 0, .ptr = &mem, .len = mem.len };
    var raw: [8]u8 = @splat(0);
    const bad = st.Tensor{ .bytes = &raw, .dtype = .other, .shape = .{ 2, 2, 0, 0, 0, 0 }, .rank = 2 };
    var off: usize = 0;
    const rq = RawQuant{ .w = bad, .n = 2 };
    try std.testing.expectError(error.InvalidCheckpoint, weights_pack.packBf16Concat(buf, &off, &.{rq}, 2, 2));
    off = 0;
    try std.testing.expectError(error.InvalidCheckpoint, copyNormBf16(buf, &off, bad, false));
    off = 0;
    try std.testing.expectError(error.InvalidCheckpoint, copyAsF32(buf, &off, bad));
}

test "qk4 MoE dims gate accepts divisible and refuses odd dims" {
    try std.testing.expect(qk4MoeDimsOk(4096, 4096));
    try std.testing.expect(qk4MoeDimsOk(1856, 4096));
    try std.testing.expect(!qk4MoeDimsOk(100, 4096));
    try std.testing.expect(!qk4MoeDimsOk(4096, 100));
    try std.testing.expect(!qk4MoeDimsOk(32, 64));
    try std.testing.expect(!qk4MoeDimsOk(0, 0));
}

test "weights: BF16 conversion preserves NaN class and sign" {
    for ([_]u32{ 0x7f800001, 0x7fffffff, 0xff800001, 0xffffffff }) |bits| {
        const got = f32ToBf16(@as(f32, @bitCast(bits)));
        try std.testing.expectEqual(@as(u16, 0x7f80), got & 0x7f80);
        try std.testing.expect((got & 0x007f) != 0);
        try std.testing.expectEqual(@as(u16, @intCast(bits >> 31)), got >> 15);
    }
    const controls = [_]struct { bits: u32, want: u16 }{
        .{ .bits = 0x00000000, .want = 0x0000 }, .{ .bits = 0x80000000, .want = 0x8000 },
        .{ .bits = 0x7f800000, .want = 0x7f80 }, .{ .bits = 0xff800000, .want = 0xff80 },
        .{ .bits = 0x3f808000, .want = 0x3f80 }, .{ .bits = 0x3f818000, .want = 0x3f82 },
    };
    for (controls) |c| try std.testing.expectEqual(c.want, f32ToBf16(@as(f32, @bitCast(c.bits))));
}
