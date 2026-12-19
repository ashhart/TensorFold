//! Pure-Zig SPIR-V 1.5 Day-0 builder primitives: Wave32/Wave64 reductions, BF16/FP16 I/O, and NaN-proof math.
const std = @import("std");
const spv = @import("spv.zig");
const admit = @import("day0_admit.zig");

pub const Builder = spv.Builder;
pub const validateModule = spv.validateModule;

/// Activation and weight float storage precision (strictly 16-bit BF16 or FP16, zero lossy KV).
pub const FloatDType = enum(u8) {
    bf16 = 0,
    f16 = 1,

    pub fn byteShift(self: FloatDType) u32 {
        _ = self;
        return 1;
    }

    pub fn elemBytes(self: FloatDType) usize {
        _ = self;
        return 2;
    }
};

/// Day-0 SPIR-V kernel families eligible for zero-flag synthesis and 0-ULP live evolution.
pub const KernelKind = enum(u8) {
    day0_gemv = 0,
    day0_gemm = 1,
    day0_qmv = 2,
    day0_qmm = 3,
    day0_add_norm = 4,
    day0_attn = 5,
    day0_prefill = 6,
    day0_deltanet = 7,
    day0_rope_kv = 8,
    day0_embed = 9,
    day0_act_mul = 10,
    day0_logit_post = 11,
    day0_argmax = 12,

    pub fn isTunable(self: KernelKind) bool {
        return switch (self) {
            .day0_gemv, .day0_gemm, .day0_qmv, .day0_qmm, .day0_add_norm, .day0_attn, .day0_prefill, .day0_deltanet => true,
            else => false,
        };
    }
};

/// Parameterized Vulkan/RDNA compute schedule genome (supports AMD Wave32/Wave64 and LDS tiling).
pub const Day0Genome = struct {
    subgroup_size: u8 = 32,
    local_size_x: u16 = 128,
    rows_per_wg: u8 = 4,
    k_unroll: u8 = 1,
    vec4_loads: bool = true,
    lds_tile: u16 = 0,
    tile_m: u8 = 8,
    tile_n: u8 = 32,

    pub fn eql(a: Day0Genome, b: Day0Genome) bool {
        return std.meta.eql(a, b);
    }

    pub fn subgroupsPerWg(self: Day0Genome) u32 {
        const sg: u32 = @max(@as(u32, 1), self.subgroup_size);
        return @max(@as(u32, 1), @as(u32, self.local_size_x) / sg);
    }

    pub fn rowsPerSubgroup(self: Day0Genome) u32 {
        const sgs = self.subgroupsPerWg();
        return @max(@as(u32, 1), @as(u32, self.rows_per_wg) / sgs);
    }

    pub fn ldsBytes(self: Day0Genome) u32 {
        return @as(u32, self.lds_tile) * 4;
    }

    pub fn formatDna(self: Day0Genome, kind: KernelKind, buf: []u8) []const u8 {
        return switch (kind) {
            .day0_gemv, .day0_qmv => std.fmt.bufPrint(buf, "W{d}_WG{d}_R{d}_U{d}_{s}_L{d}", .{
                self.subgroup_size,
                self.local_size_x,
                self.rows_per_wg,
                self.k_unroll,
                if (self.vec4_loads) "V4" else "V1",
                self.lds_tile,
            }) catch "day0_mv",
            .day0_gemm, .day0_qmm => std.fmt.bufPrint(buf, "W{d}_WG{d}_M{d}x{d}_U{d}_L{d}", .{
                self.subgroup_size,
                self.local_size_x,
                self.tile_m,
                self.tile_n,
                self.k_unroll,
                self.lds_tile,
            }) catch "day0_mm",
            .day0_add_norm => std.fmt.bufPrint(buf, "NORM_W{d}_WG{d}_U{d}_{s}", .{
                self.subgroup_size,
                self.local_size_x,
                self.k_unroll,
                if (self.vec4_loads) "V4" else "V1",
            }) catch "day0_norm",
            .day0_attn, .day0_prefill => std.fmt.bufPrint(buf, "ATTN_W{d}_WG{d}_M{d}_{s}", .{
                self.subgroup_size,
                self.local_size_x,
                self.tile_m,
                if (self.vec4_loads) "V4" else "V1",
            }) catch "day0_attn",
            .day0_deltanet => std.fmt.bufPrint(buf, "GDN_W{d}_WG{d}_U{d}", .{
                self.subgroup_size,
                self.local_size_x,
                self.k_unroll,
            }) catch "day0_gdn",
            else => @tagName(kind),
        };
    }
};

/// Loads one BF16 or FP16 scalar from `base_addr[idx]` as F32.
pub fn loadFloatElem(b: *Builder, dtype: FloatDType, base_addr: u32, idx_u32: u32) u32 {
    const addr = b.addrU16(base_addr, idx_u32);
    return switch (dtype) {
        .bf16 => b.loadBf16AsF32(addr),
        .f16 => b.loadF16AsF32(addr),
    };
}

/// Stores one F32 scalar to `base_addr[idx]` with exact BF16 RNE or IEEE FP16 conversion.
pub fn storeFloatElem(b: *Builder, dtype: FloatDType, base_addr: u32, idx_u32: u32, val_f32: u32) void {
    const addr = b.addrU16(base_addr, idx_u32);
    switch (dtype) {
        .bf16 => b.storeF32AsBf16(addr, val_f32),
        .f16 => b.storeF32AsF16(addr, val_f32),
    }
}

/// Rounds an F32 scalar through the target 16-bit dtype (BF16 RNE or IEEE FP16) back to F32.
pub fn roundFloatElem(b: *Builder, dtype: FloatDType, val_f32: u32) u32 {
    return switch (dtype) {
        .bf16 => b.bf16ToF32(b.f32ToBf16(val_f32)),
        .f16 => b.fConvert(b.typeF32(), b.fConvert(b.typeF16(), val_f32)),
    };
}

/// Unpacks 2 packed 16-bit elements (BF16 or FP16) from a single u32 word into 2 F32 SSA IDs.
pub fn unpackPairF32(b: *Builder, dtype: FloatDType, word_u32: u32) [2]u32 {
    return switch (dtype) {
        .bf16 => .{ b.bf16FromU32Lo(word_u32), b.bf16FromU32Hi(word_u32) },
        .f16 => blk: {
            const pair = b.unpackF16Pair(word_u32);
            const tf32 = b.typeF32();
            break :blk .{ b.compositeExtract(tf32, pair, 0), b.compositeExtract(tf32, pair, 1) };
        },
    };
}

/// Loads 4 consecutive 16-bit elements at `base_addr[idx]` via one 64-bit V2U32 read as 4 F32 IDs.
pub fn loadFloat4(b: *Builder, dtype: FloatDType, base_addr: u32, idx_u32: u32) [4]u32 {
    const tu32 = b.typeU32();
    const pair_v2 = b.loadV2U32(b.addrU16(base_addr, idx_u32));
    const p0 = unpackPairF32(b, dtype, b.compositeExtract(tu32, pair_v2, 0));
    const p1 = unpackPairF32(b, dtype, b.compositeExtract(tu32, pair_v2, 1));
    return .{ p0[0], p0[1], p1[0], p1[1] };
}

/// Loads 8 consecutive 16-bit elements via one 128-bit V4U32 read as 8 F32 IDs.
pub fn loadFloat8(b: *Builder, dtype: FloatDType, base_addr: u32, idx_u32: u32) [8]u32 {
    const tu32 = b.typeU32();
    const quad = b.loadV4U32(b.addrU16(base_addr, idx_u32));
    const p0 = unpackPairF32(b, dtype, b.compositeExtract(tu32, quad, 0));
    const p1 = unpackPairF32(b, dtype, b.compositeExtract(tu32, quad, 1));
    const p2 = unpackPairF32(b, dtype, b.compositeExtract(tu32, quad, 2));
    const p3 = unpackPairF32(b, dtype, b.compositeExtract(tu32, quad, 3));
    return .{ p0[0], p0[1], p1[0], p1[1], p2[0], p2[1], p3[0], p3[1] };
}

/// NaN-proof clamped tanh: clamps input to [-15.0, 15.0] before GLSL.std.450 Tanh.
pub fn emitClampedTanh(b: *Builder, x_f32: u32) u32 {
    const clamped = b.fClamp(x_f32, b.constF32(-15.0), b.constF32(15.0));
    return b.tanh(clamped);
}

/// Applies Gemma / Muse logit softcap with NaN-proof clamped tanh: cap * tanh(clamp(x / cap, -15, 15)).
pub fn emitSoftcap(b: *Builder, val_f32: u32, cap_f32: u32) u32 {
    const tf32 = b.typeF32();
    const out_v = b.declVarInit(tf32, val_f32);
    const has_cap = b.ifBegin(b.fGt(cap_f32, b.constF32(0.0)));
    const scaled = b.fdiv(val_f32, cap_f32);
    b.storeVar(out_v, b.fmul(cap_f32, emitClampedTanh(b, scaled)));
    b.ifEnd(has_cap);
    return b.loadVar(out_v, tf32);
}

/// Numerically safe sigmoid: 1.0 / (1.0 + exp(-clamp(x, -80, 80))).
pub fn emitSigmoid(b: *Builder, x_f32: u32) u32 {
    const xc = b.fClamp(x_f32, b.constF32(-80.0), b.constF32(80.0));
    const denom = b.fadd(b.constF32(1.0), b.exp(b.fneg(xc)));
    return b.fdiv(b.constF32(1.0), denom);
}

/// Exact F32 activation matching Metal Day-0 for SiLU, GeLU-tanh (clamped), GeLU-exact, ReLU, ReLU2.
pub fn emitActivation(b: *Builder, x_f32: u32, act: admit.Act) u32 {
    return switch (act) {
        .silu => b.fmul(x_f32, emitSigmoid(b, x_f32)),
        .gelu_tanh => blk: {
            const x2 = b.fmul(x_f32, x_f32);
            const x3 = b.fmul(x2, x_f32);
            const inner = b.fmul(b.constF32(0.7978845608), b.fma(b.constF32(0.044715), x3, x_f32));
            const t = emitClampedTanh(b, inner);
            break :blk b.fmul(b.fmul(b.constF32(0.5), x_f32), b.fadd(b.constF32(1.0), t));
        },
        .gelu_exact => blk: {
            const z = b.fmul(b.fAbs(x_f32), b.constF32(0.7071067811865475));
            const inv_t = b.fdiv(b.constF32(1.0), b.fma(b.constF32(0.3275911), z, b.constF32(1.0)));
            var poly = b.constF32(1.061405429);
            poly = b.fma(poly, inv_t, b.constF32(-1.453152027));
            poly = b.fma(poly, inv_t, b.constF32(1.421413741));
            poly = b.fma(poly, inv_t, b.constF32(-0.284496736));
            poly = b.fma(poly, inv_t, b.constF32(0.254829592));
            const e = b.exp(b.fneg(b.fmul(z, z)));
            const erf_abs = b.fsub(b.constF32(1.0), b.fmul(b.fmul(poly, inv_t), e));
            const is_neg = b.fLt(x_f32, b.constF32(0.0));
            const erf_val = b.select(b.typeF32(), is_neg, b.fneg(erf_abs), erf_abs);
            break :blk b.fmul(b.fmul(b.constF32(0.5), x_f32), b.fadd(b.constF32(1.0), erf_val));
        },
        .relu => b.fMax(x_f32, b.constF32(0.0)),
        .relu2 => blk: {
            const r = b.fMax(x_f32, b.constF32(0.0));
            break :blk b.fmul(r, r);
        },
    };
}

/// Deterministic subgroup F32 sum using hardware GroupNonUniformFAdd (works across Wave32 and Wave64).
pub fn emitSubgroupSum(b: *Builder, val_f32: u32, sg_size: u8) u32 {
    const tf32 = b.typeF32();
    if (sg_size == 32 or sg_size == 64) {
        var acc = val_f32;
        if (sg_size == 64) {
            acc = b.fadd(acc, b.subgroupShuffleXor(tf32, acc, b.constU32(32)));
        }
        inline for (.{ 16, 8, 4, 2, 1 }) |mask| {
            acc = b.fadd(acc, b.subgroupShuffleXor(tf32, acc, b.constU32(mask)));
        }
        return acc;
    }
    return b.subgroupFAdd(val_f32);
}

/// Workgroup-wide F32 sum reduction across arbitrary subgroup sizes (Wave32 / Wave64 safe).
pub fn emitWorkgroupSum(b: *Builder, val_f32: u32, wg_size: u32, lid: u32, shared_arr: u32) u32 {
    const tu32 = b.typeU32();
    const tf32 = b.typeF32();
    const sg_sum = b.subgroupFAdd(val_f32);
    const res_v = b.declVarInit(tf32, b.fadd(b.constF32(0.0), sg_sum));
    const sg_size = b.subgroupSize();

    const if_multi = b.ifBegin(b.uLt(sg_size, b.constU32(wg_size)));
    const lane = b.subgroupLocalId();
    const sg_id = b.subgroupId();

    const if_l0 = b.ifBegin(b.iEqual(lane, b.constU32(0)));
    b.storeWorkgroup(shared_arr, sg_id, sg_sum);
    b.ifEnd(if_l0);
    b.workgroupBarrier();

    const if_t0 = b.ifBegin(b.iEqual(lid, b.constU32(0)));
    const num_sg = b.uMax(tu32, b.udiv32(b.constU32(wg_size), sg_size), b.constU32(1));
    const acc_v = b.declVarInit(tf32, b.constF32(0.0));
    const s_v = b.declVarInit(tu32, b.constU32(0));
    const lp = b.loopBegin();
    const s = b.loadVar(s_v, tu32);
    b.loopCond(lp, b.uLt(s, num_sg));
    b.storeVar(acc_v, b.fadd(b.loadVar(acc_v, tf32), b.loadWorkgroup(shared_arr, s)));
    b.loopContinue(lp);
    b.storeVar(s_v, b.uadd(b.loadVar(s_v, tu32), b.constU32(1)));
    b.loopEnd(lp);
    b.storeWorkgroup(shared_arr, b.constU32(0), b.loadVar(acc_v, tf32));
    b.ifEnd(if_t0);
    b.workgroupBarrier();

    b.storeVar(res_v, b.loadWorkgroup(shared_arr, b.constU32(0)));
    b.ifEnd(if_multi);
    return b.loadVar(res_v, tf32);
}

/// Validates SPIR-V header, version 1.5+, entry-point local size, and structural integrity.
pub fn validateSpvHeaderAndLocalSize(words: []const u32, want_lx: u32, want_ly: u32, want_lz: u32) !void {
    try spv.validateModule(words);
    var pos: usize = 5;
    var found_ls = false;
    while (pos < words.len) {
        const hdr = words[pos];
        const wc: usize = hdr >> 16;
        const op: u16 = @truncate(hdr);
        if (wc == 0 or pos + wc > words.len) return error.TruncatedInstruction;
        if (op == spv.Op.execution_mode and wc == 6 and words[pos + 2] == spv.ExecutionMode.local_size) {
            if (words[pos + 3] != want_lx or words[pos + 4] != want_ly or words[pos + 5] != want_lz) {
                return error.MismatchedLocalSize;
            }
            found_ls = true;
        }
        pos += wc;
    }
    if (!found_ls) return error.MissingLocalSize;
}
