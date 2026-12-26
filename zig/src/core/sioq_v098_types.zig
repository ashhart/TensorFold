//! SiOQ v0.9.8 wire types, constants, header descriptors, and pure format helpers.

const std = @import("std");

pub const MAGIC_V5: u64 = 0x30303030514F4953; // "SIOQ0000" LE
pub const MAGIC_V6: u64 = 0x31303030514F4953; // "SIOQ0001" LE
pub const MAGIC_V8: u64 = MAGIC_V6;
pub const MAGIC_V9: u64 = MAGIC_V6;

pub const VERSION_MAJOR_V5: u16 = 5;
pub const VERSION_MAJOR_V6: u16 = 6;
pub const VERSION_MAJOR_V7: u16 = 7;
pub const VERSION_MAJOR_V8: u16 = 8;
pub const VERSION_MAJOR_V9: u16 = 9;
pub const VERSION_MINOR: u16 = 8;

pub const MAX_NAME_LEN: usize = 128;
pub const MAX_SHARDS: usize = 64;
pub const INT8_K_MAX: u32 = 131008;
pub const CUDA_STREAM_CHUNK_BYTES: usize = 64 * 1024 * 1024;

pub const PLE_MAGIC: u64 = 0x31454C50514F4953; // "SIOQPLE1" LE
pub const PLE_HEADER_VERSION: u32 = 1;
pub const KV_MEAN_MAGIC: u64 = 0x314E4D564B514953; // "SIQKVMN1" LE
pub const KV_MEAN_HEADER_VERSION: u32 = 1;
pub const SENS_MAGIC: u64 = 0x31534E4553514953; // "SIQSENS1" LE
pub const SENS_HEADER_VERSION: u32 = 1;

pub const HdrFlags = struct {
    pub const ZERO_ULP: u32 = 1 << 0;
    pub const K64_ASC: u32 = 1 << 1;
    pub const PER_EXPERT_TIER: u32 = 1 << 2;
    pub const PAIR_MAJOR: u32 = 1 << 3;
    pub const I8_HEAD: u32 = 1 << 5;
    pub const DRAFT_FP4: u32 = 1 << 6;
    pub const WOA_MXFP8_EXACT: u32 = 1 << 7;
    pub const EP_IN_TP: u32 = 1 << 8;
    pub const LAYER_MAJOR_HESSIAN: u32 = 1 << 9;
    pub const FUSED_SV_FWHT: u32 = 1 << 11;
    pub const HOT_COLD_SPLIT: u32 = 1 << 12;
    pub const FP4_HEAD: u32 = 1 << 13;
    pub const A8_PREFILL: u32 = 1 << 14;
    pub const INLINE_NON_EXPERT: u32 = 1 << 15;
    pub const L0_HOT_CLUSTERED: u32 = 1 << 16;
    pub const WIDE_FWHT: u32 = 1 << 19;
    pub const WEIGHTS_SHA256: u32 = 1 << 20;
    pub const HAS_KV_PROFILE: u32 = 1 << 21;
    pub const HAS_AUX_REQUIRED: u32 = 1 << 22;
    pub const HAS_AUX_OPTIONAL: u32 = 1 << 23;
    pub const CANONICAL: u32 = 1 << 24;
    pub const HOT_COMPANION: u32 = 1 << 25;
};

pub const TensorFlags = struct {
    pub const CLASS_B_A16_DECODE: u8 = 1 << 0;
    pub const MSE_CLIPPED: u8 = 1 << 1;
    pub const SHARED_MOE_SEED: u8 = 1 << 2;
    pub const CURVETQ_NOROT: u8 = 1 << 3;
    pub const SINQ_NORM: u8 = 1 << 4;
    pub const ROW_CONTIG_RING: u8 = 1 << 5;
};

pub const AbiFlags = struct {
    pub const CDNA3_FNUZ: u16 = 1 << 0;
    pub const DISCRETE_STAGING: u16 = 1 << 1;
    pub const FP6_SPLIT_4_2: u16 = 1 << 2;
    pub const KNOWN_MASK: u16 = CDNA3_FNUZ | DISCRETE_STAGING | FP6_SPLIT_4_2;
};

pub const Tier = enum(u32) {
    native_bf16 = 0,
    native_fp16 = 1,
    native_fp32 = 2,
    fp8_e4m3 = 3,
    mxfp4 = 4,
    nvfp4 = 5,
    trellis_i8 = 6,
    prq_i8 = 7,
    prq_fp4 = 8,
    engram_tans_fp8 = 9,
    l0_bf16_top3 = 10,
    fp6_e3m2 = 11,
    i8_head = 12,
    draft_mxfp4 = 13,
    mixed_expert_bank = 14,
    affine_q8_g64 = 15,
    fp4_head = 16,
    hi8 = 17,
    hsq4 = 18,
    slab_trellis_i8 = 19,
    fp6_e2m3 = 20,
    affine_q4_g64 = 21,
    affine_q6_g64 = 22,
    hi6 = 23,
    hi4 = 24,
    aux_blob = 25,
};

pub const ActMode = enum(u32) {
    fp16 = 0,
    bf16 = 1,
    i8_rot = 2,
    i8_blk128 = 3,
};

pub const ScaleMode = enum(u32) {
    none = 0,
    tile128_fp16 = 1,
    ue8m0_raw = 2,
    ue8m0_top3_pack = 3,
    l0_top3_exp = 4,
    g32_fp16_i8head = 5,
    g32_fp16_fp4head = 6,
    g32_fp16_a8 = 7,
    hsq4_row_u4_g16 = 8,
    g16_e4m3_tensor = 9,
    g64_affine_sb16 = 10,
    hi_row_f16 = 11,
    hi_g128_f16 = 12,
    hi4_g128_u4 = 13,
    hsq4_row_u2_g8 = 14,
    hi4_row_u4 = 15,
    trellis_g128_f16 = 16,
    trellis_row_u4_g128 = 17,
    // Modes 18..21 are reserved and fail closed.
    hi6_lut64_g128 = 22,
};

pub const TIER_MAX_V7: u32 = @backingInt(Tier.affine_q6_g64);
pub const TIER_MAX: u32 = @backingInt(Tier.aux_blob);

pub const AuxSubtype = enum(u8) {
    none = 0,
    draft_vocab_map = 1,
    ple_table = 2,
    expert_sensitivity = 3,
    kv_channel_mean = 4,
};

pub const AUX_FLAG_REQUIRED: u8 = 1 << 0;
pub const AUX_KNOWN_MASK_V8: u32 =
    (@as(u32, 1) << @backingInt(AuxSubtype.draft_vocab_map)) |
    (@as(u32, 1) << @backingInt(AuxSubtype.ple_table));
pub const AUX_KNOWN_MASK_V9: u32 = AUX_KNOWN_MASK_V8;
pub const AUX_KNOWN_MASK_V092: u32 = AUX_KNOWN_MASK_V9 |
    (@as(u32, 1) << @backingInt(AuxSubtype.expert_sensitivity));
pub const AUX_KNOWN_MASK_V097: u32 = AUX_KNOWN_MASK_V092 |
    (@as(u32, 1) << @backingInt(AuxSubtype.kv_channel_mean));

pub const PleEncoding = enum(u8) {
    bf16 = 0,
    fp16 = 1,
    nf4_row = 2,
    i8_row = 3,
};

pub const ScaleDtype = enum(u32) {
    raw = 0,
    fp16 = 1,
    bf16 = 2,
    fp32 = 3,
    e4m3 = 4,
    ue8m0 = 5,
};

pub const Codebook = enum(u32) {
    none = 0,
    cpt_i8 = 1,
    cpt_fp8 = 2,
    pop25 = 8,
};

pub const KvMeanDtype = enum(u32) {
    fp16 = 1,
    fp32 = 2,
};

pub const KvMeanFlags = struct {
    pub const HAS_MU_K: u32 = 1 << 0;
    pub const HAS_MU_V: u32 = 1 << 1;
    pub const KNOWN_MASK: u32 = HAS_MU_K | HAS_MU_V;
};

pub const KvFmt = enum(u8) {
    none = 0,
    bf16 = 1,
    fp16 = 2,
    fp8_e4m3 = 3,
    q8_g32 = 4,
    fp4_e4m3_blk16 = 5,
    fwht128_fp4 = 6,
    q4_g32 = 7,
};

pub const KvProfileFlags = struct {
    pub const FWHT_ROTATED: u8 = 1 << 0;
    pub const SIDE_CONTIG_FP4: u8 = 1 << 1;
    pub const ASYM_KV: u8 = 1 << 2;
    pub const SPARSE_INDEXED: u8 = 1 << 3;
    pub const DAMP_STATE: u8 = 1 << 4;
};

pub const KV_PROFILE_FLAG_DAMP_STATE: u8 = KvProfileFlags.DAMP_STATE;

pub const LayoutAbi = enum(u32) {
    default = 0,
    apple_nax = 1,
    apple_msimd = 2,
    nv_sm12x = 3,
    amd_gfx115x = 4,
    nv_sm8x = 5,
    nv_sm70 = 6,
    nv_sm100 = 7,
    nv_sm90 = 8,
    amd_cdna3 = 9,
    amd_cdna4 = 10,
    amd_rdna4 = 11,
    intel_xe2 = 12,
    nv_sm89 = 13,
    canonical = 16,
};

pub const MemoryPolicy = enum {
    metal_no_copy_16k,
    hip_host_register_mapped_4k,
    cuda_chunked_64m_dmem,
    cuda_host_register_mapped_4k,
    discrete_chunked_64m_dmem,
    canonical_host_mmap_4k,
};

pub const LoaderError = error{
    InvalidArg,
    IoError,
    BadMagic,
    BadCrc,
    Unsupported,
    Overflow,
    OutOfMemory,
    NotFound,
    KeyMismatch,
};

pub const ShardMapping = struct {
    mem: []align(std.heap.page_size_min) const u8,
};

pub const TensorViews = struct {
    data: ?[]const u8,
    scales: ?[]const u8,
    aux: ?[]const u8,
};

pub const PleTableHeader = extern struct {
    magic: u64,
    version: u32,
    encoding: u32,
    num_rows: u64,
    row_dim: u32,
    row_stride_bytes: u32,
    data_offset: u64,
    flags: u32,
    header_crc32: u32,
    reserved: [16]u8,
};

pub const KvChannelMeanHeader = extern struct {
    magic: u64,
    version: u32,
    dtype: u32,
    num_layers: u32,
    num_kv_heads: u32,
    head_dim: u32,
    flags: u32,
    data_offset: u64,
    payload_crc32: u32,
    header_crc32: u32,
    reserved: [16]u8,

    pub fn elemBytes(self: *const KvChannelMeanHeader) LoaderError!usize {
        return switch (self.dtype) {
            @backingInt(KvMeanDtype.fp16) => 2,
            @backingInt(KvMeanDtype.fp32) => 4,
            else => error.Unsupported,
        };
    }

    pub fn tensorBytes(self: *const KvChannelMeanHeader) LoaderError!u64 {
        const eb: u64 = try self.elemBytes();
        const lh = std.math.mul(u64, self.num_layers, self.num_kv_heads) catch return error.Overflow;
        const elems = std.math.mul(u64, lh, self.head_dim) catch return error.Overflow;
        return std.math.mul(u64, elems, eb) catch return error.Overflow;
    }

    pub fn payloadBytes(self: *const KvChannelMeanHeader) LoaderError!u64 {
        const count: u64 = @as(u64, @intFromBool((self.flags & KvMeanFlags.HAS_MU_K) != 0)) +
            @as(u64, @intFromBool((self.flags & KvMeanFlags.HAS_MU_V) != 0));
        if (count == 0) return error.InvalidArg;
        return std.math.mul(u64, try self.tensorBytes(), count) catch return error.Overflow;
    }
};

pub const ExpertSensHeader = extern struct {
    magic: u64,
    version: u32,
    metric_id: u32,
    num_model_layers: u32,
    num_experts: u32,
    cold_tier: u32,
    hot_tier: u32,
    shrinkage_kappa: f32,
    flags: u32,
    data_offset: u64,
    header_crc32: u32,
    reserved: [12]u8,
};

pub const KvProfile = extern struct {
    global_k_fmt: u8,
    global_v_fmt: u8,
    swa_kv_fmt: u8,
    flags: u8,
    auto_q8_ctx_thr: u32,
    swa_window: u32,
    profile_crc32c: u32,

    pub fn computeCrc(self: *const KvProfile) u32 {
        const bytes: *const [16]u8 = @ptrCast(self);
        return crc32c(bytes[0..12], 0);
    }

    pub fn isValid(self: *const KvProfile) bool {
        if (self.global_k_fmt > 7 or self.global_v_fmt > 7 or self.swa_kv_fmt > 7) return false;
        return self.profile_crc32c == self.computeCrc();
    }

    pub fn globalKFmt(self: KvProfile) LoaderError!KvFmt {
        return std.enums.fromInt(KvFmt, self.global_k_fmt) orelse error.Unsupported;
    }

    pub fn globalVFmt(self: KvProfile) LoaderError!KvFmt {
        return std.enums.fromInt(KvFmt, self.global_v_fmt) orelse error.Unsupported;
    }

    pub fn swaKvFmt(self: KvProfile) LoaderError!KvFmt {
        return std.enums.fromInt(KvFmt, self.swa_kv_fmt) orelse error.Unsupported;
    }
};

pub const ExpertTierEntry = extern struct {
    expert_id: u32,
    sub_tier: u16,
    rate_q4: u16,
    codebook: u16,
    flags: u16,
    data_bytes: u32,
    data_rel_off: u64,
    scale_rel_off: u32,
    scale_bytes: u32,
};

pub const SlabDesc = extern struct {
    rate_q4: u16,
    codebook: u16,
    data_bytes: u32,
    data_rel_off: u64,
};

pub const FileHeader = extern struct {
    magic: u64,
    version_major: u16,
    version_minor: u16,
    header_bytes: u32,
    profile: u32,
    shard_index: u32,
    shard_count: u32,
    tensor_count: u32,
    max_shard_bytes: u64,
    tensor_table_offset: u64,
    payload_offset: u64,
    payload_bytes: u64,
    flags: u32,
    header_crc32: u32,
    source_sha256: [32]u8,
    weights_sha256: [32]u8,
    drafter_target_sha256: [32]u8,
    layout_abi: u32,
    payload_align_bytes: u32,
    tile_m: u16,
    tile_n: u16,
    tile_k: u16,
    abi_flags: u16,
    reserved: [72]u8,
};

pub const TensorDesc = extern struct {
    name: [MAX_NAME_LEN]u8,
    shard_index: u32,
    tier: u32,
    act_mode: u32,
    rotation: u32,
    scale_mode: u32,
    codebook: u32,
    rate_q4: u16,
    state_bits: u16,
    rows: u32,
    cols: u32,
    num_experts: u32,
    split_k_groups: u32,
    data_offset: u64 align(1),
    data_bytes: u64 align(1),
    scale_offset: u64 align(1),
    scale_bytes: u64 align(1),
    aux_offset: u64 align(1),
    aux_bytes: u64 align(1),
    rot_seed_left: u64 align(1),
    rot_seed_right: u64 align(1),
    payload_crc32: u32,
    reserved: [16]u8,

    pub fn nameSlice(self: *const TensorDesc) []const u8 {
        const end = std.mem.indexOfScalar(u8, &self.name, 0) orelse self.name.len;
        return self.name[0..end];
    }

    pub fn auxSubtype(self: *const TensorDesc) u8 {
        return self.reserved[8];
    }

    pub fn auxVersion(self: *const TensorDesc) u8 {
        return self.reserved[9];
    }

    pub fn auxIsRequired(self: *const TensorDesc) bool {
        return (self.reserved[10] & AUX_FLAG_REQUIRED) != 0;
    }
};

comptime {
    if (@sizeOf(FileHeader) != 256) @compileError("FileHeader must be 256 bytes");
    if (@sizeOf(TensorDesc) != 256) @compileError("TensorDesc must be 256 bytes");
    if (@sizeOf(KvProfile) != 16) @compileError("KvProfile must be 16 bytes");
    if (@sizeOf(ExpertTierEntry) != 32) @compileError("ExpertTierEntry must be 32 bytes");
    if (@sizeOf(SlabDesc) != 16) @compileError("SlabDesc must be 16 bytes");
    if (@sizeOf(PleTableHeader) != 64) @compileError("PleTableHeader must be 64 bytes");
    if (@sizeOf(KvChannelMeanHeader) != 64) @compileError("KvChannelMeanHeader must be 64 bytes");
    if (@sizeOf(ExpertSensHeader) != 64) @compileError("ExpertSensHeader must be 64 bytes");
}

/// Reflected Castagnoli CRC32C (0x82F63B78), chainable via init_crc.
pub fn crc32c(data: []const u8, init_crc: u32) u32 {
    var crc: u32 = ~init_crc;
    for (data) |byte| {
        crc ^= @as(u32, byte);
        var b: u4 = 0;
        while (b < 8) : (b += 1) {
            const mask: u32 = 0 -% (crc & 1);
            crc = (crc >> 1) ^ (0x82F63B78 & mask);
        }
    }
    return ~crc;
}

pub fn isAllZero(buf: []const u8) bool {
    var acc: u8 = 0;
    for (buf) |b| acc |= b;
    return acc == 0;
}

pub fn isValidLayoutAbi(abi: u32) bool {
    return abi <= @backingInt(LayoutAbi.nv_sm89) or abi == @backingInt(LayoutAbi.canonical);
}

pub fn abiDefaultAlign(abi: u32) u32 {
    return switch (abi) {
        0, 1, 2 => 16384,
        else => 4096,
    };
}

pub fn selectMemoryPolicy(abi: LayoutAbi, zero_copy_opt_in: bool) MemoryPolicy {
    return switch (abi) {
        .default, .apple_nax, .apple_msimd => .metal_no_copy_16k,
        .amd_gfx115x, .amd_rdna4 => .hip_host_register_mapped_4k,
        .nv_sm12x, .nv_sm8x, .nv_sm89, .nv_sm70, .nv_sm90, .nv_sm100 => if (zero_copy_opt_in)
            .cuda_host_register_mapped_4k
        else
            .cuda_chunked_64m_dmem,
        .amd_cdna3, .amd_cdna4, .intel_xe2 => .discrete_chunked_64m_dmem,
        .canonical => .canonical_host_mmap_4k,
    };
}

pub fn tierIsHotFast(sub_tier: u16) bool {
    return sub_tier == @backingInt(Tier.mxfp4) or
        sub_tier == @backingInt(Tier.nvfp4) or
        sub_tier == @backingInt(Tier.affine_q4_g64) or
        sub_tier == @backingInt(Tier.hi4) or
        sub_tier == @backingInt(Tier.hsq4);
}

/// Evaluates the universal 25-level POP25 codebook to signed INT8 in [-12, +12].
pub fn pop25EvalI8(state16: u16) i8 {
    const m: u32 = (@as(u32, state16) *% 0xCBAC1FED +% 0x9E3779B9) >> 8;
    return @as(i8, @intCast(@popCount(m))) - 12;
}

pub fn kvProfileHasDamp(kvp: KvProfile) bool {
    return (kvp.flags & KV_PROFILE_FLAG_DAMP_STATE) != 0;
}
