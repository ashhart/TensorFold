//! Constants, header validators, LUT builders, and slot layouts for Metal SiOQ-DynaMoE.
const std = @import("std");
const mtl = @import("metal");
const core = @import("core");
const ks = @import("kernel_sources");
const env = @import("sys").environment;
const sioq = core.sioq_v098_types;
const sioq_hi = core.sioq_v098_hi;
const proto = core.sioq_dynamoe_proto;
const lru = core.sioq_dynamoe_lru;
const host = @import("dsv41");
const sioq_math = host.sioq_v098_math;
const experts_mod = @import("experts.zig");
const weights_mod = @import("weights.zig");
const e8m0_lut = @import("e8m0_lut.zig");
const Config = host.config.Config;
const ExpertPtrs = experts_mod.ExpertPtrs;

pub const posix_c = struct {
    pub extern "c" fn open(path: [*:0]const u8, oflag: c_int, ...) c_int;
    pub extern "c" fn fcntl(fd: c_int, cmd: c_int, ...) c_int;
    pub extern "c" fn pread(fd: c_int, buf: [*]u8, count: usize, offset: i64) isize;
    pub extern "c" fn write(fd: c_int, buf: [*]const u8, count: usize) isize;
    pub extern "c" fn lseek(fd: c_int, offset: i64, whence: c_int) i64;
    pub extern "c" fn close(fd: c_int) c_int;
    pub extern "c" fn usleep(usec: u32) c_int;
    pub extern "c" fn setiopolicy_np(iotype: c_int, scope: c_int, policy: c_int) c_int;
};

pub const O_RDONLY: c_int = 0x0000;
pub const O_WRONLY_CREAT_TRUNC: c_int = 0x0001 | 0x0200 | 0x0400; // macOS O_WRONLY|O_CREAT|O_TRUNC
pub const F_NOCACHE: c_int = 48;
pub const SEEK_END: c_int = 2;
pub const SIOQ_ROT_NONE: u32 = 0;
pub const SIOQ_ROT_H128: u32 = 1;

pub fn computeHeaderCrc(h: *const sioq.FileHeader) u32 {
    var copy = h.*;
    copy.header_crc32 = 0;
    return sioq.crc32c(std.mem.asBytes(&copy), 0);
}

/// Fail-closed SiOQ v8/v9 cold shard header validation: magic/header_bytes, version, CRC32C, shard bounds/index,
pub fn validateColdShardHeader(bytes: []const u8, expected_shard_index: u32, shard0: ?*const sioq.FileHeader) !sioq.FileHeader {
    if (bytes.len < @sizeOf(sioq.FileHeader)) return error.BadSioqHeader;
    var hdr: sioq.FileHeader = undefined;
    @memcpy(std.mem.asBytes(&hdr), bytes[0..@sizeOf(sioq.FileHeader)]);
    if (hdr.magic != sioq.MAGIC_V9 or hdr.header_bytes != @sizeOf(sioq.FileHeader)) return error.BadSioqHeader;
    if (hdr.version_major < sioq.VERSION_MAJOR_V8 or hdr.version_major > sioq.VERSION_MAJOR_V9) return error.Unsupported;
    if (computeHeaderCrc(&hdr) != hdr.header_crc32) return error.BadCrc;
    if (hdr.shard_count == 0 or hdr.shard_count > sioq.MAX_SHARDS) return error.BadSioqHeader;
    if (hdr.shard_index != expected_shard_index or hdr.shard_index >= hdr.shard_count) return error.BadSioqHeader;
    if (!sioq_math.isValidLayoutAbi(hdr.layout_abi)) return error.BadSioqHeader;
    if ((hdr.abi_flags & ~sioq.AbiFlags.KNOWN_MASK) != 0) return error.Unsupported;
    if (hdr.payload_align_bytes == 0 or (hdr.payload_align_bytes & (hdr.payload_align_bytes - 1)) != 0) return error.BadSioqHeader;
    if (shard0) |s0| {
        if (hdr.shard_count != s0.shard_count or
            hdr.version_major != s0.version_major or
            hdr.flags != s0.flags or
            hdr.layout_abi != s0.layout_abi or
            hdr.payload_align_bytes != s0.payload_align_bytes)
        {
            return error.BadSioqHeader;
        }
    }
    return hdr;
}

pub fn validateHiHeaderFd(fd: c_int, expected_weights_sha: [32]u8, expected_source_sha: [32]u8) !sioq_hi.HiCompanionHeader {
    var hdr_buf: [256]u8 = undefined;
    if (posix_c.pread(fd, &hdr_buf, hdr_buf.len, 0) != hdr_buf.len) return error.BadHotCompanion;
    const fsize_raw = posix_c.lseek(fd, 0, SEEK_END);
    if (fsize_raw < 256) return error.BadHotCompanion;
    const fsize: u64 = @intCast(fsize_raw);

    var hdr: sioq_hi.HiCompanionHeader = undefined;
    @memcpy(std.mem.asBytes(&hdr), &hdr_buf);
    if (hdr.magic != sioq_hi.HI_COMPANION_MAGIC) return error.BadMagic;
    if (hdr.version_major != sioq_hi.HI_HEADER_VERSION or hdr.header_bytes != @sizeOf(sioq_hi.HiCompanionHeader)) return error.Unsupported;
    if ((hdr.flags & sioq_hi.HI_FLAG_SEALED) == 0) return error.BadHotCompanion;
    const stored = hdr.header_crc32;
    hdr.header_crc32 = 0;
    if (sioq.crc32c(std.mem.asBytes(&hdr), 0) != stored) return error.BadCrc;
    hdr.header_crc32 = stored;
    if (hdr.file_bytes != fsize) return error.BadHotCompanion;
    if (hdr.payload_align_bytes < sioq_hi.HI_ALIGN_UNIVERSAL or (hdr.payload_align_bytes & (hdr.payload_align_bytes - 1)) != 0) return error.BadHotCompanion;
    if (hdr.companion_kind > @backingInt(sioq_hi.HiCompanionKind.rm13_halfbit)) return error.Unsupported;
    if ((hdr.flags & sioq_hi.HI_FLAG_SHARED_SOURCE) != 0) {
        if (hdr.companion_kind != @backingInt(sioq_hi.HiCompanionKind.full_replace)) return error.Unsupported;
        var sacc: u8 = 0;
        for (expected_source_sha) |b| sacc |= b;
        if (sacc == 0 or !std.mem.eql(u8, &hdr.target_weights_sha256, &expected_source_sha)) return error.KeyMismatch;
    } else {
        if (!std.mem.eql(u8, &hdr.target_weights_sha256, &expected_weights_sha)) return error.KeyMismatch;
    }
    if (hdr.expert_stride == 0 or (hdr.expert_stride & (@as(u64, hdr.payload_align_bytes) - 1)) != 0) return error.BadHotCompanion;
    if (hdr.payload_offset < @sizeOf(sioq_hi.HiCompanionHeader) or (hdr.payload_offset & (@as(u64, hdr.payload_align_bytes) - 1)) != 0 or hdr.payload_offset > hdr.file_bytes) return error.BadHotCompanion;
    const total_records: u64 = @as(u64, hdr.num_moe_layers) * @as(u64, hdr.num_experts);
    if (total_records == 0 or total_records > (hdr.file_bytes - hdr.payload_offset) / hdr.expert_stride) return error.BadHotCompanion;
    return hdr;
}

pub fn validateSensHeader(buf: *const [64]u8) !sioq.ExpertSensHeader {
    var hdr: sioq.ExpertSensHeader = undefined;
    @memcpy(std.mem.asBytes(&hdr), buf);
    if (hdr.magic != sioq.SENS_MAGIC or hdr.version != sioq.SENS_HEADER_VERSION) return error.BadMagic;
    const stored = hdr.header_crc32;
    hdr.header_crc32 = 0;
    if (sioq.crc32c(std.mem.asBytes(&hdr), 0) != stored) return error.BadCrc;
    hdr.header_crc32 = stored;
    return hdr;
}

pub const MAX_LAYERS: usize = 64;
pub const MAX_EXPERTS: usize = 512;
pub const STAGING_SLOTS: u32 = 32;
pub const MIN_LAYER_FLOOR: u32 = 8;
pub const GRACE_STEPS: u64 = 48;
pub const Q_CAP: usize = 256;
pub const Q_MASK: usize = Q_CAP - 1;

// Exact lossless DeepSeek-V4.1-Flash MXFP4 expert layout (H=5120, N=2304): w1p: 2304 * 5120 / 2  = 5,898,240 B w1s:
pub const OFF_W1P: usize = 0;
pub const OFF_W1S: usize = 5_898_240;
pub const OFF_W3P: usize = 6_266_880;
pub const OFF_W3S: usize = 12_165_120;
pub const OFF_W2P: usize = 12_533_760;
pub const OFF_W2S: usize = 18_432_000;
pub const OFF_W2S_REL: usize = OFF_W2S - OFF_W2P; // 5,898,240 B
pub const SLOT_BYTES: usize = 18_808_832;

pub const Mode = enum {
    off, // Pure cold POP25 (0 hot slots)
    static, // Pre-warmed static SIQSENS1 hot pool (no live swaps)
    pinned, // 100% global top-K pinned at boot (Class A T=0 deterministic, 0 runtime swaps)
    adaptive, // Partitioned 70/30 pinned core + live async F_NOCACHE pread adaptive ring
};

pub const CommitMode = enum {
    async,
    prefill_sync,
};

pub const MixedExpertMeta = extern struct {
    data_rel_off: u64,
    scale_rel_off: u64,
    rate_q4: u32,
    pad0: u32 = 0,
};

pub fn isTrellisOrMixed(tier: u32) bool {
    return tier == @backingInt(sioq.Tier.trellis_i8) or tier == @backingInt(sioq.Tier.mixed_expert_bank);
}

pub const TensorView = struct {
    shard_idx: u32,
    data_off: usize,
    scale_off: usize,
    per_expert_data: usize,
    per_expert_scale: usize,
    tier: u32 = @backingInt(sioq.Tier.trellis_i8),
    scale_mode: u32 = @backingInt(sioq.ScaleMode.tile128_fp16),
    codebook: u32 = @backingInt(sioq.Codebook.pop25),
    rotation: u32 = SIOQ_ROT_H128,
    tensor_flags: u8 = 0,
    rate_q4: u16,
    state_bits: u16,
    rot_seed_left: u64,
    rot_seed_right: u64,
    min_rate_q4: u16 = 0,
    max_rate_q4: u16 = 0,
    sum_rate_q4: u64 = 0,
    all_fast_cpt: bool = false,
    meta_base: u32 = 0,
};

pub fn hasRotation(tv: TensorView) bool {
    return tv.rotation != SIOQ_ROT_NONE and (tv.tensor_flags & sioq.TensorFlags.CURVETQ_NOROT) == 0;
}

pub const LayerViews = struct {
    w1: TensorView,
    w3: TensorView,
    w2: TensorView,
    signs_r_in_off: usize,
    signs_l_w1_off: usize,
    signs_l_w3_off: usize,
    signs_r_w2_off: usize,
    signs_l_w2_off: usize,
};

pub const FwhtArgs = extern struct {
    rows: u32,
    hidden: u32,
    use_rot: u32 = 1,
    pad0: u32 = 0,
};

pub const UpArgs = extern struct {
    hidden: u32,
    inter: u32,
    experts: u32,
    topk: u32,
    rate_q4_w1: u32,
    rate_q4_w3: u32,
    state_bits: u32,
    limit: f32,
    per_expert_data_w1: u64,
    per_expert_data_w3: u64,
    per_expert_scale_w1: u32,
    per_expert_scale_w3: u32,
    tier_w1: u32 = @backingInt(sioq.Tier.trellis_i8),
    tier_w3: u32 = @backingInt(sioq.Tier.trellis_i8),
    cb_w1: u32 = @backingInt(sioq.Codebook.pop25),
    cb_w3: u32 = @backingInt(sioq.Codebook.pop25),
    rot_l_w1: u32 = 1,
    rot_l_w3: u32 = 1,
    rot_r_w2: u32 = 1,
    state_bits_w3: u32 = 16,
    x_is_bf16: u32 = 0,
    max_count: u32 = 0xFFFFFFFF,
    scale_mode_w1: u32 = @backingInt(sioq.ScaleMode.tile128_fp16),
    scale_mode_w3: u32 = @backingInt(sioq.ScaleMode.tile128_fp16),
    meta_base_w1: u32 = 0,
    meta_base_w3: u32 = 0,
};

pub const DownArgs = extern struct {
    hidden: u32,
    inter: u32,
    experts: u32,
    topk: u32,
    rate_q4: u32,
    state_bits: u32,
    per_expert_data: u64,
    per_expert_scale: u32,
    tier: u32 = @backingInt(sioq.Tier.trellis_i8),
    cb: u32 = @backingInt(sioq.Codebook.pop25),
    rot_l: u32 = 1,
    max_count: u32 = 0xFFFFFFFF,
    scale_mode: u32 = @backingInt(sioq.ScaleMode.tile128_fp16),
    meta_base: u32 = 0,
    pad_meta: u32 = 0,
};

comptime {
    std.debug.assert(@sizeOf(MixedExpertMeta) == 24);
    std.debug.assert(@sizeOf(UpArgs) == 112);
    std.debug.assert(@sizeOf(DownArgs) == 64);
}

pub const TallyArgs = extern struct {
    layer: u32,
    experts: u32,
};

pub const CombInvFwhtArgs = extern struct {
    rows: u32,
    hidden: u32,
    topk: u32,
    per_group: u32,
};

pub const InvFwhtYrArgs = extern struct {
    rows: u32,
    hidden: u32,
    pad0: u32 = 0,
    pad1: u32 = 0,
};

pub const SpinLock = struct {
    state: std.atomic.Value(u32) = .init(0),
    pub fn lock(s: *SpinLock) void {
        while (s.state.swap(1, .acquire) != 0) std.atomic.spinLoopHint();
    }
    pub fn unlock(s: *SpinLock) void {
        s.state.store(0, .release);
    }
};

pub const ColdShard = struct {
    file: mtl.MappedFile,
    buf: mtl.Buffer,
};

pub const HiLayerFile = struct {
    fd: c_int = -1,
    payload_offset: u64 = 0,
    expert_stride: u64 = SLOT_BYTES,
    num_experts: u32 = 0,
};

pub const PoolSlot = struct {
    in_use: bool = false,
    pinned: bool = false,
    kind: lru.SlotKind = .triple,
    layer: u16 = 0,
    expert: u16 = 0,
    last_touch_step: u64 = 0,
    last_touch_ns: u64 = 0,
    pin_until_step: u64 = 0,
};

pub const SwapJob = struct {
    layer: u16,
    expert: u16,
    staging_slot: u32,
    victim_slot: u32, // invalid if filling a free active slot
    kind: lru.SlotKind = .triple,
    ok: bool = false,
    has_ptrs: bool = false,
    ptrs: ExpertPtrs = .{ .w1p = 0, .w1s = 0, .w3p = 0, .w3s = 0, .w2p = 0, .w2s = 0 },
};

pub const INVALID_SLOT: u32 = 0xFFFFFFFF;

pub fn splitmix64Next(st: *u64) u64 {
    st.* +%= 0x9E3779B97F4A7C15;
    var z = st.*;
    z = (z ^ (z >> 30)) *% 0xBF58476D1CE4E5B9;
    z = (z ^ (z >> 27)) *% 0x94D049BB133111EB;
    return z ^ (z >> 31);
}

pub fn fillSigns(seed: u64, dst: []f32) void {
    var st = seed;
    var bits: u64 = 0;
    for (dst, 0..) |*out, i| {
        if ((i & 63) == 0) bits = splitmix64Next(&st);
        out.* = if (((bits >> @intCast(i & 63)) & 1) != 0) 1.0 else -1.0;
    }
}

pub fn fillCptLut12(dst: []f16) void {
    std.debug.assert(dst.len == 4096);
    for (0..4096) |s| {
        const st16: u16 = @as(u16, @intCast(s)) << 4;
        dst[s] = @floatFromInt(sioq_math.cptEvalI8(st16));
    }
}

pub fn fillCptLut12I8(dst: []i8) void {
    std.debug.assert(dst.len == 4096);
    for (0..4096) |s| {
        const st16: u16 = @as(u16, @intCast(s)) << 4;
        dst[s] = sioq_math.cptEvalI8(st16);
    }
}

/// Exact v0.9.3/v0.9.6 SiOQ CPT-FP8 (SIOQ_CB_CPT_FP8 = 2) 64-byte E4M3 Gaussian LUT matching
pub const CPT_LUT_FP8_E4M3: [64]u8 = .{
    0xDD, 0xDC, 0xDA, 0xDA, 0xD9, 0xD8, 0xD8, 0xD7,
    0xD6, 0xD5, 0xD5, 0xD4, 0xD3, 0xD2, 0xD2, 0xD1,
    0xD1, 0xD0, 0xCF, 0xCE, 0xCD, 0xCB, 0xCA, 0xC9,
    0xC8, 0xC6, 0xC4, 0xC2, 0xBE, 0xBA, 0xB2, 0x00,
    0x32, 0x3A, 0x3E, 0x42, 0x44, 0x46, 0x48, 0x49,
    0x4A, 0x4B, 0x4D, 0x4E, 0x4F, 0x50, 0x51, 0x51,
    0x52, 0x52, 0x53, 0x54, 0x55, 0x55, 0x56, 0x57,
    0x58, 0x58, 0x59, 0x5A, 0x5A, 0x5C, 0x5D, 0x00,
};

pub fn cptFp8ToF32(b: u8) f32 {
    if (b == 0) return 0.0;
    const s: u32 = @as(u32, b & 0x80) << 24;
    const em: u32 = @as(u32, b & 0x7F) + (@as(u32, 120) << 3);
    return @bitCast(s | (em << 20));
}

pub fn cptEvalFp8F32(state16: u16) f32 {
    const p1: u32 = (@as(u32, state16) *% 0x9E3779B1 +% 0x243F6A88) >> 27;
    const p2: u32 = (@as(u32, state16) *% 0x85EBCA77 +% 0xB7E15162) >> 27;
    return cptFp8ToF32(CPT_LUT_FP8_E4M3[p1 + p2]);
}

pub fn fillCptLut12Fp8(dst: []f16) void {
    std.debug.assert(dst.len == 4096);
    for (0..4096) |s| {
        const st16: u16 = @as(u16, @intCast(s)) << 4;
        dst[s] = @floatCast(cptEvalFp8F32(st16));
    }
}

pub fn hasPop25Pack(a: std.mem.Allocator, io: std.Io, dir: []const u8) bool {
    for ([_][]const u8{ "moe_pop25-00000.sioq", "moe_pop25.sioq" }) |name| {
        const p = std.fs.path.join(a, &.{ dir, name }) catch continue;
        defer a.free(p);
        _ = std.Io.Dir.cwd().statFile(io, p, .{}) catch continue;
        return true;
    }
    return false;
}

pub fn parseLayerAndProj(name: []const u8) ?struct { layer: u32, proj: u8 } {
    // Expected: "layers.{L}.ffn.experts.{w1|w3|w2}" or "model.layers.{L}.ffn.experts.{w1|w3|w2}"
    const needle = "layers.";
    const pos = std.mem.indexOf(u8, name, needle) orelse return null;
    const rest = name[pos + needle.len ..];
    const dot = std.mem.indexOfScalar(u8, rest, '.') orelse return null;
    const layer = std.fmt.parseInt(u32, rest[0..dot], 10) catch return null;
    const tail = rest[dot + 1 ..];
    if (std.mem.eql(u8, tail, "ffn.experts.w1")) return .{ .layer = layer, .proj = 0 };
    if (std.mem.eql(u8, tail, "ffn.experts.w3")) return .{ .layer = layer, .proj = 1 };
    if (std.mem.eql(u8, tail, "ffn.experts.w2")) return .{ .layer = layer, .proj = 2 };
    return null;
}

pub fn slotPtrsFor(pool_gpu_addr: u64, layout: lru.SlabLayout, slot: u32, kind: lru.SlotKind, use_e8m0_lut: bool) ExpertPtrs {
    if (use_e8m0_lut) {
        const base = pool_gpu_addr + @as(u64, slotByteOffsetLut(layout, slot));
        if (kind == .down) {
            return .{
                .w1p = 0,
                .w1s = 0,
                .w3p = 0,
                .w3s = 0,
                .w2p = base,
                .w2s = (base + e8m0_lut.SLAB_WEIGHT_BYTES) | 1,
            };
        }
        const s1 = base;
        const s3 = base + e8m0_lut.SLAB_BYTES_LUT;
        const s2 = base + 2 * e8m0_lut.SLAB_BYTES_LUT;
        return .{
            .w1p = s1,
            .w1s = (s1 + e8m0_lut.SLAB_WEIGHT_BYTES) | 1,
            .w3p = s3,
            .w3s = (s3 + e8m0_lut.SLAB_WEIGHT_BYTES) | 1,
            .w2p = s2,
            .w2s = (s2 + e8m0_lut.SLAB_WEIGHT_BYTES) | 1,
        };
    }
    const base = pool_gpu_addr + @as(u64, layout.slotByteOffset(slot));
    if (kind == .down) {
        return .{
            .w1p = 0,
            .w1s = 0,
            .w3p = 0,
            .w3s = 0,
            .w2p = base,
            .w2s = base + OFF_W2S_REL,
        };
    }
    return .{
        .w1p = base + OFF_W1P,
        .w1s = base + OFF_W1S,
        .w3p = base + OFF_W3P,
        .w3s = base + OFF_W3S,
        .w2p = base + OFF_W2P,
        .w2s = base + OFF_W2S,
    };
}

pub fn slotByteOffsetLut(l: lru.SlabLayout, slot: u32) usize {
    if (slot < l.triple_active) {
        return @as(usize, slot) * e8m0_lut.TRIPLE_SLAB_BYTES_LUT;
    }
    const triple_bytes = @as(usize, l.triple_active) * e8m0_lut.TRIPLE_SLAB_BYTES_LUT;
    if (slot < l.active_slots) {
        return triple_bytes + @as(usize, slot - l.triple_active) * e8m0_lut.SLAB_BYTES_LUT;
    }
    const down_bytes = @as(usize, l.down_active) * e8m0_lut.SLAB_BYTES_LUT;
    const st_stride: usize = if (l.staging_kind == .triple) e8m0_lut.TRIPLE_SLAB_BYTES_LUT else e8m0_lut.SLAB_BYTES_LUT;
    return triple_bytes + down_bytes + @as(usize, slot - l.active_slots) * st_stride;
}

pub fn poolBytesLut(l: lru.SlabLayout) usize {
    const st_stride: usize = if (l.staging_kind == .triple) e8m0_lut.TRIPLE_SLAB_BYTES_LUT else e8m0_lut.SLAB_BYTES_LUT;
    return @as(usize, l.triple_active) * e8m0_lut.TRIPLE_SLAB_BYTES_LUT +
        @as(usize, l.down_active) * e8m0_lut.SLAB_BYTES_LUT +
        @as(usize, l.staging) * st_stride;
}
