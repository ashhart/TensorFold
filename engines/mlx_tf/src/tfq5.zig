//! Zero-copy mmap + `newBufferWithBytesNoCopy` loader and CPU reference codec for
//! TensorFold TFQ5 (`PWV5` v5 + `TFP5` v5, 1.5..5.0 bpw Weyl-Golden-Angle Trellis).
//!
//! Validates and maps cross-platform TFQ5 v5 artifacts byte-identically with CUDA/CPU:
//!   - `pw_v5_tables.bin` (`PWV5`, 16 KiB, canonical payload XXH64 `0x199fbd51c959fd69`)
//!   - Dense shards `*.tffp5` (`TFP5` v5, uniform `rate_x2 in 3..10` or `FLAG_PER_ROWBLK_RATE`)
//!   - MoE shards `moe_L{ll}.tffp5` supporting BOTH:
//!       * 2-projection Ergo non-gated ReLU^2 (`e{eee}.up`, `e{eee}.down`, `has_gate = false`)
//!       * 3-projection gated SwiGLU (`e{eee}.gate`, `e{eee}.up`, `e{eee}.down`, `has_gate = true`)
const std = @import("std");
const mtl = @import("metal4.zig");
const tfq5_store = @import("tfq5_store.zig");
const tfq5_format = @import("tfq5_format.zig");
const tfq5_ref = @import("tfq5_ref.zig");
pub const f16BitsToF32 = tfq5_ref.f16BitsToF32;
pub const packTileSymbols = tfq5_ref.packTileSymbols;
pub const decodeLane8Cpu = tfq5_ref.decodeLane8Cpu;
pub const decodeTileCpu = tfq5_ref.decodeTileCpu;
pub const fwht128Cpu = tfq5_ref.fwht128Cpu;
pub const matvecCpu = tfq5_ref.matvecCpu;
pub const writeRowblkMeta = tfq5_format.writeRowblkMeta;
pub const validateRowblkMeta = tfq5_format.validateRowblkMeta;
pub const buildCanonicalPwV5 = tfq5_format.buildCanonicalPwV5;
pub const validatePwV5Tables = tfq5_format.validatePwV5Tables;
pub const validateTfp5Header = tfq5_format.validateTfp5Header;
pub const validateTfp5TensorMeta = tfq5_format.validateTfp5TensorMeta;
pub const canonicalModule = tfq5_format.canonicalModule;
pub const parseMoeLayerFilename = tfq5_format.parseMoeLayerFilename;
pub const MoeProj = tfq5_format.MoeProj;
pub const ParsedExpertName = tfq5_format.ParsedExpertName;
pub const parseExpertTensorName = tfq5_format.parseExpertTensorName;
pub const ParsedMoeShard = tfq5_format.ParsedMoeShard;
pub const parseMoeShardMetas = tfq5_format.parseMoeShardMetas;
pub const MappedFile = tfq5_store.MappedFile;
pub const Matrix = tfq5_store.Matrix;
pub const MoeLayer = tfq5_store.MoeLayer;
pub const Store = tfq5_store.Store;
pub const tables = @import("tfq5_tables.zig");

pub const Buffer = mtl.Buffer;
pub const BufferRef = mtl.BufferRef;

pub extern "c" fn open(path: [*:0]const u8, flags: c_int, ...) c_int;
pub extern "c" fn close(fd: c_int) c_int;
pub extern "c" fn lseek(fd: c_int, offset: i64, whence: c_int) i64;
pub extern "c" fn mmap(addr: ?*anyopaque, len: usize, prot: c_int, flags: c_int, fd: c_int, offset: i64) ?*anyopaque;
pub extern "c" fn munmap(addr: *anyopaque, len: usize) c_int;

pub const O_RDONLY: c_int = 0;
pub const SEEK_END: c_int = 2;
pub const PROT_READ: c_int = 1;
pub const PROT_WRITE: c_int = 2;
pub const MAP_PRIVATE: c_int = 2;

pub const page_size: usize = 16384;
pub const magic_pwv5: u32 = 0x35565750; // "PWV5"
pub const magic_tfp5: u32 = 0x35504654; // "TFP5"
pub const format_version: u32 = 5;
pub const lut_size: u32 = 2048;
pub const lut_shift: u32 = 21;
pub const mul_const: u32 = 0x61C88647;
pub const seed_init: u32 = 0x5A5A;

pub const flag_has_su: u32 = 1 << 0;
pub const flag_has_sv: u32 = 1 << 1;
pub const flag_per_rowblk_rate: u32 = 1 << 2;
pub const no_vec: u32 = 0xFFFFFFFF;

pub const canonical_pwv5_xxh64: u64 = 0xd94ffc03d8b9c9d8;
pub const canonical_payload_xxh64: u64 = 0x199fbd51c959fd69;
pub const tables_filename = "pw_v5_tables.bin";
pub const tables_bytes: usize = 16384;
pub const lut_fp16_byte_offset: usize = 64;

pub const PwV5TablesFile = extern struct {
    magic: u32,
    version: u32,
    lut_size: u32,
    mul_const: u32,
    seed_init: u32,
    lut_shift: u32,
    table_kind: u32,
    flags: u32,
    payload_xxh64: u64,
    pad0: [6]u32,
    lut_fp16: [2048]u16,
    lut_e4m3: [2048]u8,
    pad1: [16384 - 64 - 4096 - 2048]u8,
};

pub const Tfp5Header = extern struct {
    magic: u32,
    version: u32,
    num_tensors: u32,
    flags: u32,
    off_meta: u64,
    off_scales: u64,
    off_su_sv: u64,
    off_weights: u64,
    total_scale_halfs: u64,
    total_weight_words: u64,
};

pub const Tfp5TensorMeta = extern struct {
    name: [56]u8,
    R: u32,
    C: u32,
    orig_R: u32,
    orig_C: u32,
    rate_x2: u32,
    flags: u32,
    sc_off: u32,
    su_off: u32,
    sv_off: u32,
    snr_db: f32,
    word_off: u64,
    word_count: u64,
    weight_xxh64: u64,
    block_meta_off: u64,

    pub fn nameSlice(self: *const Tfp5TensorMeta) []const u8 {
        const end = std.mem.indexOfScalar(u8, &self.name, 0) orelse self.name.len;
        return self.name[0..end];
    }

    pub fn hasSu(self: *const Tfp5TensorMeta) bool {
        return (self.flags & flag_has_su) != 0 and self.su_off != no_vec;
    }

    pub fn hasSv(self: *const Tfp5TensorMeta) bool {
        return (self.flags & flag_has_sv) != 0 and self.sv_off != no_vec;
    }

    pub fn isPerRowblkRate(self: *const Tfp5TensorMeta) bool {
        return (self.flags & flag_per_rowblk_rate) != 0;
    }
};

/// GPU-side per-expert TFQ5 descriptor matching `struct Tfq5ExpertDesc` in `kernels/tfq5.metal`.
pub const ExpertDesc = extern struct {
    word_off: u64 = 0,
    sc_off: u32 = 0,
    su_off: u32 = no_vec,
    sv_off: u32 = no_vec,
    rate_x2: u32 = 6,
    flags: u32 = 0,
    rb_rates_off: u32 = 0,
    rb_woffs_off: u32 = 0,
    pad0: u32 = 0,
};

/// Max tokens per expert work-tile in `tfq5_moe_{bucket_tokens,up_relu2_batched_bf16,down_batched_f32}`.
pub const moe_tile_bm: u32 = 20;

/// GPU-side parameter block matching `struct Tfq5MoeBucketParams` in `kernels/tfq5.metal`.
pub const MoeBucketParams = extern struct {
    rows: u32,
    top_k: u32,
    n_experts: u32,
    pad0: u32 = 0,
};

/// GPU-side flat work-tile descriptor matching `struct Tfq5MoeTile` in `kernels/tfq5.metal`.
pub const MoeTile = extern struct {
    expert: u32 = 0,
    off: u32 = 0,
    nb: u32 = 0,
    pad0: u32 = 0,
};

/// Upper bound on flat expert work-tiles emitted by `tfq5_moe_bucket_tokens`.
pub inline fn moeMaxTiles(rows: u32, top_k: u32, n_experts: u32) u32 {
    const total: u32 = rows * top_k;
    return (total + moe_tile_bm - 1) / moe_tile_bm + n_experts;
}

pub inline fn moeMaxTilesUsize(rows: usize, top_k: usize, n_experts: usize) usize {
    const total: usize = rows * top_k;
    return (total + moe_tile_bm - 1) / moe_tile_bm + n_experts;
}

comptime {
    if (@sizeOf(PwV5TablesFile) != 16384) @compileError("PwV5TablesFile must be 16384 bytes");
    if (@offsetOf(PwV5TablesFile, "lut_fp16") != lut_fp16_byte_offset) @compileError("lut_fp16 offset mismatch");
    if (@sizeOf(Tfp5Header) != 64) @compileError("Tfp5Header must be 64 bytes");
    if (@sizeOf(MoeBucketParams) != 16) @compileError("MoeBucketParams must be 16 bytes");
    if (@sizeOf(MoeTile) != 16) @compileError("MoeTile must be 16 bytes");
    if (@sizeOf(Tfp5TensorMeta) != 128) @compileError("Tfp5TensorMeta must be 128 bytes");
    if (@sizeOf(ExpertDesc) != 40) @compileError("ExpertDesc must be 40 bytes");
}

// ============================================================================
// Zero-dependency exact XXH64 (seed=0) matching tfq_xxh64.hpp
// ============================================================================
const prime64_1: u64 = 0x9E3779B185EBCA87;
const prime64_2: u64 = 0xC2B2AE3D27D4EB4F;
const prime64_3: u64 = 0x165667B19E3779F9;
const prime64_4: u64 = 0x85EBCA77C2B2AE63;
const prime64_5: u64 = 0x27D4EB2F165667C5;

inline fn round64(acc: u64, input: u64) u64 {
    var a = acc +% (input *% prime64_2);
    a = std.math.rotl(u64, a, 31);
    return a *% prime64_1;
}

inline fn mergeRound64(acc: u64, val: u64) u64 {
    const v = round64(0, val);
    return ((acc ^ v) *% prime64_1) +% prime64_4;
}

inline fn avalanche64(h_in: u64) u64 {
    var h = h_in;
    h ^= h >> 33;
    h *%= prime64_2;
    h ^= h >> 29;
    h *%= prime64_3;
    h ^= h >> 32;
    return h;
}

pub fn xxh64(data: []const u8, seed: u64) u64 {
    const len = data.len;
    var p: usize = 0;
    var h64: u64 = undefined;

    if (len >= 32) {
        var v1: u64 = seed +% prime64_1 +% prime64_2;
        var v2: u64 = seed +% prime64_2;
        var v3: u64 = seed;
        var v4: u64 = seed -% prime64_1;
        while (p + 32 <= len) : (p += 32) {
            v1 = round64(v1, std.mem.readInt(u64, data[p + 0 ..][0..8], .little));
            v2 = round64(v2, std.mem.readInt(u64, data[p + 8 ..][0..8], .little));
            v3 = round64(v3, std.mem.readInt(u64, data[p + 16 ..][0..8], .little));
            v4 = round64(v4, std.mem.readInt(u64, data[p + 24 ..][0..8], .little));
        }
        h64 = std.math.rotl(u64, v1, 1) +%
            std.math.rotl(u64, v2, 7) +%
            std.math.rotl(u64, v3, 12) +%
            std.math.rotl(u64, v4, 18);
        h64 = mergeRound64(h64, v1);
        h64 = mergeRound64(h64, v2);
        h64 = mergeRound64(h64, v3);
        h64 = mergeRound64(h64, v4);
    } else {
        h64 = seed +% prime64_5;
    }

    h64 +%= @as(u64, @intCast(len));

    while (p + 8 <= len) : (p += 8) {
        const k1 = round64(0, std.mem.readInt(u64, data[p..][0..8], .little));
        h64 ^= k1;
        h64 = (std.math.rotl(u64, h64, 27) *% prime64_1) +% prime64_4;
    }
    if (p + 4 <= len) {
        const w32: u64 = std.mem.readInt(u32, data[p..][0..4], .little);
        h64 ^= w32 *% prime64_1;
        h64 = (std.math.rotl(u64, h64, 23) *% prime64_2) +% prime64_3;
        p += 4;
    }
    while (p < len) : (p += 1) {
        h64 ^= @as(u64, data[p]) *% prime64_5;
        h64 = std.math.rotl(u64, h64, 11) *% prime64_1;
    }
    return avalanche64(h64);
}

// ============================================================================
// TFQ5 Format & FLAG_PER_ROWBLK_RATE ABI Helpers
// ============================================================================
pub inline fn alignUp8(x: u64) u64 {
    return (x + 7) & ~@as(u64, 7);
}

pub inline fn align16K(n: usize) usize {
    return (n + page_size - 1) & ~(page_size - 1);
}

pub fn align16KChecked(n: usize) !usize {
    if (n > std.math.maxInt(usize) - (page_size - 1)) return error.Tfq5BadBounds;
    return align16K(n);
}

pub inline fn validRateX2(r: u32) bool {
    return r >= 3 and r <= 10;
}

pub inline fn rateKEven(r: u32) u32 {
    return r >> 1;
}

pub inline fn rateKOdd(r: u32) u32 {
    return (r + 1) >> 1;
}

pub inline fn tileU32Words(r: u32) u32 {
    return 4 * r;
}

pub inline fn block128U32Words(r: u32) u32 {
    return 256 * r;
}

pub inline fn tensorU32Words(pad_r: u32, pad_c: u32, rate_x2: u32) u64 {
    return @as(u64, pad_r / 128) * @as(u64, pad_c / 128) * @as(u64, block128U32Words(rate_x2));
}

pub inline fn rowblkMetaPadBytes(nbr: u32) u64 {
    return (8 - (@as(u64, nbr) & 7)) & 7;
}

pub inline fn rowblkMetaBytes(nbr: u32) u64 {
    return alignUp8(@as(u64, nbr)) + (@as(u64, nbr) + 1) * @sizeOf(u64);
}

// ============================================================================
// CPU Reference Trellis Codec, FWHT-128, and MatVec (exact bit-for-bit spec)
// ============================================================================

// ============================================================================
// Zero-Copy mmap + Metal `newBufferWithBytesNoCopy` Store
// ============================================================================

pub const DenseEntry = struct {
    shard_idx: usize,
    meta_idx: usize,
    rb_rates_off: u32 = 0,
    rb_woffs_off: u32 = 0,
};

pub const DenseShard = struct {
    map: MappedFile,
    scales_buf: Buffer,
    su_sv_buf: Buffer,
    weights_buf: Buffer,
    rb_rates_buf: Buffer,
    rb_woffs_buf: Buffer,
    metas: []Tfp5TensorMeta,

    pub fn deinit(self: *DenseShard, a: std.mem.Allocator) void {
        self.rb_woffs_buf.deinit();
        self.rb_rates_buf.deinit();
        self.weights_buf.deinit();
        self.su_sv_buf.deinit();
        self.scales_buf.deinit();
        a.free(self.metas);
        self.map.deinit();
    }
};

pub fn allocOrCopySlice(ctx: *mtl.Context, comptime T: type, items: []const T) !Buffer {
    const byte_len = @max(@as(usize, 16), items.len * @sizeOf(T));
    const buf = try ctx.allocBuffer(byte_len);
    if (items.len > 0) {
        @memcpy(buf.ptr[0 .. items.len * @sizeOf(T)], std.mem.sliceAsBytes(items));
    } else {
        @memset(buf.ptr[0..byte_len], 0);
    }
    return buf;
}

// ============================================================================
// Unit Tests
// ============================================================================

test {
    _ = @import("tfq5_test.zig");
    _ = @import("tfq5_gpu_test.zig");
    _ = @import("tfq5_moe_barrier_test.zig");
}

test {
    _ = @import("tfq5_batched_test.zig");
}
