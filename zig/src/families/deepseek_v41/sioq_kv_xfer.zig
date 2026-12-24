//! P18: Cross-Backend Compact MLA `.sioq-kv` ("SIQKV002") Disaggregated Prefill-to-Decode Wire Format. Enables
const std = @import("std");
const core = @import("core");
const sioq_kv = @import("sioq_v098_math.zig");
const Config = @import("config.zig").Config;
const g = @import("handoff/geometry.zig");
const hc = @import("handoff/codec.zig");
const fp4 = @import("handoff/fp4.zig");

pub const magic: [8]u8 = "SIQKV002".*;
pub const format_version: u32 = 2;
pub const header_bytes: usize = 128;
pub const metal_index_key_bytes: usize = 68;
pub const cuda_ring_rows: u32 = 256;
pub const cuda_page_tokens: u32 = 256;

pub const Flag = struct {
    /// Compressed MLA latent rows (`comp.{2,8,14,20}`) are packed in CUDA 584 B FP8+BF16-RoPE format (else 1024 B
    pub const comp_fp8: u32 = 1 << 0;
    /// Sliding-window rows (`L0..39`) are packed in CUDA 584 B FP8+BF16-RoPE format (else 1024 B BF16).
    pub const swa_fp8: u32 = 1 << 1;
    /// Ratio-2 compressor carries (`L2, L8, L14`, `[2][512] f32` = 4096 B each) follow the SWA windows.
    pub const has_carries: u32 = 1 << 2;
};

pub const Error = error{
    BadMagic,
    UnsupportedVersion,
    CorruptHeader,
    CorruptPayload,
    ArchMismatch,
    TokenizerMismatch,
    AdapterMismatch,
    PrefixHashMismatch,
    TruncatedBlob,
    BadShape,
    BadToken,
    OutOfMemory,
};

/// Opt-in gate: `TF_SIOQ_KV_XFER=1` enables disaggregated `/v1/sioq/kv/{export,import}` endpoints (default off).
pub fn isEnabled() bool {
    return @import("sys").environment.read(bool, "TF_SIOQ_KV_XFER", false) catch false;
}

/// Fixed 128-byte little-endian cross-backend `.sioq-kv` wire header.
pub const Header = extern struct {
    magic: [8]u8 = magic,
    version: u32 = format_version,
    flags: u32 = 0,
    arch_hash: u64 = 0,
    adapter_tag: u64 = 0,
    tokenizer_hash: u64 = 0,
    prefix_xxh3_128: [16]u8 = @splat(0),
    token_count: u32 = 0,
    layers: u16 = 0,
    window_rows: u16 = 0,
    num_sources: u16 = 0,
    head_dim: u16 = 0,
    payload_crc32c: u32 = 0,
    payload_bytes: u64 = 0,
    header_crc32c: u32 = 0,
    reserved: [44]u8 = @splat(0),

    comptime {
        if (@sizeOf(Header) != header_bytes) @compileError("sioq_kv_xfer.Header must be exactly 128 bytes");
    }

    pub fn computeHeaderCrc(h: *const Header) u32 {
        var copy = h.*;
        copy.header_crc32c = 0;
        return sioq_kv.crc32c(std.mem.asBytes(&copy));
    }

    pub fn seal(h: *Header) void {
        h.header_crc32c = h.computeHeaderCrc();
    }
};

/// Architecture-only hash (independent of backend weight quantization format `-nax` vs `-sm12x`).
pub fn computeArchHash(c: *const Config) u64 {
    var h = std.hash.XxHash64.init(0xD541_510C_4B56_0002);
    h.update("dsv41-cross-backend-mla-kv-v2\x00");
    h.update(std.mem.asBytes(&c.layers));
    h.update(std.mem.asBytes(&c.hidden));
    h.update(std.mem.asBytes(&c.head_dim));
    h.update(std.mem.asBytes(&c.rope_dim));
    h.update(std.mem.asBytes(&c.index_dim));
    h.update(std.mem.asBytes(&c.window));
    h.update(std.mem.asBytes(&c.vocab));
    for (c.kv_sources.items()) |src| {
        h.update(std.mem.asBytes(&src));
        const ratio = c.compressRatio(src);
        h.update(std.mem.asBytes(&ratio));
    }
    return h.final();
}

pub fn computeTokenizerHash(c: *const Config) u64 {
    var h = std.hash.XxHash64.init(0x706B_510C_0002_0001);
    h.update(std.mem.asBytes(&c.vocab));
    h.update(std.mem.asBytes(&c.user));
    h.update(std.mem.asBytes(&c.assistant));
    h.update(std.mem.asBytes(&c.think_open));
    return h.final();
}

/// Fast bit-exact scalar twin of CUDA `kv_glue.cu:kv_norm_store` / `handoff/synth.zig:encodeRecord`: 448 E4M3 NoPE
pub fn encodeCudaRecord(row: *const [512]u16, rec: *[g.cuda_record_bytes]u8) void {
    const floor: f32 = @bitCast(@as(u32, 0x38d1b717));
    for (0..g.cuda_tiles) |t| {
        var peak: f32 = 0;
        const base = t * g.cuda_tile;
        for (base..base + g.cuda_tile) |d| {
            peak = @max(peak, @abs(hc.bf16ToF32(row[d])));
        }
        const bits: u32 = @bitCast(@max(peak, floor));
        const e: i32 = @as(i32, @intCast((bits >> 23) & 255)) - 135 + @intFromBool((bits & 0x7fffff) > 0x600000);
        const inv: f32 = @bitCast(@as(u32, @intCast(127 - e)) << 23);
        for (base..base + g.cuda_tile) |d| {
            rec[d] = fp4.e4code(hc.bf16ToF32(row[d]) * inv);
        }
        rec[g.cuda_values_bytes + t] = @intCast(e + 127);
    }
    rec[g.cuda_values_bytes + g.cuda_tiles] = 0;
    for (0..64) |j| {
        std.mem.writeInt(u16, rec[g.cuda_nope + 2 * j ..][0..2], row[g.cuda_nope + j], .little);
    }
}

/// Fast bit-exact scalar twin of CUDA `_index_k` KFP8 (`handoff/synth.zig:encodeIndex`): 128 E4M3 codes + 1
pub fn encodeCudaIndex(row: *const [128]u16, out: *[g.cuda_index_fp8_bytes]u8) void {
    var amax: f32 = 0;
    for (row) |v| amax = @max(amax, @abs(hc.bf16ToF32(v)));
    const scaled_max: f32 = @max(amax, 1e-4) / 448.0;
    const b: u32 = @bitCast(scaled_max);
    const e: i32 = @as(i32, @intCast((b >> 23) & 255)) - 127 + @intFromBool((b & 0x7fffff) != 0);
    const s: f32 = @bitCast(@as(u32, @intCast(e + 127)) << 23);
    const inv: f32 = @bitCast(@as(u32, @intCast(127 - e)) << 23);
    for (row, 0..) |v, d| {
        out[d] = fp4.e4code(hc.bf16ToF32(v) * inv);
    }
    std.mem.writeInt(u32, out[128..][0..4], @bitCast(s), .little);
}

/// Converts one Metal 68-byte E2M1+E8M0 index key row directly to CUDA's 132-byte KFP8 row.
pub fn metalIndexToCudaFp8(metal_row: *const [metal_index_key_bytes]u8, out: *[g.cuda_index_fp8_bytes]u8) void {
    var bf16: [128]u16 = undefined;
    fp4.unpackIndex(metal_row, &bf16);
    encodeCudaIndex(&bf16, out);
}

pub fn ratio2SourceCount(c: *const Config) usize {
    var n: usize = 0;
    for (c.kv_sources.items()) |src| {
        if (c.compressRatio(src) == 2) n += 1;
    }
    return n;
}

/// Computes exact payload size in bytes for the given config, token count, and flags.
pub fn expectedPayloadBytes(c: *const Config, token_count: u32, flags: u32) u64 {
    const win_rows: u64 = @min(token_count, c.window);
    const swa_row_b: u64 = if ((flags & Flag.swa_fp8) != 0) g.cuda_record_bytes else @as(u64, c.head_dim) * 2;
    const comp_row_b: u64 = if ((flags & Flag.comp_fp8) != 0) g.cuda_record_bytes else @as(u64, c.head_dim) * 2;
    var total: u64 = @as(u64, token_count) * 4; // token_ids
    total += @as(u64, c.layers) * win_rows * swa_row_b;
    if ((flags & Flag.has_carries) != 0) {
        total += @as(u64, ratio2SourceCount(c)) * 2 * @as(u64, c.head_dim) * 4;
    }
    for (c.kv_sources.items()) |src| {
        const rows: u64 = token_count / c.compressRatio(src);
        total += rows * (comp_row_b + metal_index_key_bytes);
    }
    return total;
}

/// Backend-neutral views over a Metal slot's live KV state (or host snapshot) for packing into `SIQKV002`.
pub const MetalSourceView = struct {
    layer: u32,
    /// Compressed BF16 latent rows `[rows][512] u16` (little-endian bytes, at least `(token_count/ratio) * 1024`
    pool_bf16: []const u8,
    /// Packed Metal FP4 index key rows `[rows][68] u8`.
    keys_fp4: []const u8,
    /// Metal ratio-2 carry `[4][512] f32` (8192 B: `kv[0], kv[1], sc[0], sc[1]`), or empty for ratio-1.
    carry_metal: []const u8 = &.{},
};

pub const MetalInput = struct {
    /// Mirrored Metal SWA window buffers, one per backbone layer (`0..c.layers`), each `>= window_slots * 1024` bytes.
    windows: []const []const u8,
    window_slots: u32,
    /// KV source views in `c.kv_sources` order (`{2, 8, 14, 20}`).
    sources: []const MetalSourceView,
    tokens: []const u32,
    adapter_tag: u64 = 0,
    compact_fp8: bool = true,
};

/// Packs a Metal slot's KV state after `in.tokens` into a self-contained, CRC32C-sealed `SIQKV002` blob.
pub fn packFromMetal(gpa: std.mem.Allocator, c: *const Config, in: MetalInput) Error![]u8 {
    if (in.tokens.len == 0 or in.tokens.len > (1 << 20)) return error.BadShape;
    if (in.windows.len != c.layers or in.sources.len != c.kv_sources.len or c.head_dim != 512) return error.BadShape;
    if (in.window_slots < c.window) return error.BadShape;
    const token_count: u32 = @intCast(in.tokens.len);
    const win_rows: u32 = @min(token_count, c.window);
    const flags: u32 = Flag.has_carries | (if (in.compact_fp8) (Flag.comp_fp8 | Flag.swa_fp8) else 0);
    const payload_len: usize = @intCast(expectedPayloadBytes(c, token_count, flags));
    const out = try gpa.alloc(u8, header_bytes + payload_len);
    errdefer gpa.free(out);

    const payload = out[header_bytes..];
    var off: usize = 0;

    // 1. Token IDs (u32 little-endian)
    for (in.tokens) |tok| {
        if (tok >= c.vocab) return error.BadToken;
        std.mem.writeInt(u32, payload[off..][0..4], tok, .little);
        off += 4;
    }

    // 2. Live SWA windows: only [token_count - win_rows .. token_count) in chronological order (unmirrored!)
    const pos_start: u32 = token_count - win_rows;
    const row_bf16_bytes: usize = @as(usize, c.head_dim) * 2;
    var tmp_row: [512]u16 = undefined;
    for (0..c.layers) |l| {
        const wbuf = in.windows[l];
        if (wbuf.len < @as(usize, in.window_slots) * row_bf16_bytes) return error.BadShape;
        for (0..win_rows) |i| {
            const pos = pos_start + @as(u32, @intCast(i));
            const slot_row: usize = pos % in.window_slots;
            const src_bytes = wbuf[slot_row * row_bf16_bytes ..][0..row_bf16_bytes];
            if (in.compact_fp8) {
                tmp_row = hc.loadRow(512, src_bytes);
                encodeCudaRecord(&tmp_row, payload[off..][0..g.cuda_record_bytes]);
                off += g.cuda_record_bytes;
            } else {
                @memcpy(payload[off..][0..row_bf16_bytes], src_bytes);
                off += row_bf16_bytes;
            }
        }
    }

    // 3. Ratio-2 compressor carries: extract Metal even-slot kv[0] (bytes 0..2048) + sc[0] (bytes 4096..6144) -> CUDA
    const single_vec_bytes: usize = @as(usize, c.head_dim) * 4;
    for (c.kv_sources.items(), 0..) |src_layer, si| {
        const sv = in.sources[si];
        if (sv.layer != src_layer) return error.BadShape;
        if (c.compressRatio(src_layer) != 2) continue;
        if (sv.carry_metal.len == 0) {
            @memset(payload[off..][0 .. 2 * single_vec_bytes], 0);
        } else {
            if (sv.carry_metal.len < 4 * single_vec_bytes) return error.BadShape;
            @memcpy(payload[off..][0..single_vec_bytes], sv.carry_metal[0..single_vec_bytes]);
            @memcpy(payload[off + single_vec_bytes ..][0..single_vec_bytes], sv.carry_metal[2 * single_vec_bytes ..][0..single_vec_bytes]);
        }
        off += 2 * single_vec_bytes;
    }

    // 4. Compressed MLA pools & FP4 index keys per KV source
    for (c.kv_sources.items(), 0..) |src_layer, si| {
        const sv = in.sources[si];
        const ratio = c.compressRatio(src_layer);
        const rows: usize = token_count / ratio;
        if (sv.pool_bf16.len < rows * row_bf16_bytes) return error.BadShape;
        if (sv.keys_fp4.len < rows * metal_index_key_bytes) return error.BadShape;
        if (in.compact_fp8) {
            for (0..rows) |r| {
                tmp_row = hc.loadRow(512, sv.pool_bf16[r * row_bf16_bytes ..][0..row_bf16_bytes]);
                encodeCudaRecord(&tmp_row, payload[off..][0..g.cuda_record_bytes]);
                off += g.cuda_record_bytes;
            }
        } else {
            const cbytes = rows * row_bf16_bytes;
            @memcpy(payload[off..][0..cbytes], sv.pool_bf16[0..cbytes]);
            off += cbytes;
        }
        const kbytes = rows * metal_index_key_bytes;
        @memcpy(payload[off..][0..kbytes], sv.keys_fp4[0..kbytes]);
        off += kbytes;
    }

    std.debug.assert(off == payload_len);
    var hdr: Header = .{
        .flags = flags,
        .arch_hash = computeArchHash(c),
        .adapter_tag = in.adapter_tag,
        .tokenizer_hash = computeTokenizerHash(c),
        .prefix_xxh3_128 = sioq_kv.prefixHash128(in.tokens),
        .token_count = token_count,
        .layers = @intCast(c.layers),
        .window_rows = @intCast(win_rows),
        .num_sources = @intCast(c.kv_sources.len),
        .head_dim = @intCast(c.head_dim),
        .payload_crc32c = sioq_kv.crc32c(payload),
        .payload_bytes = payload_len,
    };
    hdr.seal();
    @memcpy(out[0..header_bytes], std.mem.asBytes(&hdr));
    return out;
}

/// Strictly validates a `SIQKV002` wire blob (header CRC, payload CRC, arch, tokenizer, adapter tag, prefix hash).
pub fn validateBlob(c: *const Config, raw: []const u8, expected_adapter_tag: u64) Error!Header {
    if (raw.len < header_bytes) return error.TruncatedBlob;
    var hdr: Header = undefined;
    @memcpy(std.mem.asBytes(&hdr), raw[0..header_bytes]);
    if (!std.mem.eql(u8, &hdr.magic, &magic)) return error.BadMagic;
    if (hdr.version != format_version) return error.UnsupportedVersion;
    if (hdr.header_crc32c != hdr.computeHeaderCrc()) return error.CorruptHeader;
    if (hdr.arch_hash != computeArchHash(c)) return error.ArchMismatch;
    if (hdr.tokenizer_hash != computeTokenizerHash(c)) return error.TokenizerMismatch;
    if (hdr.adapter_tag != expected_adapter_tag) return error.AdapterMismatch;
    if (hdr.token_count == 0 or hdr.layers != c.layers or hdr.num_sources != c.kv_sources.len or hdr.head_dim != c.head_dim) return error.BadShape;
    if (hdr.window_rows != @min(hdr.token_count, c.window)) return error.BadShape;
    const expected_payload = expectedPayloadBytes(c, hdr.token_count, hdr.flags);
    if (hdr.payload_bytes != expected_payload) return error.BadShape;
    if (raw.len != header_bytes + @as(usize, @intCast(hdr.payload_bytes))) return error.TruncatedBlob;
    const payload = raw[header_bytes..];
    if (sioq_kv.crc32c(payload) != hdr.payload_crc32c) return error.CorruptPayload;

    // Verify prefix token digest (little-endian u32 token array at start of payload)
    const n: usize = hdr.token_count;
    const tok_bytes = payload[0 .. n * 4];
    const lo = std.hash.XxHash64.hash(0x510C_4B56_0000_0001, tok_bytes);
    const hi = std.hash.XxHash64.hash(0x9E37_79B9_7F4A_7C15, tok_bytes);
    var digest: [16]u8 = undefined;
    std.mem.writeInt(u64, digest[0..8], lo, .little);
    std.mem.writeInt(u64, digest[8..16], hi, .little);
    if (!std.mem.eql(u8, &digest, &hdr.prefix_xxh3_128)) return error.PrefixHashMismatch;
    return hdr;
}

pub const unpack = @import("sioq_kv_xfer_unpack.zig");
pub const CudaUnpacked = unpack.CudaUnpacked;
pub const unpackToCuda = unpack.unpackToCuda;

test {
    _ = @import("sioq_kv_xfer_test.zig");
}
