//! SiOQ SIOQHI01 hot-expert companion header and SIOQ_HI_FLAG_SHARED_SOURCE validator.

const std = @import("std");
const t = @import("sioq_v098_types.zig");
const v = @import("sioq_v098_validate.zig");

const LoaderError = t.LoaderError;

pub const HI_COMPANION_MAGIC: u64 = 0x31304948514F4953; // "SIOQHI01" LE
pub const HI_HEADER_VERSION: u16 = 1;
pub const HI_ALIGN_UNIVERSAL: u32 = 65536;

pub const HI_FLAG_SEALED: u32 = 1 << 0;
pub const HI_FLAG_SCALE_SHARED: u32 = 1 << 1;
pub const HI_FLAG_DOWN_SPLIT_ALIGNED: u32 = 1 << 2;
pub const HI_FLAG_HAS_LAYER_MAP: u32 = 1 << 3;
pub const HI_FLAG_HAS_EXPERT_CRC32: u32 = 1 << 4;
pub const HI_FLAG_SHARED_SOURCE: u32 = 1 << 5;
pub const HI_FLAG_KNOWN_MASK: u32 = (1 << 6) - 1;

pub const HiCompanionKind = enum(u16) {
    full_replace = 0,
    refinement_plane = 1,
    neuron_subslab = 2,
    rm13_halfbit = 3,
};

pub const HiCompanionHeader = extern struct {
    magic: u64,
    version_major: u16,
    version_minor: u16,
    header_bytes: u32,
    layout_abi: u32,
    payload_align_bytes: u32,
    cold_tier: u32,
    hot_tier: u32,
    companion_kind: u16,
    scale_mode: u16,
    rotation: u16,
    group_size: u16,
    flags: u32,
    num_model_layers: u32,
    num_moe_layers: u32,
    first_moe_layer: u32,
    num_experts: u32,
    hidden_dim: u32,
    moe_inter_dim: u32,
    sub_n_cols: u32,
    rot_seed_crc32: u32,
    _pad0: u32,
    file_bytes: u64,
    payload_offset: u64,
    up_bytes: u64,
    dn_bytes: u64,
    expert_stride: u64,
    layer_map_offset: u64,
    expert_crc_offset: u64,
    target_weights_sha256: [32]u8,
    header_crc32: u32,
    reserved: [84]u8,
};

comptime {
    if (@sizeOf(HiCompanionHeader) != 256) @compileError("HiCompanionHeader must be 256 bytes");
}

fn rangesOverlap(a0: u64, a1: u64, b0: u64, b1: u64) bool {
    return a0 < b1 and b0 < a1;
}

fn validateTableBounds(offset: u64, bytes: u64, file_bytes: u64) LoaderError!u64 {
    if (offset < @sizeOf(HiCompanionHeader) or (offset & 63) != 0 or
        offset > file_bytes or bytes > file_bytes - offset)
    {
        return error.InvalidArg;
    }
    return offset + bytes;
}

fn validateLayerMap(table: []const u8, num_model_layers: u32, num_moe_layers: u32) LoaderError!void {
    var seen_stack: [64]u64 = @splat(0);
    var moe_count: u32 = 0;
    var i: u32 = 0;
    while (i < num_model_layers) : (i += 1) {
        const off = @as(usize, i) * 4;
        const val = std.mem.readInt(i32, table[off..][0..4], .little);
        if (val == -1) continue;
        if (val < 0 or @as(u32, @intCast(val)) >= num_moe_layers) return error.InvalidArg;
        const idx: u32 = @intCast(val);
        if (num_moe_layers <= 4096) {
            const word = idx >> 6;
            const bit = @as(u64, 1) << @intCast(idx & 63);
            if ((seen_stack[word] & bit) != 0) return error.InvalidArg;
            seen_stack[word] |= bit;
        } else {
            var j: u32 = 0;
            while (j < i) : (j += 1) {
                const prev = std.mem.readInt(i32, table[@as(usize, j) * 4 ..][0..4], .little);
                if (prev == val) return error.InvalidArg;
            }
        }
        moe_count += 1;
    }
    if (moe_count != num_moe_layers) return error.InvalidArg;
}

pub fn validateHiCompanion(buf: []const u8, expected_sha: ?[32]u8) LoaderError!HiCompanionHeader {
    return validateHiCompanionEx(buf, expected_sha, null);
}

/// Validates a SIOQHI01 companion; SHARED_SOURCE requires FULL_REPLACE and matches source_sha256.
pub fn validateHiCompanionEx(
    buf: []const u8,
    expected_weights_sha: ?[32]u8,
    expected_source_sha: ?[32]u8,
) LoaderError!HiCompanionHeader {
    if (buf.len < @sizeOf(HiCompanionHeader)) return error.InvalidArg;
    var hdr: HiCompanionHeader = undefined;
    @memcpy(std.mem.asBytes(&hdr), buf[0..@sizeOf(HiCompanionHeader)]);
    if (hdr.magic != HI_COMPANION_MAGIC) return error.BadMagic;
    if (hdr.version_major != HI_HEADER_VERSION or hdr.header_bytes != @sizeOf(HiCompanionHeader)) {
        return error.Unsupported;
    }
    if ((hdr.flags & HI_FLAG_SEALED) == 0) return error.InvalidArg;

    const stored = hdr.header_crc32;
    hdr.header_crc32 = 0;
    if (t.crc32c(std.mem.asBytes(&hdr), 0) != stored) return error.BadCrc;
    hdr.header_crc32 = stored;

    if (hdr.file_bytes != buf.len) return error.InvalidArg;
    if (hdr.payload_align_bytes < HI_ALIGN_UNIVERSAL or
        (hdr.payload_align_bytes & (hdr.payload_align_bytes - 1)) != 0)
    {
        return error.InvalidArg;
    }
    if ((hdr.flags & ~HI_FLAG_KNOWN_MASK) != 0) return error.Unsupported;
    if (hdr.companion_kind > @backingInt(HiCompanionKind.rm13_halfbit)) return error.Unsupported;
    if (!t.isValidLayoutAbi(hdr.layout_abi)) return error.Unsupported;
    if (!v.scaleModeIsValid(hdr.scale_mode)) return error.Unsupported;
    if (!v.rotationIsValid(hdr.rotation)) return error.Unsupported;
    _ = std.enums.fromInt(t.Tier, hdr.hot_tier) orelse return error.Unsupported;
    _ = std.enums.fromInt(t.Tier, hdr.cold_tier) orelse return error.Unsupported;
    if (hdr.num_model_layers == 0 or hdr.num_moe_layers == 0 or
        hdr.num_moe_layers > hdr.num_model_layers or hdr.num_experts == 0 or
        hdr.hidden_dim == 0 or hdr.moe_inter_dim == 0 or
        hdr.sub_n_cols == 0 or hdr.sub_n_cols > hdr.moe_inter_dim)
    {
        return error.InvalidArg;
    }
    if ((hdr.flags & HI_FLAG_HAS_LAYER_MAP) == 0) {
        const span = std.math.add(u64, hdr.first_moe_layer, hdr.num_moe_layers) catch return error.Overflow;
        if (span > hdr.num_model_layers) return error.InvalidArg;
    }
    if (t.isAllZero(&hdr.target_weights_sha256)) return error.InvalidArg;

    if ((hdr.flags & HI_FLAG_SHARED_SOURCE) != 0) {
        if (hdr.companion_kind != @backingInt(HiCompanionKind.full_replace)) return error.Unsupported;
        if (expected_source_sha) |ss| {
            if (t.isAllZero(&ss)) return error.InvalidArg;
            if (!std.mem.eql(u8, &hdr.target_weights_sha256, &ss)) return error.KeyMismatch;
        } else if (expected_weights_sha) |ws| {
            if (!std.mem.eql(u8, &hdr.target_weights_sha256, &ws)) return error.KeyMismatch;
        }
    } else if (expected_weights_sha) |es| {
        if (!std.mem.eql(u8, &hdr.target_weights_sha256, &es)) return error.InvalidArg;
    }

    const align_mask = @as(u64, hdr.payload_align_bytes) - 1;
    if (hdr.expert_stride == 0 or (hdr.expert_stride & align_mask) != 0) return error.InvalidArg;
    if (hdr.up_bytes > hdr.expert_stride or hdr.dn_bytes > hdr.expert_stride - hdr.up_bytes) {
        return error.InvalidArg;
    }
    if (hdr.payload_offset < @sizeOf(HiCompanionHeader) or
        (hdr.payload_offset & align_mask) != 0 or
        hdr.payload_offset > hdr.file_bytes)
    {
        return error.InvalidArg;
    }
    const total_records = std.math.mul(u64, hdr.num_moe_layers, hdr.num_experts) catch return error.Overflow;
    if (total_records == 0 or total_records > (hdr.file_bytes - hdr.payload_offset) / hdr.expert_stride) {
        return error.InvalidArg;
    }
    const payload_end = hdr.payload_offset + total_records * hdr.expert_stride;
    var lm_end: u64 = 0;
    const has_lm = (hdr.flags & HI_FLAG_HAS_LAYER_MAP) != 0;
    if (has_lm) {
        const lm_bytes = std.math.mul(u64, hdr.num_model_layers, 4) catch return error.Overflow;
        lm_end = try validateTableBounds(hdr.layer_map_offset, lm_bytes, hdr.file_bytes);
        if (rangesOverlap(hdr.layer_map_offset, lm_end, hdr.payload_offset, payload_end)) {
            return error.InvalidArg;
        }
        try validateLayerMap(buf[@intCast(hdr.layer_map_offset)..@intCast(lm_end)], hdr.num_model_layers, hdr.num_moe_layers);
    }
    if ((hdr.flags & HI_FLAG_HAS_EXPERT_CRC32) != 0) {
        const crc_bytes = std.math.mul(u64, total_records, 4) catch return error.Overflow;
        const crc_end = try validateTableBounds(hdr.expert_crc_offset, crc_bytes, hdr.file_bytes);
        if (rangesOverlap(hdr.expert_crc_offset, crc_end, hdr.payload_offset, payload_end)) {
            return error.InvalidArg;
        }
        if (has_lm and rangesOverlap(hdr.expert_crc_offset, crc_end, hdr.layer_map_offset, lm_end)) {
            return error.InvalidArg;
        }
        const rec_len = hdr.up_bytes + hdr.dn_bytes;
        var idx: u64 = 0;
        while (idx < total_records) : (idx += 1) {
            const rec_off = hdr.payload_offset + idx * hdr.expert_stride;
            const crc_off = hdr.expert_crc_offset + idx * 4;
            const stored_crc = std.mem.readInt(u32, buf[@intCast(crc_off)..][0..4], .little);
            if (t.crc32c(buf[@intCast(rec_off)..@intCast(rec_off + rec_len)], 0) != stored_crc) {
                return error.BadCrc;
            }
        }
    }
    return hdr;
}
