//! Opt-in versioned, checksummed Qwen4 sparse-index state section for exact SSD prompt cache images.
const std = @import("std");
const env = @import("sys").environment;

pub const env_name = "TF_QWEN4_SSD_SPARSE_STATE";
pub const header_magic: [8]u8 = "TFQ4SS01".*;
pub const trailer_magic: [8]u8 = "TFQ4SE01".*;
pub const format_version: u32 = 1;
pub const header_bytes: usize = 128;
pub const layer_desc_bytes: usize = 40;
pub const trailer_bytes: usize = 56;
pub const max_layers: u32 = 512;

pub const flag_has_pooled: u32 = 1 << 0;
pub const flag_chunked_assembly: u32 = 1 << 1;
pub const known_flags_mask: u32 = flag_has_pooled | flag_chunked_assembly;

pub const QuantPack = enum(u32) {
    bf16 = 1,
    tfq5 = 2,
    tfp6 = 3,
    exlr8 = 4,
    exl3 = 5,
    nvfp4 = 6,
    fp8_block128 = 7,
    mlx_q4 = 8,
    mlx_q8 = 9,

    pub fn fromU32(raw: u32) Error!QuantPack {
        return std.enums.fromInt(QuantPack, raw) orelse error.QuantPackMismatch;
    }
};

pub const Error = error{
    InvalidEnvironment,
    LiveSparsePersistenceUnsupported,
    MissingSparseSection,
    CorruptHeaderMagic,
    CorruptTrailerMagic,
    UnsupportedVersion,
    UnknownFlags,
    NonZeroReserved,
    TruncatedImage,
    LengthMismatch,
    BaseImageChecksumMismatch,
    SectionCrcMismatch,
    SectionSha256Mismatch,
    LayerCrcMismatch,
    LayoutTagMismatch,
    QuantPackMismatch,
    TopologyMismatch,
    CheckpointRevisionMismatch,
    TokenPositionMismatch,
    LayerCountMismatch,
    LayerGeometryMismatch,
    UnsortedLayerIndex,
    InvalidGeometry,
    DimensionOverflow,
    OutOfMemory,
};

pub const LayerSpec = struct {
    layer_index: u32,
    index_heads: u32,
    index_dim: u32,
    index_budget: u32,
    index_ratio: u32,

    pub fn validate(self: LayerSpec) Error!void {
        if (self.index_heads == 0 or self.index_dim == 0 or self.index_ratio == 0 or self.index_budget == 0) {
            return error.InvalidGeometry;
        }
        if (self.index_budget % self.index_ratio != 0) return error.InvalidGeometry;
    }

    pub fn expectedIndexBytes(self: LayerSpec, token_pos: u32) Error!u64 {
        try self.validate();
        const elems = std.math.mul(u64, token_pos, self.index_dim) catch return error.DimensionOverflow;
        return std.math.mul(u64, elems, 2) catch return error.DimensionOverflow;
    }

    pub fn expectedPooledBytes(self: LayerSpec, token_pos: u32) Error!u64 {
        try self.validate();
        const blocks: u64 = @as(u64, token_pos) / @as(u64, self.index_ratio);
        const elems = std.math.mul(u64, blocks, self.index_dim) catch return error.DimensionOverflow;
        return std.math.mul(u64, elems, 2) catch return error.DimensionOverflow;
    }
};

pub const Identity = struct {
    layout_tag: u64,
    quant_pack: QuantPack,
    rank: u32,
    world_size: u32,
    checkpoint_revision: [32]u8,
    token_pos: u32,
    chunk_size: u32,

    pub fn validate(self: Identity) Error!void {
        if (self.world_size == 0 or self.rank >= self.world_size) return error.TopologyMismatch;
        if (self.chunk_size == 0) return error.InvalidGeometry;
    }

    /// Computes a canonical 64-bit layout tag binding QSA layer schedules and KV/index geometry.
    pub fn computeLayoutTag(layers: []const LayerSpec, kv_heads: u32, head_dim: u32, chunk_size: u32) u64 {
        var h = std.crypto.hash.sha2.Sha256.init(.{});
        h.update("qwen4-ssd-sparse-layout-v1");
        var fixed: [16]u8 = undefined;
        std.mem.writeInt(u32, fixed[0..4], kv_heads, .little);
        std.mem.writeInt(u32, fixed[4..8], head_dim, .little);
        std.mem.writeInt(u32, fixed[8..12], chunk_size, .little);
        std.mem.writeInt(u32, fixed[12..16], @intCast(layers.len), .little);
        h.update(&fixed);
        for (layers) |l| {
            var row: [20]u8 = undefined;
            std.mem.writeInt(u32, row[0..4], l.layer_index, .little);
            std.mem.writeInt(u32, row[4..8], l.index_heads, .little);
            std.mem.writeInt(u32, row[8..12], l.index_dim, .little);
            std.mem.writeInt(u32, row[12..16], l.index_budget, .little);
            std.mem.writeInt(u32, row[16..20], l.index_ratio, .little);
            h.update(&row);
        }
        const digest = h.finalResult();
        return std.mem.readInt(u64, digest[0..8], .little);
    }
};

pub const LayerState = struct {
    spec: LayerSpec,
    index_bytes: []const u8,
    pooled_bytes: []const u8,
};

pub const OwnedLayer = struct {
    spec: LayerSpec,
    index_bytes: []u8,
    pooled_bytes: []u8,
};

pub const Restored = struct {
    base_image: []u8,
    layers: []OwnedLayer,
    flags: u32,
    chunk_size: u32,
    sparse_present: bool,

    pub fn deinit(self: *Restored, a: std.mem.Allocator) void {
        a.free(self.base_image);
        for (self.layers) |l| {
            a.free(l.index_bytes);
            a.free(l.pooled_bytes);
        }
        a.free(self.layers);
        self.* = undefined;
    }
};

pub const RestoreOutcome = union(enum) {
    restored: Restored,
    cold_recompute: Error,
};

/// Parses TF_QWEN4_SSD_SPARSE_STATE strictly: unset or "0" is false, "1" is true, anything else fails closed.
pub fn parseFlag(raw: ?[]const u8) Error!bool {
    const text = raw orelse return false;
    if (std.mem.eql(u8, text, "0")) return false;
    if (std.mem.eql(u8, text, "1")) return true;
    return error.InvalidEnvironment;
}

/// Fail-closed refusal message for unwired live GPU serving boundaries; null when unset or "0".
pub fn liveRefusalFrom(a: std.mem.Allocator, raw: ?[]const u8) std.mem.Allocator.Error!?[]const u8 {
    const enabled = parseFlag(raw) catch {
        return try env.describe(a, env_name, raw.?);
    };
    if (!enabled) return null;
    return try a.dupe(u8, env_name ++ "=1 is refused on live Qwen4 serving until GPU SSD sparse-state persistence is wired; unset or set 0");
}

/// Process-environment check for live CUDA/Metal Qwen4 serving boundaries.
pub fn liveRefusalProcess(a: std.mem.Allocator) std.mem.Allocator.Error!?[]const u8 {
    return liveRefusalFrom(a, env.rawText(env_name));
}

/// Allocation-free process-environment check for native host admission.
pub fn liveRefusalStatic() ?[]const u8 {
    const raw = env.rawText(env_name);
    const enabled = parseFlag(raw) catch {
        return env_name ++ " must be 0 or 1 (unset defaults to 0)";
    };
    if (!enabled) return null;
    return env_name ++ "=1 is refused on live Qwen4 serving until GPU SSD sparse-state persistence is wired; unset or set 0";
}

fn crc32(bytes: []const u8) u32 {
    return std.hash.Crc32.hash(bytes);
}

fn sha256(bytes: []const u8) [32]u8 {
    var out: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(bytes, &out, .{});
    return out;
}

fn readU32(bytes: []const u8, off: usize) u32 {
    return std.mem.readInt(u32, bytes[off..][0..4], .little);
}

fn readU64(bytes: []const u8, off: usize) u64 {
    return std.mem.readInt(u64, bytes[off..][0..8], .little);
}

fn writeU32(bytes: []u8, off: usize, v: u32) void {
    std.mem.writeInt(u32, bytes[off..][0..4], v, .little);
}

fn writeU64(bytes: []u8, off: usize, v: u64) void {
    std.mem.writeInt(u64, bytes[off..][0..8], v, .little);
}

/// Encodes an exact SSD prompt image; when `enabled` is false, emits exact legacy bytes with zero extra work.
pub fn encodeImage(
    a: std.mem.Allocator,
    enabled: bool,
    base_image: []const u8,
    id: Identity,
    layers: []const LayerState,
    flags: u32,
) Error![]u8 {
    if (!enabled) {
        return a.dupe(u8, base_image) catch return error.OutOfMemory;
    }
    try id.validate();
    if (flags & ~known_flags_mask != 0) return error.UnknownFlags;
    if (layers.len > max_layers) return error.LayerCountMismatch;

    const desc_table_bytes = std.math.mul(u64, layers.len, layer_desc_bytes) catch return error.DimensionOverflow;
    var payload_bytes: u64 = 0;
    for (layers, 0..) |layer, i| {
        try layer.spec.validate();
        if (i > 0 and layer.spec.layer_index <= layers[i - 1].spec.layer_index) return error.UnsortedLayerIndex;
        const want_idx = try layer.spec.expectedIndexBytes(id.token_pos);
        const want_pool = if ((flags & flag_has_pooled) != 0) try layer.spec.expectedPooledBytes(id.token_pos) else 0;
        if (layer.index_bytes.len != want_idx or layer.pooled_bytes.len != want_pool) return error.LengthMismatch;
        payload_bytes = std.math.add(u64, payload_bytes, want_idx) catch return error.DimensionOverflow;
        payload_bytes = std.math.add(u64, payload_bytes, want_pool) catch return error.DimensionOverflow;
    }

    const sparse_payload_bytes = std.math.add(u64, desc_table_bytes, payload_bytes) catch return error.DimensionOverflow;
    const section_body_bytes = std.math.add(u64, header_bytes, sparse_payload_bytes) catch return error.DimensionOverflow;
    const total_section_bytes = std.math.add(u64, section_body_bytes, trailer_bytes) catch return error.DimensionOverflow;
    const total_bytes_u64 = std.math.add(u64, base_image.len, total_section_bytes) catch return error.DimensionOverflow;
    const total_bytes = std.math.cast(usize, total_bytes_u64) orelse return error.DimensionOverflow;

    const out = a.alloc(u8, total_bytes) catch return error.OutOfMemory;
    @memcpy(out[0..base_image.len], base_image);

    const sec_start = base_image.len;
    const hdr = out[sec_start..][0..header_bytes];
    @memset(hdr, 0);
    @memcpy(hdr[0..8], &header_magic);
    writeU32(hdr, 8, format_version);
    writeU32(hdr, 12, flags);
    writeU64(hdr, 16, id.layout_tag);
    writeU32(hdr, 24, @backingInt(id.quant_pack));
    writeU32(hdr, 28, id.rank);
    writeU32(hdr, 32, id.world_size);
    writeU32(hdr, 36, id.token_pos);
    writeU32(hdr, 40, id.chunk_size);
    writeU32(hdr, 44, @intCast(layers.len));
    @memcpy(hdr[48..80], &id.checkpoint_revision);
    writeU64(hdr, 80, base_image.len);
    writeU64(hdr, 88, sparse_payload_bytes);
    const base_digest = sha256(base_image);
    @memcpy(hdr[96..128], &base_digest);

    var desc_off = sec_start + header_bytes;
    var pay_off = desc_off + @as(usize, @intCast(desc_table_bytes));
    for (layers) |layer| {
        var c = std.hash.Crc32.init();
        c.update(layer.index_bytes);
        c.update(layer.pooled_bytes);
        const desc = out[desc_off..][0..layer_desc_bytes];
        writeU32(desc, 0, layer.spec.layer_index);
        writeU32(desc, 4, layer.spec.index_heads);
        writeU32(desc, 8, layer.spec.index_dim);
        writeU32(desc, 12, layer.spec.index_budget);
        writeU32(desc, 16, layer.spec.index_ratio);
        writeU32(desc, 20, c.final());
        writeU64(desc, 24, layer.index_bytes.len);
        writeU64(desc, 32, layer.pooled_bytes.len);
        desc_off += layer_desc_bytes;

        @memcpy(out[pay_off..][0..layer.index_bytes.len], layer.index_bytes);
        pay_off += layer.index_bytes.len;
        @memcpy(out[pay_off..][0..layer.pooled_bytes.len], layer.pooled_bytes);
        pay_off += layer.pooled_bytes.len;
    }

    const sec_body = out[sec_start..pay_off];
    const sec_digest = sha256(sec_body);
    const sec_crc = crc32(sec_body);
    const tr = out[pay_off..][0..trailer_bytes];
    @memcpy(tr[0..32], &sec_digest);
    writeU32(tr, 32, sec_crc);
    writeU32(tr, 36, format_version);
    writeU64(tr, 40, total_section_bytes);
    @memcpy(tr[48..56], &trailer_magic);
    return out;
}

const VerifiedView = struct {
    base_slice: []const u8,
    flags: u32,
    chunk_size: u32,
    desc_start: usize,
    payload_start: usize,
    layer_count: usize,
};

fn verifySection(
    image: []const u8,
    expected: Identity,
    expected_layers: []const LayerSpec,
) Error!VerifiedView {
    try expected.validate();
    if (expected_layers.len > max_layers) return error.LayerCountMismatch;
    if (image.len < trailer_bytes) return error.MissingSparseSection;
    const tr = image[image.len - trailer_bytes ..];
    if (!std.mem.eql(u8, tr[48..56], &trailer_magic)) {
        if (std.mem.indexOf(u8, image, &header_magic) != null) return error.CorruptTrailerMagic;
        return error.MissingSparseSection;
    }
    const tr_version = readU32(tr, 36);
    if (tr_version != format_version) return error.UnsupportedVersion;
    const total_section_u64 = readU64(tr, 40);
    if (total_section_u64 < header_bytes + trailer_bytes) return error.TruncatedImage;
    if (total_section_u64 > image.len) return error.TruncatedImage;
    const total_section: usize = @intCast(total_section_u64);

    const sec_start = image.len - total_section;
    const tr_start = image.len - trailer_bytes;
    const sec_body = image[sec_start..tr_start];
    if (sec_body.len < header_bytes) return error.TruncatedImage;

    const hdr = sec_body[0..header_bytes];
    if (!std.mem.eql(u8, hdr[0..8], &header_magic)) return error.CorruptHeaderMagic;
    if (readU32(hdr, 8) != format_version) return error.UnsupportedVersion;
    const flags = readU32(hdr, 12);
    if (flags & ~known_flags_mask != 0) return error.UnknownFlags;

    const stored_crc = readU32(tr, 32);
    if (crc32(sec_body) != stored_crc) return error.SectionCrcMismatch;
    const computed_sec_sha = sha256(sec_body);
    if (!std.mem.eql(u8, &computed_sec_sha, tr[0..32])) return error.SectionSha256Mismatch;

    const layout_tag = readU64(hdr, 16);
    if (layout_tag != expected.layout_tag) return error.LayoutTagMismatch;
    const quant_pack = try QuantPack.fromU32(readU32(hdr, 24));
    if (quant_pack != expected.quant_pack) return error.QuantPackMismatch;
    const rank = readU32(hdr, 28);
    const world_size = readU32(hdr, 32);
    if (world_size == 0 or rank >= world_size or rank != expected.rank or world_size != expected.world_size) {
        return error.TopologyMismatch;
    }
    const token_pos = readU32(hdr, 36);
    if (token_pos != expected.token_pos) return error.TokenPositionMismatch;
    const chunk_size = readU32(hdr, 40);
    if (chunk_size == 0) return error.InvalidGeometry;
    const qsa_count = readU32(hdr, 44);
    if (qsa_count != expected_layers.len) return error.LayerCountMismatch;
    if (!std.mem.eql(u8, hdr[48..80], &expected.checkpoint_revision)) return error.CheckpointRevisionMismatch;

    const base_len_u64 = readU64(hdr, 80);
    if (base_len_u64 != sec_start) return error.LengthMismatch;
    const sparse_payload_u64 = readU64(hdr, 88);
    const expected_sec_body = std.math.add(u64, header_bytes, sparse_payload_u64) catch return error.DimensionOverflow;
    if (expected_sec_body != sec_body.len) return error.LengthMismatch;

    const base_slice = image[0..sec_start];
    const computed_base_sha = sha256(base_slice);
    if (!std.mem.eql(u8, &computed_base_sha, hdr[96..128])) return error.BaseImageChecksumMismatch;

    const desc_table_u64 = std.math.mul(u64, qsa_count, layer_desc_bytes) catch return error.DimensionOverflow;
    if (desc_table_u64 > sparse_payload_u64) return error.TruncatedImage;
    const desc_start = sec_start + header_bytes;
    const payload_start = desc_start + @as(usize, @intCast(desc_table_u64));

    var pay_off: u64 = payload_start;
    const pay_end: u64 = tr_start;
    for (expected_layers, 0..) |want, i| {
        try want.validate();
        const desc = image[desc_start + i * layer_desc_bytes ..][0..layer_desc_bytes];
        const l_idx = readU32(desc, 0);
        const l_heads = readU32(desc, 4);
        const l_dim = readU32(desc, 8);
        const l_budget = readU32(desc, 12);
        const l_ratio = readU32(desc, 16);
        const l_crc = readU32(desc, 20);
        const idx_len = readU64(desc, 24);
        const pool_len = readU64(desc, 32);

        if (i > 0 and l_idx <= expected_layers[i - 1].layer_index) return error.UnsortedLayerIndex;
        if (l_idx != want.layer_index or l_heads != want.index_heads or l_dim != want.index_dim or
            l_budget != want.index_budget or l_ratio != want.index_ratio)
        {
            return error.LayerGeometryMismatch;
        }
        const want_idx = try want.expectedIndexBytes(token_pos);
        const want_pool = if ((flags & flag_has_pooled) != 0) try want.expectedPooledBytes(token_pos) else 0;
        if (idx_len != want_idx or pool_len != want_pool) return error.LengthMismatch;

        const layer_total = std.math.add(u64, idx_len, pool_len) catch return error.DimensionOverflow;
        const next_off = std.math.add(u64, pay_off, layer_total) catch return error.DimensionOverflow;
        if (next_off > pay_end) return error.TruncatedImage;

        const slice_start: usize = @intCast(pay_off);
        const slice_end: usize = @intCast(next_off);
        if (crc32(image[slice_start..slice_end]) != l_crc) return error.LayerCrcMismatch;
        pay_off = next_off;
    }
    if (pay_off != pay_end) return error.LengthMismatch;

    return .{
        .base_slice = base_slice,
        .flags = flags,
        .chunk_size = chunk_size,
        .desc_start = desc_start,
        .payload_start = payload_start,
        .layer_count = expected_layers.len,
    };
}

/// Decodes an SSD prompt image; default-off preserves legacy images verbatim, opt-in fails closed on any defect.
pub fn decodeImage(
    a: std.mem.Allocator,
    enabled: bool,
    image: []const u8,
    expected: Identity,
    expected_layers: []const LayerSpec,
) Error!Restored {
    if (!enabled) {
        return .{
            .base_image = a.dupe(u8, image) catch return error.OutOfMemory,
            .layers = &.{},
            .flags = 0,
            .chunk_size = expected.chunk_size,
            .sparse_present = false,
        };
    }
    const view = try verifySection(image, expected, expected_layers);
    const base_copy = a.dupe(u8, view.base_slice) catch return error.OutOfMemory;
    errdefer a.free(base_copy);

    const out_layers = a.alloc(OwnedLayer, view.layer_count) catch return error.OutOfMemory;
    var made: usize = 0;
    errdefer {
        for (out_layers[0..made]) |l| {
            a.free(l.index_bytes);
            a.free(l.pooled_bytes);
        }
        a.free(out_layers);
    }

    var pay_off = view.payload_start;
    for (expected_layers, 0..) |spec, i| {
        const desc = image[view.desc_start + i * layer_desc_bytes ..][0..layer_desc_bytes];
        const idx_len: usize = @intCast(readU64(desc, 24));
        const pool_len: usize = @intCast(readU64(desc, 32));
        const idx_copy = a.dupe(u8, image[pay_off..][0..idx_len]) catch return error.OutOfMemory;
        errdefer a.free(idx_copy);
        pay_off += idx_len;
        const pool_copy = a.dupe(u8, image[pay_off..][0..pool_len]) catch return error.OutOfMemory;
        pay_off += pool_len;
        out_layers[i] = .{ .spec = spec, .index_bytes = idx_copy, .pooled_bytes = pool_copy };
        made += 1;
    }

    return .{
        .base_image = base_copy,
        .layers = out_layers,
        .flags = view.flags,
        .chunk_size = view.chunk_size,
        .sparse_present = true,
    };
}

/// Atomically restores into caller buffers; verifies every tag and checksum before touching any destination byte.
pub fn restoreInto(
    enabled: bool,
    image: []const u8,
    expected: Identity,
    expected_layers: []const LayerSpec,
    dest_base: []u8,
    dest_index: []const []u8,
    dest_pooled: []const []u8,
) Error!bool {
    if (!enabled) {
        if (dest_base.len != image.len) return error.LengthMismatch;
        @memcpy(dest_base, image);
        return false;
    }
    const view = try verifySection(image, expected, expected_layers);
    if (dest_base.len != view.base_slice.len) return error.LengthMismatch;
    if (dest_index.len != view.layer_count or dest_pooled.len != view.layer_count) return error.LayerCountMismatch;

    for (0..view.layer_count) |i| {
        const desc = image[view.desc_start + i * layer_desc_bytes ..][0..layer_desc_bytes];
        const idx_len: usize = @intCast(readU64(desc, 24));
        const pool_len: usize = @intCast(readU64(desc, 32));
        if (dest_index[i].len != idx_len or dest_pooled[i].len != pool_len) return error.LengthMismatch;
    }

    // All integrity, tag, geometry, and destination-length checks passed: copy atomically.
    @memcpy(dest_base, view.base_slice);
    var pay_off = view.payload_start;
    for (0..view.layer_count) |i| {
        const desc = image[view.desc_start + i * layer_desc_bytes ..][0..layer_desc_bytes];
        const idx_len: usize = @intCast(readU64(desc, 24));
        const pool_len: usize = @intCast(readU64(desc, 32));
        @memcpy(dest_index[i], image[pay_off..][0..idx_len]);
        pay_off += idx_len;
        @memcpy(dest_pooled[i], image[pay_off..][0..pool_len]);
        pay_off += pool_len;
    }
    return true;
}

/// Fail-closed wrapper returning cold_recompute with the exact refusal reason instead of partial state.
pub fn restoreOrCold(
    a: std.mem.Allocator,
    enabled: bool,
    image: []const u8,
    expected: Identity,
    expected_layers: []const LayerSpec,
) RestoreOutcome {
    const r = decodeImage(a, enabled, image, expected, expected_layers) catch |err| {
        return .{ .cold_recompute = err };
    };
    return .{ .restored = r };
}

pub const ChunkedAccumulator = @import("ssd_sparse_accum.zig").ChunkedAccumulator;
