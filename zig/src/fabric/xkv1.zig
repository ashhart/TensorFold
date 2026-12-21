//! Lossless OECP-1 Level 2 (XKV1) wire codec with two-segment prefix dedup and CRC-32 chunk framing.
const std = @import("std");
const crc32 = @import("crc32.zig");
const Allocator = std.mem.Allocator;

pub const magic = [4]u8{ 'X', 'K', 'V', '1' };
pub const chunk_magic = [4]u8{ 'X', 'K', 'C', '1' };
pub const protocol_version: u16 = 1;
pub const header_bytes: usize = 128;
pub const chunk_header_bytes: usize = 32;
pub const max_chunk_count: u32 = 1_048_576;

pub const flag_crc32: u16 = 1 << 0;
pub const flag_two_segment: u16 = 1 << 1;
pub const flag_lossy_opt_in: u16 = 1 << 2;

/// Wire element types; lossy formats are refused by default unless explicitly opted in.
pub const Dtype = enum(u8) {
    f32 = 1,
    f16 = 2,
    bf16 = 3,
    f8e4m3 = 4,
    q8_0 = 5,

    pub fn isLossless(d: Dtype) bool {
        return switch (d) {
            .f32, .f16, .bf16 => true,
            .f8e4m3, .q8_0 => false,
        };
    }

    pub fn elemBytes(d: Dtype) u32 {
        return switch (d) {
            .f32 => 4,
            .f16, .bf16 => 2,
            .f8e4m3, .q8_0 => 1,
        };
    }

    pub fn wireName(d: Dtype) []const u8 {
        return @tagName(d);
    }
};

/// Active KV/recurrent state topology advertised in OECP-1 and enforced on XKV1 handoff.
pub const StateKind = enum(u8) {
    full_attn = 1,
    sliding_attn = 2,
    mla_latent = 3,
    gdn_recurrent = 4,

    pub fn wireName(k: StateKind) []const u8 {
        return @tagName(k);
    }
};

/// Chunk tensor role inside an XKV1 stream.
pub const PartKind = enum(u8) {
    kv_keys = 1,
    kv_values = 2,
    mla_latent = 3,
    mla_rope_k = 4,
    gdn_recurrent = 5,
    gdn_conv_tail = 6,

    pub fn isTokenIndexed(p: PartKind) bool {
        return switch (p) {
            .kv_keys, .kv_values, .mla_latent, .mla_rope_k => true,
            .gdn_recurrent, .gdn_conv_tail => false,
        };
    }

    pub fn allowedFor(p: PartKind, state: StateKind) bool {
        return switch (state) {
            .full_attn, .sliding_attn => p == .kv_keys or p == .kv_values,
            .mla_latent => p == .mla_latent or p == .mla_rope_k,
            .gdn_recurrent => p == .gdn_recurrent or p == .gdn_conv_tail or p == .kv_keys or p == .kv_values,
        };
    }
};

/// Positional encoding convention verified across producer and consumer.
pub const RopeStyle = enum(u8) {
    neox = 1,
    gptj = 2,
    mla_decoupled = 3,
    none = 4,

    pub fn wireName(r: RopeStyle) []const u8 {
        return @tagName(r);
    }
};

/// Logical tensor axis ordering verified across producer and consumer.
pub const HeadOrder = enum(u8) {
    canonical = 1,
    lhdt = 2,
    lhtd = 3,
    ltdh = 4,
    lthd = 5,

    pub fn wireName(h: HeadOrder) []const u8 {
        return @tagName(h);
    }
};

/// Fail-closed OECP-1 wire refusal codes.
pub const OecpError = enum(u16) {
    bad_magic = 1001,
    unsupported_version = 1002,
    truncated = 1003,
    crc_mismatch = 1004,
    lossy_dtype_rejected = 1005,
    unknown_dtype = 1006,
    unknown_state_kind = 1007,
    vocab_mismatch = 1008,
    rope_style_mismatch = 1009,
    head_order_mismatch = 1010,
    geometry_mismatch = 1011,
    prefix_hash_mismatch = 1012,
    invalid_segment = 1013,
    chunk_order = 1014,
    payload_size = 1015,
    unknown_part_kind = 1016,
    unknown_rope_style = 1017,
    unknown_head_order = 1018,
    part_kind_mismatch = 1019,

    pub fn code(e: OecpError) []const u8 {
        return switch (e) {
            .bad_magic => "OECP_ERR_BAD_MAGIC",
            .unsupported_version => "OECP_ERR_UNSUPPORTED_VERSION",
            .truncated => "OECP_ERR_TRUNCATED",
            .crc_mismatch => "OECP_ERR_CRC_MISMATCH",
            .lossy_dtype_rejected => "OECP_ERR_LOSSY_DTYPE_REJECTED",
            .unknown_dtype => "OECP_ERR_UNKNOWN_DTYPE",
            .unknown_state_kind => "OECP_ERR_UNKNOWN_STATE_KIND",
            .vocab_mismatch => "OECP_ERR_VOCAB_MISMATCH",
            .rope_style_mismatch => "OECP_ERR_ROPE_STYLE_MISMATCH",
            .head_order_mismatch => "OECP_ERR_HEAD_ORDER_MISMATCH",
            .geometry_mismatch => "OECP_ERR_GEOMETRY_MISMATCH",
            .prefix_hash_mismatch => "OECP_ERR_PREFIX_HASH_MISMATCH",
            .invalid_segment => "OECP_ERR_INVALID_SEGMENT",
            .chunk_order => "OECP_ERR_CHUNK_ORDER",
            .payload_size => "OECP_ERR_PAYLOAD_SIZE",
            .unknown_part_kind => "OECP_ERR_UNKNOWN_PART_KIND",
            .unknown_rope_style => "OECP_ERR_UNKNOWN_ROPE_STYLE",
            .unknown_head_order => "OECP_ERR_UNKNOWN_HEAD_ORDER",
            .part_kind_mismatch => "OECP_ERR_PART_KIND_MISMATCH",
        };
    }
};

/// Admission policy for XKV1 encode and decode; lossy dtypes stay refused by default.
pub const Policy = struct {
    allow_lossy: bool = false,
};

/// Receiver-side compatibility contract checked fail-closed before landing any chunk.
pub const Contract = struct {
    vocab_fingerprint: [32]u8,
    state_kind: StateKind,
    rope_style: RopeStyle,
    head_order: HeadOrder,
    num_layers: u32,
    kv_heads: u32,
    head_dim: u32,
    latent_dim: u32 = 0,
    expected_prefix_hash: ?[32]u8 = null,
};

/// Fixed 128-byte little-endian stream envelope metadata.
pub const Header = struct {
    version: u16 = protocol_version,
    flags: u16 = flag_crc32,
    dtype: Dtype,
    state_kind: StateKind,
    rope_style: RopeStyle,
    head_order: HeadOrder,
    num_layers: u32,
    kv_heads: u32,
    head_dim: u32,
    total_tokens: u32,
    tail_offset_tokens: u32 = 0,
    chunk_count: u32 = 0,
    latent_dim: u32 = 0,
    vocab_fingerprint: [32]u8,
    prefix_hash: [32]u8 = @splat(0),
    total_payload_bytes: u64 = 0,

    pub fn tailTokens(h: Header) u32 {
        return h.total_tokens -| h.tail_offset_tokens;
    }

    pub fn isTwoSegment(h: Header) bool {
        return h.tail_offset_tokens > 0 or (h.flags & flag_two_segment) != 0;
    }
};

/// One logical tensor chunk to frame inside an XKV1 stream.
pub const Chunk = struct {
    layer_index: u32,
    part_kind: PartKind,
    dtype: Dtype,
    token_start: u32 = 0,
    token_count: u32 = 0,
    payload: []const u8,
};

pub const HeaderResult = union(enum) {
    ok: Header,
    err: OecpError,
};

pub const DecodedStream = struct {
    header: Header,
    chunks: []Chunk,

    pub fn deinit(self: *DecodedStream, a: Allocator) void {
        a.free(self.chunks);
        self.chunks = &.{};
    }
};

pub const DecodeResult = union(enum) {
    ok: DecodedStream,
    err: OecpError,
};

pub const EncodeResult = union(enum) {
    ok: []u8,
    err: OecpError,
};

/// Canonical SHA-256 prefix hash over little-endian token IDs for two-segment deduplication.
pub fn prefixHash(tokens: []const u32) [32]u8 {
    var hasher = std.crypto.hash.sha2.Sha256.init(.{});
    hasher.update("xkv1.prefix.v1\x00");
    var le: [4]u8 = undefined;
    for (tokens) |tok| {
        std.mem.writeInt(u32, &le, tok, .little);
        hasher.update(&le);
    }
    return hasher.finalResult();
}

/// Returns true iff all 32 bytes are zero.
pub fn isZeroHash(h: [32]u8) bool {
    return std.mem.allEqual(u8, &h, 0);
}

/// Validates dtype policy, geometry and two-segment invariants before packing or accepting a header.
pub fn validateHeader(h: Header, policy: Policy) ?OecpError {
    if (h.version != protocol_version) return .unsupported_version;
    if ((h.flags & flag_crc32) == 0) return .crc_mismatch;
    if (!h.dtype.isLossless() and !policy.allow_lossy) return .lossy_dtype_rejected;
    if (h.num_layers == 0 or h.head_dim == 0) return .geometry_mismatch;
    if (h.state_kind != .mla_latent and h.kv_heads == 0) return .geometry_mismatch;
    if (h.state_kind == .mla_latent and h.latent_dim == 0) return .geometry_mismatch;
    if (h.tail_offset_tokens > h.total_tokens) return .invalid_segment;
    if (h.isTwoSegment() and isZeroHash(h.prefix_hash)) return .invalid_segment;
    return null;
}

/// Checks a decoded header against the receiver's compatibility contract fail-closed.
pub fn checkContract(h: Header, contract: Contract) ?OecpError {
    if (!std.mem.eql(u8, &h.vocab_fingerprint, &contract.vocab_fingerprint)) return .vocab_mismatch;
    if (h.rope_style != contract.rope_style) return .rope_style_mismatch;
    if (h.head_order != contract.head_order) return .head_order_mismatch;
    if (h.state_kind != contract.state_kind or h.num_layers != contract.num_layers or
        h.kv_heads != contract.kv_heads or h.head_dim != contract.head_dim or
        h.latent_dim != contract.latent_dim)
    {
        return .geometry_mismatch;
    }
    if (contract.expected_prefix_hash) |want| {
        if (!std.mem.eql(u8, &h.prefix_hash, &want)) return .prefix_hash_mismatch;
    }
    return null;
}

/// Serializes `h` into its fixed 128-byte little-endian envelope with trailing CRC-32.
pub fn packHeader(h: Header) [header_bytes]u8 {
    var out: [header_bytes]u8 = @splat(0);
    @memcpy(out[0..4], &magic);
    std.mem.writeInt(u16, out[4..6], h.version, .little);
    std.mem.writeInt(u16, out[6..8], h.flags | flag_crc32, .little);
    out[8] = @backingInt(h.dtype);
    out[9] = @backingInt(h.state_kind);
    out[10] = @backingInt(h.rope_style);
    out[11] = @backingInt(h.head_order);
    std.mem.writeInt(u32, out[12..16], h.num_layers, .little);
    std.mem.writeInt(u32, out[16..20], h.kv_heads, .little);
    std.mem.writeInt(u32, out[20..24], h.head_dim, .little);
    std.mem.writeInt(u32, out[24..28], h.total_tokens, .little);
    std.mem.writeInt(u32, out[28..32], h.tail_offset_tokens, .little);
    std.mem.writeInt(u32, out[32..36], h.chunk_count, .little);
    std.mem.writeInt(u32, out[36..40], h.latent_dim, .little);
    @memcpy(out[40..72], &h.vocab_fingerprint);
    @memcpy(out[72..104], &h.prefix_hash);
    std.mem.writeInt(u64, out[104..112], h.total_payload_bytes, .little);
    const sum = crc32.hash(out[0..124]);
    std.mem.writeInt(u32, out[124..128], sum, .little);
    return out;
}

/// Parses and CRC-validates the 128-byte stream header under `policy`.
pub fn unpackHeader(raw: []const u8, policy: Policy) HeaderResult {
    if (raw.len < header_bytes) return .{ .err = .truncated };
    if (!std.mem.eql(u8, raw[0..4], &magic)) return .{ .err = .bad_magic };
    const version = std.mem.readInt(u16, raw[4..6], .little);
    if (version != protocol_version) return .{ .err = .unsupported_version };
    const stored_crc = std.mem.readInt(u32, raw[124..128], .little);
    if (stored_crc != crc32.hash(raw[0..124])) return .{ .err = .crc_mismatch };
    const dtype = std.enums.fromInt(Dtype, raw[8]) orelse return .{ .err = .unknown_dtype };
    const state_kind = std.enums.fromInt(StateKind, raw[9]) orelse return .{ .err = .unknown_state_kind };
    const rope_style = std.enums.fromInt(RopeStyle, raw[10]) orelse return .{ .err = .unknown_rope_style };
    const head_order = std.enums.fromInt(HeadOrder, raw[11]) orelse return .{ .err = .unknown_head_order };
    const h: Header = .{
        .version = version,
        .flags = std.mem.readInt(u16, raw[6..8], .little),
        .dtype = dtype,
        .state_kind = state_kind,
        .rope_style = rope_style,
        .head_order = head_order,
        .num_layers = std.mem.readInt(u32, raw[12..16], .little),
        .kv_heads = std.mem.readInt(u32, raw[16..20], .little),
        .head_dim = std.mem.readInt(u32, raw[20..24], .little),
        .total_tokens = std.mem.readInt(u32, raw[24..28], .little),
        .tail_offset_tokens = std.mem.readInt(u32, raw[28..32], .little),
        .chunk_count = std.mem.readInt(u32, raw[32..36], .little),
        .latent_dim = std.mem.readInt(u32, raw[36..40], .little),
        .vocab_fingerprint = raw[40..72].*,
        .prefix_hash = raw[72..104].*,
        .total_payload_bytes = std.mem.readInt(u64, raw[104..112], .little),
    };
    if (validateHeader(h, policy)) |e| return .{ .err = e };
    return .{ .ok = h };
}

fn chunkCrc(meta: *const [28]u8, payload: []const u8) u32 {
    var hasher = std.hash.Crc32.init();
    hasher.update(meta);
    hasher.update(payload);
    return hasher.final();
}

fn validateChunk(h: Header, chunk: Chunk, policy: Policy) ?OecpError {
    if (!chunk.dtype.isLossless() and !policy.allow_lossy) return .lossy_dtype_rejected;
    if (chunk.layer_index >= h.num_layers) return .geometry_mismatch;
    if (!chunk.part_kind.allowedFor(h.state_kind)) return .part_kind_mismatch;
    if (chunk.payload.len > std.math.maxInt(u32)) return .payload_size;
    if (chunk.part_kind.isTokenIndexed()) {
        if (chunk.token_start < h.tail_offset_tokens) return .invalid_segment;
        const end = std.math.add(u32, chunk.token_start, chunk.token_count) catch return .invalid_segment;
        if (end > h.total_tokens) return .invalid_segment;
    }
    return null;
}

/// Encodes a complete XKV1 stream (128B header + CRC-32 framed chunks) into a newly allocated buffer.
pub fn encodeStream(
    a: Allocator,
    base_header: Header,
    chunks: []const Chunk,
    policy: Policy,
) Allocator.Error!EncodeResult {
    var h = base_header;
    h.flags |= flag_crc32;
    if (h.tail_offset_tokens > 0) h.flags |= flag_two_segment;
    if (!h.dtype.isLossless()) h.flags |= flag_lossy_opt_in;
    if (chunks.len > max_chunk_count) return .{ .err = .payload_size };
    h.chunk_count = @intCast(chunks.len);
    var payload_total: u64 = 0;
    for (chunks) |c| {
        if (!c.dtype.isLossless()) h.flags |= flag_lossy_opt_in;
        if (validateChunk(h, c, policy)) |e| return .{ .err = e };
        payload_total = std.math.add(u64, payload_total, c.payload.len) catch return .{ .err = .payload_size };
    }
    h.total_payload_bytes = payload_total;
    if (validateHeader(h, policy)) |e| return .{ .err = e };
    const frames_meta = std.math.mul(u64, chunks.len, chunk_header_bytes) catch return .{ .err = .payload_size };
    const total_u64 = std.math.add(u64, header_bytes + frames_meta, payload_total) catch {
        return .{ .err = .payload_size };
    };
    const total: usize = std.math.cast(usize, total_u64) orelse return .{ .err = .payload_size };
    const out = try a.alloc(u8, total);
    const packed_hdr = packHeader(h);
    @memcpy(out[0..header_bytes], &packed_hdr);
    var pos: usize = header_bytes;
    for (chunks, 0..) |c, idx| {
        var meta: [28]u8 = undefined;
        @memcpy(meta[0..4], &chunk_magic);
        std.mem.writeInt(u32, meta[4..8], @intCast(idx), .little);
        std.mem.writeInt(u32, meta[8..12], c.layer_index, .little);
        meta[12] = @backingInt(c.part_kind);
        meta[13] = @backingInt(c.dtype);
        std.mem.writeInt(u16, meta[14..16], 0, .little);
        std.mem.writeInt(u32, meta[16..20], c.token_start, .little);
        std.mem.writeInt(u32, meta[20..24], c.token_count, .little);
        std.mem.writeInt(u32, meta[24..28], @intCast(c.payload.len), .little);
        const crc = chunkCrc(&meta, c.payload);
        @memcpy(out[pos..][0..28], &meta);
        std.mem.writeInt(u32, out[pos + 28 ..][0..4], crc, .little);
        pos += chunk_header_bytes;
        @memcpy(out[pos..][0..c.payload.len], c.payload);
        pos += c.payload.len;
    }
    std.debug.assert(pos == out.len);
    return .{ .ok = out };
}

/// Decodes and validates a framed XKV1 stream zero-copy against `contract` and `policy`.
pub fn decodeStream(a: Allocator, bytes: []const u8, contract: ?Contract, policy: Policy) Allocator.Error!DecodeResult {
    const h = switch (unpackHeader(bytes, policy)) {
        .ok => |hdr| hdr,
        .err => |e| return .{ .err = e },
    };
    if (contract) |c| if (checkContract(h, c)) |e| return .{ .err = e };
    const remaining: u64 = bytes.len - header_bytes;
    const max_fitting: u64 = remaining / chunk_header_bytes;
    if (h.chunk_count > max_fitting) return .{ .err = .truncated };
    if (h.chunk_count > max_chunk_count) return .{ .err = .payload_size };
    const min_frames_bytes = std.math.mul(u64, h.chunk_count, chunk_header_bytes) catch {
        return .{ .err = .payload_size };
    };
    const declared_total = std.math.add(u64, min_frames_bytes, h.total_payload_bytes) catch {
        return .{ .err = .payload_size };
    };
    if (declared_total > remaining) return .{ .err = .truncated };
    if (declared_total < remaining) return .{ .err = .payload_size };
    const chunks = try a.alloc(Chunk, h.chunk_count);
    errdefer a.free(chunks);
    var pos: usize = header_bytes;
    var payload_seen: u64 = 0;
    for (chunks, 0..) |*slot, expected_idx| {
        if (bytes.len - pos < chunk_header_bytes) {
            a.free(chunks);
            return .{ .err = .truncated };
        }
        const meta: *const [28]u8 = bytes[pos..][0..28];
        if (!std.mem.eql(u8, meta[0..4], &chunk_magic)) {
            a.free(chunks);
            return .{ .err = .bad_magic };
        }
        const idx = std.mem.readInt(u32, meta[4..8], .little);
        if (idx != expected_idx) {
            a.free(chunks);
            return .{ .err = .chunk_order };
        }
        const part_kind = std.enums.fromInt(PartKind, meta[12]) orelse {
            a.free(chunks);
            return .{ .err = .unknown_part_kind };
        };
        const dtype = std.enums.fromInt(Dtype, meta[13]) orelse {
            a.free(chunks);
            return .{ .err = .unknown_dtype };
        };
        const payload_len = std.mem.readInt(u32, meta[24..28], .little);
        const stored_crc = std.mem.readInt(u32, bytes[pos + 28 ..][0..4], .little);
        pos += chunk_header_bytes;
        if (bytes.len - pos < payload_len) {
            a.free(chunks);
            return .{ .err = .truncated };
        }
        const payload = bytes[pos..][0..payload_len];
        if (stored_crc != chunkCrc(meta, payload)) {
            a.free(chunks);
            return .{ .err = .crc_mismatch };
        }
        const chunk: Chunk = .{
            .layer_index = std.mem.readInt(u32, meta[8..12], .little),
            .part_kind = part_kind,
            .dtype = dtype,
            .token_start = std.mem.readInt(u32, meta[16..20], .little),
            .token_count = std.mem.readInt(u32, meta[20..24], .little),
            .payload = payload,
        };
        if (validateChunk(h, chunk, policy)) |e| {
            a.free(chunks);
            return .{ .err = e };
        }
        slot.* = chunk;
        pos += payload_len;
        payload_seen += payload_len;
    }
    if (pos != bytes.len or payload_seen != h.total_payload_bytes) {
        a.free(chunks);
        return .{ .err = .payload_size };
    }
    return .{ .ok = .{ .header = h, .chunks = chunks } };
}
