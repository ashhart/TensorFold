//! Canonical `.tfsnap` v1 lossless agent hibernation container using bit-exact `kv_compress_lossless` frames.
const std = @import("std");
const codec = @import("codec.zig");
const Allocator = std.mem.Allocator;
const Sha256 = std.crypto.hash.sha2.Sha256;

pub const magic: [4]u8 = "TFSN".*;
pub const version: u16 = 1;
pub const header_bytes: usize = 256;
pub const max_snapshot_bytes: usize = 512 * 1024 * 1024;
pub const max_tokens: usize = 1_048_576;
pub const max_tool_json_bytes: usize = 4 * 1024 * 1024;
pub const max_pages: usize = codec.max_pages;

pub const flag_has_recurrent: u16 = 1 << 0;
pub const flag_has_tool_state: u16 = 1 << 1;
pub const flag_has_sampling: u16 = 1 << 2;
pub const flag_has_logits: u16 = 1 << 3;

pub const KvLayout = codec.KvLayout;
pub const ModeCounts = codec.ModeCounts;

pub const BackendKind = enum(u8) {
    cpu_gguf_f32 = 0,
    cpu_qwen35_bf16_ssm = 1,
    metal_bf16 = 2,
    cuda_bf16 = 3,
};

pub const SamplingState = struct {
    enabled: bool = false,
    seed: u64 = 0,
    temperature: f64 = 0.0,
    top_k: u32 = 0,
    top_p: f64 = 1.0,
    min_p: f64 = 0.0,
    rng_step: u64 = 0,
};

pub const SessionState = struct {
    backend: BackendKind = .cpu_gguf_f32,
    kv_layout: KvLayout = .f32_split16,
    model_digest: [32]u8,
    contract_digest: [32]u8,
    parent_state_sha256: [32]u8 = @splat(0),
    branch_id: u32 = 0,
    layers: u32,
    kv_heads: u32,
    head_dim: u32,
    seq_len: u32,
    prompt_len: u32,
    vocab_size: u32,
    sampling: SamplingState = .{},
    tokens: []const u32,
    tool_state_json: []const u8 = "",
    recurrent_bytes: []const u8 = "",
    kv_bytes: []const u8,
    logits_bytes: []const u8 = "",
};

pub const Header = struct {
    version: u16 = version,
    flags: u16 = 0,
    backend: BackendKind,
    kv_layout: KvLayout,
    branch_id: u32,
    layers: u32,
    kv_heads: u32,
    head_dim: u32,
    seq_len: u32,
    prompt_len: u32,
    vocab_size: u32,
    token_count: u32,
    tool_json_len: u32,
    recurrent_raw_len: u32,
    kv_raw_len: u64,
    logits_raw_len: u32,
    kv_page_count: u32,
    logits_page_count: u32,
    recurrent_page_count: u32,
    uncompressed_bytes: u64,
    total_file_bytes: u64,
    sampling: SamplingState,
    model_digest: [32]u8,
    contract_digest: [32]u8,
    parent_state_sha256: [32]u8,
    state_sha256: [32]u8,
};

pub const FreezeResult = struct {
    gpa: Allocator,
    bytes: []u8,
    state_sha256: [32]u8,
    file_sha256: [32]u8,
    uncompressed_bytes: u64,
    compressed_bytes: u64,
    kv_pages: u32,
    logits_pages: u32,
    recurrent_pages: u32,
    mode_counts: ModeCounts,

    pub fn deinit(self: *FreezeResult) void {
        self.gpa.free(self.bytes);
        self.* = undefined;
    }
};

pub const ThawedSession = struct {
    gpa: Allocator,
    header: Header,
    file_sha256: [32]u8,
    tokens: []u32,
    tool_state_json: []u8,
    recurrent_bytes: []u8,
    kv_bytes: []u8,
    logits_bytes: []u8,

    pub fn deinit(self: *ThawedSession) void {
        self.gpa.free(self.logits_bytes);
        self.gpa.free(self.kv_bytes);
        self.gpa.free(self.recurrent_bytes);
        self.gpa.free(self.tool_state_json);
        self.gpa.free(self.tokens);
        self.* = undefined;
    }

    pub fn view(self: *const ThawedSession) SessionState {
        return .{
            .backend = self.header.backend,
            .kv_layout = self.header.kv_layout,
            .model_digest = self.header.model_digest,
            .contract_digest = self.header.contract_digest,
            .parent_state_sha256 = self.header.parent_state_sha256,
            .branch_id = self.header.branch_id,
            .layers = self.header.layers,
            .kv_heads = self.header.kv_heads,
            .head_dim = self.header.head_dim,
            .seq_len = self.header.seq_len,
            .prompt_len = self.header.prompt_len,
            .vocab_size = self.header.vocab_size,
            .sampling = self.header.sampling,
            .tokens = self.tokens,
            .tool_state_json = self.tool_state_json,
            .recurrent_bytes = self.recurrent_bytes,
            .kv_bytes = self.kv_bytes,
            .logits_bytes = self.logits_bytes,
        };
    }
};

pub const Error = codec.CodecError || error{
    InvalidSnapshotMagic,
    UnsupportedSnapshotVersion,
    TrailingSnapshotBytes,
    InvalidLogitsBytes,
    InvalidTokenCount,
    SnapshotChecksumMismatch,
    StateDigestMismatch,
    ModelDigestMismatch,
    ContractDigestMismatch,
    SnapshotTooLarge,
};

/// Canonical SHA-256 over every logical field and tensor byte of an uncompressed session state.
pub fn computeStateSha256(s: SessionState) [32]u8 {
    var h = Sha256.init(.{});
    h.update("tensorfold-tfsnap-state-v1\n");
    h.update(&s.model_digest);
    h.update(&s.contract_digest);
    h.update(&s.parent_state_sha256);
    var meta: [64]u8 = @splat(0);
    meta[0] = @backingInt(s.backend);
    meta[1] = @backingInt(s.kv_layout);
    meta[2] = @intFromBool(s.sampling.enabled);
    std.mem.writeInt(u32, meta[4..8], s.branch_id, .little);
    std.mem.writeInt(u32, meta[8..12], s.layers, .little);
    std.mem.writeInt(u32, meta[12..16], s.kv_heads, .little);
    std.mem.writeInt(u32, meta[16..20], s.head_dim, .little);
    std.mem.writeInt(u32, meta[20..24], s.seq_len, .little);
    std.mem.writeInt(u32, meta[24..28], s.prompt_len, .little);
    std.mem.writeInt(u32, meta[28..32], s.vocab_size, .little);
    std.mem.writeInt(u64, meta[32..40], s.sampling.seed, .little);
    std.mem.writeInt(u64, meta[40..48], @bitCast(s.sampling.temperature), .little);
    std.mem.writeInt(u32, meta[48..52], s.sampling.top_k, .little);
    std.mem.writeInt(u64, meta[52..60], @bitCast(s.sampling.top_p), .little);
    h.update(&meta);
    var extra: [24]u8 = undefined;
    std.mem.writeInt(u64, extra[0..8], @bitCast(s.sampling.min_p), .little);
    std.mem.writeInt(u64, extra[8..16], s.sampling.rng_step, .little);
    std.mem.writeInt(u64, extra[16..24], s.tokens.len, .little);
    h.update(&extra);
    var tok_buf: [4]u8 = undefined;
    for (s.tokens) |tok| {
        std.mem.writeInt(u32, &tok_buf, tok, .little);
        h.update(&tok_buf);
    }
    var lens: [32]u8 = undefined;
    std.mem.writeInt(u64, lens[0..8], s.tool_state_json.len, .little);
    std.mem.writeInt(u64, lens[8..16], s.recurrent_bytes.len, .little);
    std.mem.writeInt(u64, lens[16..24], s.kv_bytes.len, .little);
    std.mem.writeInt(u64, lens[24..32], s.logits_bytes.len, .little);
    h.update(&lens);
    h.update(s.tool_state_json);
    h.update(s.recurrent_bytes);
    h.update(s.kv_bytes);
    h.update(s.logits_bytes);
    var digest: [32]u8 = undefined;
    h.final(&digest);
    return digest;
}

fn writeHeader(dst: *[header_bytes]u8, h: Header) void {
    @memset(dst, 0);
    dst[0..4].* = magic;
    std.mem.writeInt(u16, dst[4..6], h.version, .little);
    std.mem.writeInt(u16, dst[6..8], h.flags, .little);
    dst[8] = @backingInt(h.backend);
    dst[9] = @backingInt(h.kv_layout);
    dst[10] = @intFromBool(h.sampling.enabled);
    std.mem.writeInt(u32, dst[12..16], h.branch_id, .little);
    std.mem.writeInt(u32, dst[16..20], h.layers, .little);
    std.mem.writeInt(u32, dst[20..24], h.kv_heads, .little);
    std.mem.writeInt(u32, dst[24..28], h.head_dim, .little);
    std.mem.writeInt(u32, dst[28..32], h.seq_len, .little);
    std.mem.writeInt(u32, dst[32..36], h.prompt_len, .little);
    std.mem.writeInt(u32, dst[36..40], h.vocab_size, .little);
    std.mem.writeInt(u32, dst[40..44], h.token_count, .little);
    std.mem.writeInt(u32, dst[44..48], h.tool_json_len, .little);
    std.mem.writeInt(u32, dst[48..52], h.recurrent_raw_len, .little);
    std.mem.writeInt(u32, dst[52..56], h.logits_raw_len, .little);
    std.mem.writeInt(u64, dst[56..64], h.kv_raw_len, .little);
    std.mem.writeInt(u32, dst[64..68], h.kv_page_count, .little);
    std.mem.writeInt(u32, dst[68..72], h.logits_page_count, .little);
    std.mem.writeInt(u32, dst[72..76], h.recurrent_page_count, .little);
    std.mem.writeInt(u32, dst[76..80], h.sampling.top_k, .little);
    std.mem.writeInt(u64, dst[80..88], h.sampling.seed, .little);
    std.mem.writeInt(u64, dst[88..96], @bitCast(h.sampling.temperature), .little);
    std.mem.writeInt(u64, dst[96..104], @bitCast(h.sampling.top_p), .little);
    std.mem.writeInt(u64, dst[104..112], @bitCast(h.sampling.min_p), .little);
    std.mem.writeInt(u64, dst[112..120], h.sampling.rng_step, .little);
    std.mem.writeInt(u64, dst[120..128], h.uncompressed_bytes, .little);
    dst[128..160].* = h.model_digest;
    dst[160..192].* = h.contract_digest;
    dst[192..224].* = h.parent_state_sha256;
    dst[224..256].* = h.state_sha256;
}

/// Reads and validates the 256-byte header and full file SHA-256 trailer without decompressing pages.
pub fn inspect(bytes: []const u8) Error!struct { header: Header, file_sha256: [32]u8 } {
    if (bytes.len < header_bytes + 32) return error.TruncatedSnapshot;
    if (bytes.len > max_snapshot_bytes) return error.SnapshotTooLarge;
    if (!std.mem.eql(u8, bytes[0..4], &magic)) return error.InvalidSnapshotMagic;
    const ver = std.mem.readInt(u16, bytes[4..6], .little);
    if (ver != version) return error.UnsupportedSnapshotVersion;
    const body = bytes[0 .. bytes.len - 32];
    const trailer = bytes[bytes.len - 32 ..][0..32];
    var computed_file_sha: [32]u8 = undefined;
    Sha256.hash(body, &computed_file_sha, .{});
    if (!std.mem.eql(u8, &computed_file_sha, trailer)) return error.SnapshotChecksumMismatch;

    const backend = std.enums.fromInt(BackendKind, bytes[8]) orelse return error.InvalidSnapshotHeader;
    const kv_layout = std.enums.fromInt(KvLayout, bytes[9]) orelse return error.InvalidSnapshotHeader;
    if (bytes[10] > 1 or bytes[11] != 0) return error.InvalidSnapshotHeader;

    const hdr: Header = .{
        .version = ver,
        .flags = std.mem.readInt(u16, bytes[6..8], .little),
        .backend = backend,
        .kv_layout = kv_layout,
        .branch_id = std.mem.readInt(u32, bytes[12..16], .little),
        .layers = std.mem.readInt(u32, bytes[16..20], .little),
        .kv_heads = std.mem.readInt(u32, bytes[20..24], .little),
        .head_dim = std.mem.readInt(u32, bytes[24..28], .little),
        .seq_len = std.mem.readInt(u32, bytes[28..32], .little),
        .prompt_len = std.mem.readInt(u32, bytes[32..36], .little),
        .vocab_size = std.mem.readInt(u32, bytes[36..40], .little),
        .token_count = std.mem.readInt(u32, bytes[40..44], .little),
        .tool_json_len = std.mem.readInt(u32, bytes[44..48], .little),
        .recurrent_raw_len = std.mem.readInt(u32, bytes[48..52], .little),
        .logits_raw_len = std.mem.readInt(u32, bytes[52..56], .little),
        .kv_raw_len = std.mem.readInt(u64, bytes[56..64], .little),
        .kv_page_count = std.mem.readInt(u32, bytes[64..68], .little),
        .logits_page_count = std.mem.readInt(u32, bytes[68..72], .little),
        .recurrent_page_count = std.mem.readInt(u32, bytes[72..76], .little),
        .uncompressed_bytes = std.mem.readInt(u64, bytes[120..128], .little),
        .total_file_bytes = bytes.len,
        .sampling = .{
            .enabled = bytes[10] == 1,
            .top_k = std.mem.readInt(u32, bytes[76..80], .little),
            .seed = std.mem.readInt(u64, bytes[80..88], .little),
            .temperature = @bitCast(std.mem.readInt(u64, bytes[88..96], .little)),
            .top_p = @bitCast(std.mem.readInt(u64, bytes[96..104], .little)),
            .min_p = @bitCast(std.mem.readInt(u64, bytes[104..112], .little)),
            .rng_step = std.mem.readInt(u64, bytes[112..120], .little),
        },
        .model_digest = bytes[128..160].*,
        .contract_digest = bytes[160..192].*,
        .parent_state_sha256 = bytes[192..224].*,
        .state_sha256 = bytes[224..256].*,
    };
    if (hdr.token_count > max_tokens or hdr.tool_json_len > max_tool_json_bytes) return error.InvalidSnapshotHeader;
    return .{ .header = hdr, .file_sha256 = computed_file_sha };
}

pub const Prefix = struct {
    gpa: Allocator,
    header: Header,
    file_sha256: [32]u8,
    tokens: []u32,
    tool_state_json: []u8,

    pub fn deinit(self: *Prefix) void {
        self.gpa.free(self.tool_state_json);
        self.gpa.free(self.tokens);
        self.* = undefined;
    }
};

/// Reads the header, token ids and tool state without decoding KV pages; recompute uses it when thaw is refused.
pub fn readPrefix(gpa: Allocator, bytes: []const u8) Error!Prefix {
    const info = try inspect(bytes);
    const hdr = info.header;
    const payload = bytes[0 .. bytes.len - 32];
    const tok_bytes = @as(usize, hdr.token_count) * 4;
    if (tok_bytes > payload.len - header_bytes) return error.TruncatedSnapshot;
    const tokens = try gpa.alloc(u32, hdr.token_count);
    errdefer gpa.free(tokens);
    for (tokens, 0..) |*tag, i| tag.* = std.mem.readInt(u32, payload[header_bytes + i * 4 ..][0..4], .little);
    const tool_at = header_bytes + tok_bytes;
    if (hdr.tool_json_len > payload.len - tool_at) return error.TruncatedSnapshot;
    const tool = try gpa.dupe(u8, payload[tool_at .. tool_at + hdr.tool_json_len]);
    return .{ .gpa = gpa, .header = hdr, .file_sha256 = info.file_sha256, .tokens = tokens, .tool_state_json = tool };
}

/// Freezes a complete session state into a lossless, SHA-256-sealed `.tfsnap` v1 byte stream.
pub fn freeze(gpa: Allocator, s: SessionState) Error!FreezeResult {
    if (s.tokens.len > max_tokens) return error.InvalidTokenCount;
    if (s.tool_state_json.len > max_tool_json_bytes) return error.InvalidSnapshotHeader;
    const kv_stride = codec.elemBytes(s.kv_layout);
    const expected_kv: u64 = @as(u64, s.layers) * 2 * @as(u64, s.seq_len) * @as(u64, s.kv_heads) * @as(u64, s.head_dim) * kv_stride;
    if (s.kv_bytes.len != expected_kv) return error.InvalidKvBytes;
    if (s.logits_bytes.len > 0 and s.logits_bytes.len != @as(u64, s.vocab_size) * kv_stride) return error.InvalidLogitsBytes;

    const state_sha = computeStateSha256(s);
    const uncompressed: u64 = s.kv_bytes.len + s.logits_bytes.len + s.recurrent_bytes.len + s.tool_state_json.len + s.tokens.len * 4;

    var buf: std.ArrayList(u8) = .empty;
    errdefer buf.deinit(gpa);
    try buf.resize(gpa, header_bytes);

    var tok_buf: [4]u8 = undefined;
    for (s.tokens) |tok| {
        std.mem.writeInt(u32, &tok_buf, tok, .little);
        try buf.appendSlice(gpa, &tok_buf);
    }
    try buf.appendSlice(gpa, s.tool_state_json);

    var counts: ModeCounts = .{};
    const kv_pages = try codec.appendSection(gpa, &buf, s.kv_bytes, s.kv_layout, 1, &counts);
    const logits_pages = try codec.appendSection(gpa, &buf, s.logits_bytes, s.kv_layout, 2, &counts);
    const rec_layout: KvLayout = if (s.recurrent_bytes.len % 4 == 0) .f32_split16 else .bf16;
    const rec_pages = if (s.recurrent_bytes.len > 0 and s.recurrent_bytes.len % 2 == 0)
        try codec.appendSection(gpa, &buf, s.recurrent_bytes, rec_layout, 3, &counts)
    else blk: {
        try buf.appendSlice(gpa, s.recurrent_bytes);
        break :blk @as(u32, 0);
    };

    var flags: u16 = 0;
    if (s.recurrent_bytes.len > 0) flags |= flag_has_recurrent;
    if (s.tool_state_json.len > 0) flags |= flag_has_tool_state;
    if (s.sampling.enabled) flags |= flag_has_sampling;
    if (s.logits_bytes.len > 0) flags |= flag_has_logits;

    const hdr: Header = .{
        .flags = flags,
        .backend = s.backend,
        .kv_layout = s.kv_layout,
        .branch_id = s.branch_id,
        .layers = s.layers,
        .kv_heads = s.kv_heads,
        .head_dim = s.head_dim,
        .seq_len = s.seq_len,
        .prompt_len = s.prompt_len,
        .vocab_size = s.vocab_size,
        .token_count = @intCast(s.tokens.len),
        .tool_json_len = @intCast(s.tool_state_json.len),
        .recurrent_raw_len = @intCast(s.recurrent_bytes.len),
        .kv_raw_len = s.kv_bytes.len,
        .logits_raw_len = @intCast(s.logits_bytes.len),
        .kv_page_count = kv_pages,
        .logits_page_count = logits_pages,
        .recurrent_page_count = rec_pages,
        .uncompressed_bytes = uncompressed,
        .total_file_bytes = buf.items.len + 32,
        .sampling = s.sampling,
        .model_digest = s.model_digest,
        .contract_digest = s.contract_digest,
        .parent_state_sha256 = s.parent_state_sha256,
        .state_sha256 = state_sha,
    };
    writeHeader(buf.items[0..header_bytes], hdr);

    var file_sha: [32]u8 = undefined;
    Sha256.hash(buf.items, &file_sha, .{});
    try buf.appendSlice(gpa, &file_sha);
    const owned = try buf.toOwnedSlice(gpa);

    return .{
        .gpa = gpa,
        .bytes = owned,
        .state_sha256 = state_sha,
        .file_sha256 = file_sha,
        .uncompressed_bytes = uncompressed,
        .compressed_bytes = owned.len,
        .kv_pages = kv_pages,
        .logits_pages = logits_pages,
        .recurrent_pages = rec_pages,
        .mode_counts = counts,
    };
}

/// Thaws a `.tfsnap` v1 snapshot, verifying file SHA-256, model/contract digests, page frames and state hash.
pub fn thaw(
    gpa: Allocator,
    bytes: []const u8,
    expected_model: ?[32]u8,
    expected_contract: ?[32]u8,
) Error!ThawedSession {
    const info = try inspect(bytes);
    const hdr = info.header;
    if (expected_model) |want| if (!std.mem.eql(u8, &hdr.model_digest, &want)) return error.ModelDigestMismatch;
    if (expected_contract) |want| if (!std.mem.eql(u8, &hdr.contract_digest, &want)) return error.ContractDigestMismatch;

    const payload = bytes[0 .. bytes.len - 32];
    var cursor: usize = header_bytes;

    const tok_bytes = @as(usize, hdr.token_count) * 4;
    if (tok_bytes > payload.len - cursor) return error.TruncatedSnapshot;
    const tokens = try gpa.alloc(u32, hdr.token_count);
    errdefer gpa.free(tokens);
    for (tokens, 0..) |*t, i| t.* = std.mem.readInt(u32, payload[cursor + i * 4 ..][0..4], .little);
    cursor += tok_bytes;

    if (hdr.tool_json_len > payload.len - cursor) return error.TruncatedSnapshot;
    const tool_json = try gpa.dupe(u8, payload[cursor .. cursor + hdr.tool_json_len]);
    errdefer gpa.free(tool_json);
    cursor += hdr.tool_json_len;

    const kv_raw_len = std.math.cast(usize, hdr.kv_raw_len) orelse return error.InvalidSnapshotHeader;
    const kv_bytes = try codec.decodeSection(gpa, payload, &cursor, hdr.kv_page_count, kv_raw_len, hdr.kv_layout, 1);
    errdefer gpa.free(kv_bytes);

    const logits_bytes = try codec.decodeSection(gpa, payload, &cursor, hdr.logits_page_count, hdr.logits_raw_len, hdr.kv_layout, 2);
    errdefer gpa.free(logits_bytes);

    const rec_layout: KvLayout = if (hdr.recurrent_raw_len % 4 == 0) .f32_split16 else .bf16;
    const recurrent_bytes = if (hdr.recurrent_page_count > 0)
        try codec.decodeSection(gpa, payload, &cursor, hdr.recurrent_page_count, hdr.recurrent_raw_len, rec_layout, 3)
    else blk: {
        if (hdr.recurrent_raw_len > payload.len - cursor) return error.TruncatedSnapshot;
        const dup = try gpa.dupe(u8, payload[cursor .. cursor + hdr.recurrent_raw_len]);
        cursor += hdr.recurrent_raw_len;
        break :blk dup;
    };
    errdefer gpa.free(recurrent_bytes);

    if (cursor != payload.len) return error.TrailingSnapshotBytes;

    var out: ThawedSession = .{
        .gpa = gpa,
        .header = hdr,
        .file_sha256 = info.file_sha256,
        .tokens = tokens,
        .tool_state_json = tool_json,
        .recurrent_bytes = recurrent_bytes,
        .kv_bytes = kv_bytes,
        .logits_bytes = logits_bytes,
    };
    const recomputed = computeStateSha256(out.view());
    if (!std.mem.eql(u8, &recomputed, &hdr.state_sha256)) {
        return error.StateDigestMismatch;
    }
    return out;
}
