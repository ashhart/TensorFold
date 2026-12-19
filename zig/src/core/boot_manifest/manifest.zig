//! Deterministic binary boot manifest ("TFBM") with strict path validation and SHA-256 integrity trailer.
const std = @import("std");
const Allocator = std.mem.Allocator;
const Sha256 = std.crypto.hash.sha2.Sha256;

pub const magic: [4]u8 = "TFBM".*;
pub const format_version: u32 = 1;
pub const header_bytes: usize = 80;
pub const trailer_bytes: usize = 32;
pub const max_shards: u32 = 4096;
pub const max_tensors: u32 = 1_048_576;
pub const max_path_bytes: u16 = 512;
pub const max_dims: u8 = 8;
pub const max_header_bytes: u64 = 64 * 1024 * 1024;

pub const Dtype = enum(u8) {
    f32 = 0,
    f16 = 1,
    bf16 = 2,
    f8_e4m3 = 3,
    f8_e5m2 = 4,
    i8 = 5,
    u8 = 6,
    i16 = 7,
    u16 = 8,
    i32 = 9,
    u32 = 10,
    i64 = 11,
    u64 = 12,
    f64 = 13,
    bool_ = 14,
};

pub const ShardRecord = struct {
    rel_path: []const u8,
    file_size: u64,
    header_len: u64,
    header_sha256: [32]u8,
    content_sha256: [32]u8,
    mtime_ns: i64,
};

pub const TensorRecord = struct {
    name_hash: u64,
    shard_idx: u32,
    dtype: Dtype,
    rank: u8,
    byte_offset: u64,
    byte_len: u64,
    shape_dims: [max_dims]u64 = @splat(0),
};

pub const Manifest = struct {
    format_version: u32 = format_version,
    config_sha256: [32]u8,
    tokenizer_sha256: [32]u8,
    shards: []const ShardRecord,
    tensors: []const TensorRecord,
};

pub const OwnedManifest = struct {
    manifest: Manifest,
    shards: []ShardRecord,
    tensors: []TensorRecord,
    path_blob: []u8,

    pub fn deinit(self: *OwnedManifest, a: Allocator) void {
        a.free(self.shards);
        a.free(self.tensors);
        a.free(self.path_blob);
        self.* = undefined;
    }
};

pub const Error = error{
    TruncatedManifest,
    TrailingManifestBytes,
    InvalidMagic,
    UnsupportedVersion,
    TrailerMismatch,
    TooManyShards,
    TooManyTensors,
    InvalidPath,
    UnsortedOrDuplicateShards,
    InvalidShardBounds,
    InvalidTensorShard,
    InvalidTensorDtype,
    InvalidTensorRank,
    InvalidTensorReserved,
    InvalidTensorShape,
    TensorOutOfBounds,
    SizeOverflow,
    OutputTooSmall,
};

/// Canonical 64-bit hash of a safetensors tensor name (SHA-256 low 8 bytes little-endian).
pub fn hashTensorName(name: []const u8) u64 {
    var digest: [32]u8 = undefined;
    Sha256.hash(name, &digest, .{});
    return std.mem.readInt(u64, digest[0..8], .little);
}

/// Strictly validates a relative shard or manifest path against traversal, absolute, and drive forms.
pub fn validateRelPath(path: []const u8) Error!void {
    if (path.len == 0 or path.len > max_path_bytes) return error.InvalidPath;
    if (path[0] == '/' or path[0] == '\\' or path[path.len - 1] == '/') return error.InvalidPath;
    if (path.len >= 2 and std.ascii.isAlphabetic(path[0]) and path[1] == ':') return error.InvalidPath;
    for (path) |c| {
        if (c == 0 or c == '\\' or c == ':' or c < 0x20 or c == 0x7f) return error.InvalidPath;
    }
    var it = std.mem.splitScalar(u8, path, '/');
    while (it.next()) |seg| {
        if (seg.len == 0) return error.InvalidPath;
        if (std.mem.eql(u8, seg, ".") or std.mem.eql(u8, seg, "..")) return error.InvalidPath;
    }
}

/// Validates all manifest invariants: version, sorted unique paths, shard headers, and tensor bounds.
pub fn validateManifest(m: Manifest) Error!void {
    if (m.format_version != format_version) return error.UnsupportedVersion;
    if (m.shards.len > max_shards) return error.TooManyShards;
    if (m.tensors.len > max_tensors) return error.TooManyTensors;

    for (m.shards, 0..) |shard, i| {
        try validateRelPath(shard.rel_path);
        if (i > 0 and std.mem.order(u8, m.shards[i - 1].rel_path, shard.rel_path) != .lt) {
            return error.UnsortedOrDuplicateShards;
        }
        if (shard.header_len > max_header_bytes) return error.InvalidShardBounds;
        const data_start = std.math.add(u64, 8, shard.header_len) catch return error.InvalidShardBounds;
        if (data_start > shard.file_size) return error.InvalidShardBounds;
    }

    for (m.tensors) |tensor| {
        if (tensor.shard_idx >= m.shards.len) return error.InvalidTensorShard;
        if (tensor.rank > max_dims) return error.InvalidTensorRank;
        for (tensor.rank..max_dims) |d| {
            if (tensor.shape_dims[d] != 0) return error.InvalidTensorShape;
        }
        const shard = m.shards[tensor.shard_idx];
        const data_start = 8 + shard.header_len;
        if (tensor.byte_offset < data_start) return error.TensorOutOfBounds;
        const end = std.math.add(u64, tensor.byte_offset, tensor.byte_len) catch return error.TensorOutOfBounds;
        if (end > shard.file_size) return error.TensorOutOfBounds;
    }
}

const shard_fixed_bytes: usize = 2 + 8 + 8 + 32 + 32 + 8;
const tensor_record_bytes: usize = 8 + 4 + 1 + 1 + 2 + 8 + 8 + (@as(usize, max_dims) * 8);

/// Computes the exact serialized size in bytes for a validated manifest.
pub fn encodedSize(m: Manifest) Error!usize {
    try validateManifest(m);
    var total: usize = header_bytes;
    for (m.shards) |shard| {
        total = std.math.add(usize, total, shard_fixed_bytes) catch return error.SizeOverflow;
        total = std.math.add(usize, total, shard.rel_path.len) catch return error.SizeOverflow;
    }
    const tensor_bytes = std.math.mul(usize, m.tensors.len, tensor_record_bytes) catch return error.SizeOverflow;
    total = std.math.add(usize, total, tensor_bytes) catch return error.SizeOverflow;
    return std.math.add(usize, total, trailer_bytes) catch return error.SizeOverflow;
}

/// Serializes `m` into `dst` with a trailing SHA-256 digest covering all preceding bytes.
pub fn encode(m: Manifest, dst: []u8) Error!usize {
    const need = try encodedSize(m);
    if (dst.len < need) return error.OutputTooSmall;

    var pos: usize = 0;
    @memcpy(dst[pos..][0..4], &magic);
    pos += 4;
    std.mem.writeInt(u32, dst[pos..][0..4], m.format_version, .little);
    pos += 4;
    @memcpy(dst[pos..][0..32], &m.config_sha256);
    pos += 32;
    @memcpy(dst[pos..][0..32], &m.tokenizer_sha256);
    pos += 32;
    std.mem.writeInt(u32, dst[pos..][0..4], @intCast(m.shards.len), .little);
    pos += 4;
    std.mem.writeInt(u32, dst[pos..][0..4], @intCast(m.tensors.len), .little);
    pos += 4;

    for (m.shards) |shard| {
        std.mem.writeInt(u16, dst[pos..][0..2], @intCast(shard.rel_path.len), .little);
        pos += 2;
        @memcpy(dst[pos..][0..shard.rel_path.len], shard.rel_path);
        pos += shard.rel_path.len;
        std.mem.writeInt(u64, dst[pos..][0..8], shard.file_size, .little);
        pos += 8;
        std.mem.writeInt(u64, dst[pos..][0..8], shard.header_len, .little);
        pos += 8;
        @memcpy(dst[pos..][0..32], &shard.header_sha256);
        pos += 32;
        @memcpy(dst[pos..][0..32], &shard.content_sha256);
        pos += 32;
        std.mem.writeInt(i64, dst[pos..][0..8], shard.mtime_ns, .little);
        pos += 8;
    }

    for (m.tensors) |tensor| {
        std.mem.writeInt(u64, dst[pos..][0..8], tensor.name_hash, .little);
        pos += 8;
        std.mem.writeInt(u32, dst[pos..][0..4], tensor.shard_idx, .little);
        pos += 4;
        dst[pos] = @backingInt(tensor.dtype);
        pos += 1;
        dst[pos] = tensor.rank;
        pos += 1;
        std.mem.writeInt(u16, dst[pos..][0..2], 0, .little);
        pos += 2;
        std.mem.writeInt(u64, dst[pos..][0..8], tensor.byte_offset, .little);
        pos += 8;
        std.mem.writeInt(u64, dst[pos..][0..8], tensor.byte_len, .little);
        pos += 8;
        for (tensor.shape_dims) |dim| {
            std.mem.writeInt(u64, dst[pos..][0..8], dim, .little);
            pos += 8;
        }
    }

    var trailer: [32]u8 = undefined;
    Sha256.hash(dst[0..pos], &trailer, .{});
    @memcpy(dst[pos..][0..32], &trailer);
    pos += 32;
    std.debug.assert(pos == need);
    return pos;
}

/// Allocates and returns a serialized manifest buffer owned by the caller.
pub fn encodeAlloc(a: Allocator, m: Manifest) (Error || Allocator.Error)![]u8 {
    const need = try encodedSize(m);
    const out = try a.alloc(u8, need);
    errdefer a.free(out);
    _ = try encode(m, out);
    return out;
}

fn parseDtype(raw: u8) Error!Dtype {
    if (raw <= @backingInt(Dtype.bool_)) return @fromBackingInt(@intCast(raw));
    return error.InvalidTensorDtype;
}

/// Verifies the SHA-256 trailer first, then decodes and validates the full binary manifest.
pub fn decodeAlloc(a: Allocator, bytes: []const u8) (Error || Allocator.Error)!OwnedManifest {
    if (bytes.len < header_bytes + trailer_bytes) return error.TruncatedManifest;
    const body_len = bytes.len - trailer_bytes;
    const body = bytes[0..body_len];
    const stored_trailer = bytes[body_len..];

    var actual_trailer: [32]u8 = undefined;
    Sha256.hash(body, &actual_trailer, .{});
    if (!std.mem.eql(u8, &actual_trailer, stored_trailer)) return error.TrailerMismatch;

    if (!std.mem.eql(u8, body[0..4], &magic)) return error.InvalidMagic;
    const ver = std.mem.readInt(u32, body[4..8], .little);
    if (ver != format_version) return error.UnsupportedVersion;

    var config_sha256: [32]u8 = undefined;
    var tokenizer_sha256: [32]u8 = undefined;
    @memcpy(&config_sha256, body[8..40]);
    @memcpy(&tokenizer_sha256, body[40..72]);
    const shard_count = std.mem.readInt(u32, body[72..76], .little);
    const tensor_count = std.mem.readInt(u32, body[76..80], .little);
    if (shard_count > max_shards) return error.TooManyShards;
    if (tensor_count > max_tensors) return error.TooManyTensors;

    // Pre-scan shard paths to compute exact blob size and validate framing before allocating.
    var scan: usize = header_bytes;
    var path_total: usize = 0;
    for (0..shard_count) |_| {
        if (body_len - scan < shard_fixed_bytes) return error.TruncatedManifest;
        const plen = std.mem.readInt(u16, body[scan..][0..2], .little);
        if (plen == 0 or plen > max_path_bytes) return error.InvalidPath;
        const need = shard_fixed_bytes + @as(usize, plen);
        if (body_len - scan < need) return error.TruncatedManifest;
        path_total = std.math.add(usize, path_total, plen) catch return error.SizeOverflow;
        scan += need;
    }

    const tensor_bytes = std.math.mul(usize, tensor_count, tensor_record_bytes) catch return error.SizeOverflow;
    if (body_len - scan < tensor_bytes) return error.TruncatedManifest;
    if (body_len - scan > tensor_bytes) return error.TrailingManifestBytes;

    const shards = try a.alloc(ShardRecord, shard_count);
    errdefer a.free(shards);
    const tensors = try a.alloc(TensorRecord, tensor_count);
    errdefer a.free(tensors);
    const path_blob = try a.alloc(u8, path_total);
    errdefer a.free(path_blob);

    var pos: usize = header_bytes;
    var blob_pos: usize = 0;
    for (0..shard_count) |i| {
        const plen: usize = std.mem.readInt(u16, body[pos..][0..2], .little);
        pos += 2;
        const dest_path = path_blob[blob_pos .. blob_pos + plen];
        @memcpy(dest_path, body[pos..][0..plen]);
        pos += plen;
        blob_pos += plen;

        const file_size = std.mem.readInt(u64, body[pos..][0..8], .little);
        pos += 8;
        const header_len = std.mem.readInt(u64, body[pos..][0..8], .little);
        pos += 8;
        var header_sha256: [32]u8 = undefined;
        @memcpy(&header_sha256, body[pos..][0..32]);
        pos += 32;
        var content_sha256: [32]u8 = undefined;
        @memcpy(&content_sha256, body[pos..][0..32]);
        pos += 32;
        const mtime_ns = std.mem.readInt(i64, body[pos..][0..8], .little);
        pos += 8;

        shards[i] = .{
            .rel_path = dest_path,
            .file_size = file_size,
            .header_len = header_len,
            .header_sha256 = header_sha256,
            .content_sha256 = content_sha256,
            .mtime_ns = mtime_ns,
        };
    }

    for (0..tensor_count) |i| {
        const name_hash = std.mem.readInt(u64, body[pos..][0..8], .little);
        pos += 8;
        const shard_idx = std.mem.readInt(u32, body[pos..][0..4], .little);
        pos += 4;
        const dtype = try parseDtype(body[pos]);
        pos += 1;
        const rank = body[pos];
        pos += 1;
        const reserved = std.mem.readInt(u16, body[pos..][0..2], .little);
        pos += 2;
        if (reserved != 0) return error.InvalidTensorReserved;
        const byte_offset = std.mem.readInt(u64, body[pos..][0..8], .little);
        pos += 8;
        const byte_len = std.mem.readInt(u64, body[pos..][0..8], .little);
        pos += 8;
        var shape_dims: [max_dims]u64 = undefined;
        for (&shape_dims) |*dim| {
            dim.* = std.mem.readInt(u64, body[pos..][0..8], .little);
            pos += 8;
        }
        tensors[i] = .{
            .name_hash = name_hash,
            .shard_idx = shard_idx,
            .dtype = dtype,
            .rank = rank,
            .byte_offset = byte_offset,
            .byte_len = byte_len,
            .shape_dims = shape_dims,
        };
    }
    std.debug.assert(pos == body_len);

    const decoded: Manifest = .{
        .format_version = ver,
        .config_sha256 = config_sha256,
        .tokenizer_sha256 = tokenizer_sha256,
        .shards = shards,
        .tensors = tensors,
    };
    try validateManifest(decoded);
    return .{
        .manifest = decoded,
        .shards = shards,
        .tensors = tensors,
        .path_blob = path_blob,
    };
}
