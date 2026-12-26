//! The `.tfdelta` v1 container: a fixed header, the coded payloads, then the index whose digest the header holds.
const std = @import("std");
const codec = @import("codec.zig");
const manifest = @import("manifest.zig");
const Io = std.Io;
const Allocator = std.mem.Allocator;
const Sha256 = std.crypto.hash.sha2.Sha256;
const Digest = manifest.Digest;
const Manifest = manifest.Manifest;

pub const magic = "TFDELTA\x00";
pub const version: u32 = 1;
pub const header_bytes = 128;
/// The most an untrusted header can make a reader allocate for its index.
pub const max_index_bytes = 256 << 20;

// The shortest file and op records, so a count can be checked against the bytes left before allocating for it.
const min_file_bytes = 8 + 32 + 2 + 1;
const min_op_bytes = 4 + 8 + 32 + 4 + 8 + 2;

pub const Error = error{ NotDeltaPack, UnsupportedPackVersion, IndexTooLarge, CorruptPack };

pub const Kind = enum(u8) {
    /// The bytes exist in the source, under any file, offset or tensor name.
    copy_exact = 1,
    /// Source bytes XORed with the payload, whose zero runs are counted (see codec.zig).
    xor_rle_patch = 2,
    /// The payload alone.
    add_tensor = 3,
    /// A source tensor the target lacks. It writes nothing and records what went away.
    drop_tensor = 4,
};

/// What an op's bytes are in the target, for reports: `apply` goes by sizes, offsets and digests alone.
pub const Role = enum(u8) {
    tensor = 1,
    /// Everything before the first tensor byte: the table that names the tensors.
    header = 2,
    /// Bytes no tensor claims: padding, or a dtype the table's reader does not know.
    gap = 3,
    /// A whole file, unchanged or without a readable tensor table.
    file = 4,
};

pub const Span = struct { file: u32, at: u64, len: u64, sha256: Digest };

/// Coded bytes. `at` counts from the end of the pack's header.
pub const Payload = struct { at: u64, len: u64, sha256: Digest };

/// Ops tile the target files in order, so where one lands is fixed by those before it and never stored.
pub const Op = struct {
    kind: Kind,
    role: Role,
    /// Element width the payload's planes split on, 0 without a payload.
    stride: u8 = 0,
    /// The tensor's name, empty in every other role.
    name: []const u8 = "",
    /// The target bytes; for a dropped tensor, the source's.
    len: u64,
    sha256: Digest,
    source: ?Span = null,
    payload: ?Payload = null,
};

pub const Header = struct {
    payload_bytes: u64,
    index_bytes: u64,
    source: Digest,
    target: Digest,
    index: Digest,

    pub fn write(self: Header) [header_bytes]u8 {
        var out: [header_bytes]u8 = @splat(0);
        @memcpy(out[0..8], magic);
        std.mem.writeInt(u32, out[8..12], version, .little);
        std.mem.writeInt(u64, out[16..24], self.payload_bytes, .little);
        std.mem.writeInt(u64, out[24..32], self.index_bytes, .little);
        @memcpy(out[32..64], &self.source);
        @memcpy(out[64..96], &self.target);
        @memcpy(out[96..128], &self.index);
        return out;
    }

    /// `pack_bytes` is the whole file's size, which the two stored lengths must account for exactly.
    pub fn read(bytes: *const [header_bytes]u8, pack_bytes: u64) Error!Header {
        if (!std.mem.eql(u8, bytes[0..8], magic)) return error.NotDeltaPack;
        if (std.mem.readInt(u32, bytes[8..12], .little) != version) return error.UnsupportedPackVersion;
        if (std.mem.readInt(u32, bytes[12..16], .little) != 0) return error.CorruptPack;
        const self: Header = .{
            .payload_bytes = std.mem.readInt(u64, bytes[16..24], .little),
            .index_bytes = std.mem.readInt(u64, bytes[24..32], .little),
            .source = bytes[32..64].*,
            .target = bytes[64..96].*,
            .index = bytes[96..128].*,
        };
        const body = std.math.add(u64, self.payload_bytes, self.index_bytes) catch return error.CorruptPack;
        if (pack_bytes < header_bytes or pack_bytes - header_bytes != body) return error.CorruptPack;
        if (self.index_bytes > max_index_bytes) return error.IndexTooLarge;
        return self;
    }
};

pub const Contents = struct { source: Manifest, target: Manifest, ops: []const Op };

pub const Tally = struct { ops: usize = 0, bytes: u64 = 0, payload_bytes: u64 = 0 };

/// An opened pack whose header and index are checked. A payload is checked when `apply` reads it.
pub const Pack = struct {
    file: Io.File,
    arena: std.heap.ArenaAllocator,
    /// SHA-256 of the header, which fixes the index and through it every payload byte.
    id: Digest,
    header: Header,
    contents: Contents,

    pub fn open(gpa: Allocator, io: Io, dir: Io.Dir, path: []const u8) !Pack {
        const file = try dir.openFile(io, path, .{});
        errdefer file.close(io);
        const size = try file.length(io);
        var head: [header_bytes]u8 = undefined;
        if (size < head.len or try file.readPositionalAll(io, &head, 0) != head.len) return error.NotDeltaPack;
        const header = try Header.read(&head, size);
        var arena = std.heap.ArenaAllocator.init(gpa);
        errdefer arena.deinit();
        const index = try arena.allocator().alloc(u8, @intCast(header.index_bytes));
        const at = header_bytes + header.payload_bytes;
        if (try file.readPositionalAll(io, index, at) != index.len) return error.CorruptPack;
        const contents = try parse(arena.allocator(), header, index);
        var id: Digest = undefined;
        Sha256.hash(&head, &id, .{});
        return .{ .file = file, .arena = arena, .id = id, .header = header, .contents = contents };
    }

    pub fn close(self: *Pack, io: Io) void {
        self.arena.deinit();
        self.file.close(io);
        self.* = undefined;
    }

    /// Reads every payload back and compares it with its digest.
    pub fn checkPayloads(self: Pack, gpa: Allocator, io: Io) !void {
        const buffer = try gpa.alloc(u8, 1 << 20);
        defer gpa.free(buffer);
        for (self.contents.ops) |op| {
            const payload = op.payload orelse continue;
            const got = try manifest.digestRange(io, self.file, header_bytes + payload.at, payload.len, buffer, null);
            if (!std.mem.eql(u8, &got, &payload.sha256)) return error.CorruptPack;
        }
    }

    pub fn tally(self: Pack, kind: Kind) Tally {
        var out: Tally = .{};
        for (self.contents.ops) |op| {
            if (op.kind != kind) continue;
            out.ops += 1;
            out.bytes +|= op.len;
            if (op.payload) |payload| out.payload_bytes += payload.len;
        }
        return out;
    }
};

/// The index `parse` reads back.
pub fn writeIndex(a: Allocator, contents: Contents) ![]u8 {
    var w: Writer = .{ .a = a };
    errdefer w.out.deinit(a);
    const counts = [_]usize{ contents.source.files.len, contents.target.files.len, contents.ops.len };
    for (counts) |n| try w.int(u32, std.math.cast(u32, n) orelse return error.IndexTooLarge);
    for ([_]Manifest{ contents.source, contents.target }) |side| {
        for (side.files) |file| {
            try w.int(u64, file.size);
            try w.bytes(&file.sha256);
            try w.text(file.path);
        }
    }
    for (contents.ops) |op| {
        try w.bytes(&.{ @backingInt(op.kind), @backingInt(op.role), op.stride, 0 });
        try w.int(u64, op.len);
        try w.bytes(&op.sha256);
        if (op.source) |span| {
            try w.int(u32, span.file);
            try w.int(u64, span.at);
            if (op.kind == .xor_rle_patch) {
                try w.int(u64, span.len);
                try w.bytes(&span.sha256);
            }
        }
        if (op.payload) |payload| {
            try w.int(u64, payload.len);
            try w.bytes(&payload.sha256);
        }
        try w.text(op.name);
    }
    if (w.out.items.len > max_index_bytes) return error.IndexTooLarge;
    return w.out.toOwnedSlice(a);
}

/// Checks an index in full before anything acts on it; the paths and names returned borrow `bytes`.
pub fn parse(arena: Allocator, header: Header, bytes: []const u8) (Allocator.Error || Error)!Contents {
    var index: Digest = undefined;
    Sha256.hash(bytes, &index, .{});
    if (!std.mem.eql(u8, &index, &header.index)) return error.CorruptPack;
    var r: Reader = .{ .left = bytes };
    const source_files = try r.int(u32);
    const target_files = try r.int(u32);
    const op_count = try r.int(u32);
    const source = try readManifest(arena, &r, source_files, header.source);
    const target = try readManifest(arena, &r, target_files, header.target);
    if (op_count > r.left.len / min_op_bytes) return error.CorruptPack;
    const ops = try arena.alloc(Op, op_count);
    var tiles: Tiles = .{ .files = target.files };
    var payload_end: u64 = 0;
    for (ops) |*op| {
        op.* = try readOp(&r, source, payload_end, header.payload_bytes);
        if (op.payload) |payload| payload_end += payload.len;
        // Drops come last, once every target byte has its op.
        if (op.kind != .drop_tensor) try tiles.place(op.len) else if (!tiles.full()) return error.CorruptPack;
    }
    if (!tiles.full() or payload_end != header.payload_bytes or r.left.len != 0) return error.CorruptPack;
    return .{ .source = source, .target = target, .ops = ops };
}

fn readManifest(arena: Allocator, r: *Reader, count: u32, want: Digest) (Allocator.Error || Error)!Manifest {
    if (count == 0 or count > r.left.len / min_file_bytes) return error.CorruptPack;
    const files = try arena.alloc(manifest.File, count);
    for (files, 0..) |*file, i| {
        file.size = try r.int(u64);
        file.sha256 = try r.digest();
        file.path = try r.text();
        if (!manifest.validPath(file.path)) return error.CorruptPack;
        if (i > 0 and std.mem.order(u8, files[i - 1].path, file.path) != .lt) return error.CorruptPack;
    }
    const out: Manifest = .{ .files = files };
    const got = out.digest();
    return if (std.mem.eql(u8, &got, &want)) out else error.CorruptPack;
}

fn readOp(r: *Reader, source: Manifest, payload_at: u64, payload_bytes: u64) Error!Op {
    const kind = std.enums.fromInt(Kind, try r.int(u8)) orelse return error.CorruptPack;
    const role = std.enums.fromInt(Role, try r.int(u8)) orelse return error.CorruptPack;
    const stride = try r.int(u8);
    if (try r.int(u8) != 0) return error.CorruptPack;
    const len = try r.int(u64);
    if (len == 0) return error.CorruptPack;
    var op: Op = .{ .kind = kind, .role = role, .stride = stride, .len = len, .sha256 = try r.digest() };
    if (kind != .add_tensor) {
        var span: Span = .{ .file = try r.int(u32), .at = try r.int(u64), .len = len, .sha256 = op.sha256 };
        if (kind == .xor_rle_patch) {
            span.len = try r.int(u64);
            span.sha256 = try r.digest();
        }
        if (span.file >= source.files.len or span.len == 0 or span.len > len) return error.CorruptPack;
        const size = source.files[span.file].size;
        if (span.len > size or span.at > size - span.len) return error.CorruptPack;
        op.source = span;
    }
    if (kind == .xor_rle_patch or kind == .add_tensor) {
        const payload: Payload = .{ .at = payload_at, .len = try r.int(u64), .sha256 = try r.digest() };
        if (payload.len > payload_bytes - payload_at) return error.CorruptPack;
        if (!codec.validStride(stride, len)) return error.CorruptPack;
        op.payload = payload;
    } else if (stride != 0) return error.CorruptPack;
    op.name = try r.text();
    if ((role == .tensor) != (op.name.len > 0)) return error.CorruptPack;
    if (kind == .drop_tensor and role != .tensor) return error.CorruptPack;
    return op;
}

/// Walks the target files as ops fill them.
const Tiles = struct {
    files: []const manifest.File,
    file: usize = 0,
    at: u64 = 0,

    /// Steps past finished and empty files; true once none is left.
    fn full(self: *Tiles) bool {
        while (self.file < self.files.len and self.at == self.files[self.file].size) {
            self.file += 1;
            self.at = 0;
        }
        return self.file == self.files.len;
    }

    fn place(self: *Tiles, len: u64) Error!void {
        if (self.full() or len > self.files[self.file].size - self.at) return error.CorruptPack;
        self.at += len;
    }
};

const Reader = struct {
    left: []const u8,

    fn take(self: *Reader, n: usize) Error![]const u8 {
        if (n > self.left.len) return error.CorruptPack;
        const out = self.left[0..n];
        self.left = self.left[n..];
        return out;
    }

    fn int(self: *Reader, comptime T: type) Error!T {
        const raw = try self.take(@sizeOf(T));
        return std.mem.readInt(T, raw[0..@sizeOf(T)], .little);
    }

    fn digest(self: *Reader) Error!Digest {
        const raw = try self.take(@sizeOf(Digest));
        return raw[0..@sizeOf(Digest)].*;
    }

    fn text(self: *Reader) Error![]const u8 {
        return self.take(try self.int(u16));
    }
};

const Writer = struct {
    a: Allocator,
    out: std.ArrayList(u8) = .empty,

    fn bytes(self: *Writer, value: []const u8) !void {
        try self.out.appendSlice(self.a, value);
    }

    fn int(self: *Writer, comptime T: type, value: T) !void {
        var raw: [@sizeOf(T)]u8 = undefined;
        std.mem.writeInt(T, &raw, value, .little);
        try self.bytes(&raw);
    }

    fn text(self: *Writer, value: []const u8) !void {
        try self.int(u16, std.math.cast(u16, value.len) orelse return error.NameTooLong);
        try self.bytes(value);
    }
};
