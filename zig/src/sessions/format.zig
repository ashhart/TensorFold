//! A session file (format 3): a header, then segments of 4 KiB-aligned chunks, each with its own SHA-256.

const std = @import("std");
const Sha256 = std.crypto.hash.sha2.Sha256;
const up = @import("lanes.zig").up;

pub const magic = "TFSESS02".*;
pub const version: u32 = 3;

pub const SegKind = enum(u32) { ids = 1, pool = 2, blob = 3, _ };

pub const Head = extern struct {
    magic: [8]u8 = magic,
    version: u32 = version,
    /// bytes of Head + segments + digests (before the pad)
    head_bytes: u32 = 0,
    /// SHA-256 of those bytes with this field zero
    head_sha: [32]u8 = @splat(0),
    key: [16]u8,
    /// the entry whose files hold logical pages [0, first_page); zero: none
    base: [16]u8 = @splat(0),
    /// what makes these bytes mean the same thing to a build (family, knobs, layout, split)
    compat: [16]u8,
    tag: u32,
    kind: u32,
    page: u32,
    world: u32,
    rank: u32,
    first_page: u32,
    npages: u32,
    nseg: u32,
    ndigest: u32,
    _pad: u32 = 0,
    pos: u64,
    total: u64 = 0,
    charge: u64 = 0,

    pub fn hasBase(h: *const Head) bool {
        return !std.mem.allEqual(u8, &h.base, 0);
    }
};

pub const Seg = extern struct {
    name: [40]u8,
    kind: SegKind,
    /// pool: the family's index in the layout
    family: u32,
    nbytes: u64,
    offset: u64 = 0,
    /// bytes a chunk (the last may be shorter) and file bytes a chunk (4 KiB multiple)
    chunk: u32,
    stride: u32 = 0,
    first_digest: u32 = 0,
    nchunks: u32 = 0,

    pub fn nameOf(s: *const Seg) []const u8 {
        return std.mem.sliceTo(&s.name, 0);
    }

    /// Chunk i's data bytes and file span.
    pub fn chunkAt(s: *const Seg, i: u32) struct { off: u64, data: u32, span: u32 } {
        const data: u32 = @intCast(@min(@as(u64, s.chunk), s.nbytes - @as(u64, i) * s.chunk));
        return .{ .off = s.offset + @as(u64, i) * s.stride, .data = data, .span = @intCast(up(data)) };
    }
};

pub const Digest32 = [32]u8;

pub fn segName(name: []const u8) [40]u8 {
    var n: [40]u8 = @splat(0);
    @memcpy(n[0..@min(name.len, 39)], name[0..@min(name.len, 39)]);
    return n;
}

/// A file's layout: offsets, chunks and the digest slots, before or after its chunks are written.
pub const Layout = struct {
    head: Head,
    segs: []Seg,
    digests: []Digest32,
    /// file bytes of the padded header
    head_span: u64,

    /// Places segments (each with name, kind, family, nbytes, chunk) after the header.
    pub fn build(gpa: std.mem.Allocator, head: Head, segs_in: []const Seg) !Layout {
        const segs = try gpa.dupe(Seg, segs_in);
        errdefer gpa.free(segs);
        var nd: u32 = 0;
        for (segs) |*s| {
            if (s.chunk == 0) return error.BadSegment;
            s.nchunks = @intCast((s.nbytes + s.chunk - 1) / s.chunk);
            s.stride = @intCast(up(s.chunk));
            s.first_digest = nd;
            nd += s.nchunks;
        }
        var h = head;
        h.nseg = @intCast(segs.len);
        h.ndigest = nd;
        h.head_bytes = @intCast(@sizeOf(Head) + segs.len * @sizeOf(Seg) + nd * @sizeOf(Digest32));
        const span = up(h.head_bytes);
        var off = span;
        for (segs) |*s| {
            s.offset = off;
            if (s.nchunks > 0) off += @as(u64, s.nchunks - 1) * s.stride + up(s.nbytes - @as(u64, s.nchunks - 1) * s.chunk);
        }
        h.total = off;
        const d = try gpa.alloc(Digest32, nd);
        @memset(d, @splat(0));
        return .{ .head = h, .segs = segs, .digests = d, .head_span = span };
    }

    pub fn deinit(l: *Layout, gpa: std.mem.Allocator) void {
        gpa.free(l.segs);
        gpa.free(l.digests);
        l.* = undefined;
    }

    /// The header's bytes with its checksum into out (len >= head_span; the pad is zeroed).
    pub fn encode(l: *Layout, out: []u8) void {
        @memset(out[0..l.head_span], 0);
        var h = l.head;
        h.head_sha = @splat(0);
        const hb = std.mem.asBytes(&h);
        const sb = std.mem.sliceAsBytes(l.segs);
        const db = std.mem.sliceAsBytes(l.digests);
        @memcpy(out[0..hb.len], hb);
        @memcpy(out[hb.len..][0..sb.len], sb);
        @memcpy(out[hb.len + sb.len ..][0..db.len], db);
        var sha: [32]u8 = undefined;
        Sha256.hash(out[0..h.head_bytes], &sha, .{});
        @memcpy(out[@offsetOf(Head, "head_sha")..][0..32], &sha);
        l.head.head_sha = sha;
    }

    /// The header read back from bytes (at least head_bytes), every field checked; no chunk is past `max_stride`.
    pub fn decode(gpa: std.mem.Allocator, bytes: []const u8, max_stride: u64) !Layout {
        if (bytes.len < @sizeOf(Head)) return error.BadHeader;
        var h: Head = undefined;
        @memcpy(std.mem.asBytes(&h), bytes[0..@sizeOf(Head)]);
        if (!std.mem.eql(u8, &h.magic, &magic)) return error.BadHeader;
        if (h.version != version) return error.UnsupportedSessionVersion;
        const want = @sizeOf(Head) + @as(u64, h.nseg) * @sizeOf(Seg) + @as(u64, h.ndigest) * @sizeOf(Digest32);
        if (h.head_bytes != want or bytes.len < want) return error.BadHeader;
        var check: [32]u8 = undefined;
        var sha = Sha256.init(.{});
        sha.update(bytes[0..@offsetOf(Head, "head_sha")]);
        sha.update(&@as([32]u8, @splat(0)));
        sha.update(bytes[@offsetOf(Head, "head_sha") + 32 .. want]);
        sha.final(&check);
        if (!std.mem.eql(u8, &check, &h.head_sha)) return error.ChecksumMismatch;
        const segs = try gpa.alloc(Seg, h.nseg);
        errdefer gpa.free(segs);
        @memcpy(std.mem.sliceAsBytes(segs), bytes[@sizeOf(Head)..][0 .. segs.len * @sizeOf(Seg)]);
        const d = try gpa.alloc(Digest32, h.ndigest);
        errdefer gpa.free(d);
        @memcpy(std.mem.sliceAsBytes(d), bytes[@sizeOf(Head) + segs.len * @sizeOf(Seg) ..][0 .. d.len * 32]);
        var nd: u64 = 0;
        for (segs, 0..) |s, i| if (s.kind == .blob) for (segs[0..i]) |old| {
            if (old.kind == .blob and std.mem.eql(u8, old.nameOf(), s.nameOf())) return error.BadHeader;
        };
        for (segs) |s| {
            if (s.chunk == 0 or s.stride != up(s.chunk) or s.first_digest != nd or s.offset % 4096 != 0) return error.BadHeader;
            if (s.stride > max_stride) return error.BadHeader;
            if (s.nchunks != (std.math.add(u64, s.nbytes, s.chunk - 1) catch return error.BadHeader) / s.chunk) return error.BadHeader;
            if (s.nchunks > 0 and (std.math.add(u64, s.offset, @as(u64, s.nchunks - 1) * s.stride + up(s.nbytes - @as(u64, s.nchunks - 1) * s.chunk)) catch return error.BadHeader) > h.total) return error.BadHeader;
            nd += s.nchunks;
        }
        if (nd != h.ndigest) return error.BadHeader;
        return .{ .head = h, .segs = segs, .digests = d, .head_span = up(h.head_bytes) };
    }

    pub fn find(l: *const Layout, kind: SegKind, name: []const u8) ?*const Seg {
        for (l.segs) |*s| if (s.kind == kind and std.mem.eql(u8, s.nameOf(), name)) return s;
        return null;
    }
};

test "a layout encodes, decodes, and refuses a damaged header" {
    const gpa = std.testing.allocator;
    const head: Head = .{ .key = @splat(1), .compat = @splat(2), .tag = 3, .kind = 0, .page = 256, .world = 2, .rank = 1, .first_page = 4, .npages = 9, .nseg = 0, .ndigest = 0, .pos = 2200 };
    var l = try Layout.build(gpa, head, &.{
        .{ .name = segName("ids"), .kind = .ids, .family = 0, .nbytes = 4 * (2200 - 1024), .chunk = 1 << 20 },
        .{ .name = segName("comp.20"), .kind = .pool, .family = 0, .nbytes = 3 * 149_504, .chunk = 2 * 149_504 },
        .{ .name = segName("taps"), .kind = .blob, .family = 0, .nbytes = 0, .chunk = 4096 },
    });
    defer l.deinit(gpa);
    try std.testing.expectEqual(@as(u32, 1 + 2 + 0), l.head.ndigest);
    try std.testing.expectEqual(@as(u64, 4096), l.segs[0].offset);
    try std.testing.expectEqual(@as(u64, 4096 + up(4 * 1176)), l.segs[1].offset);
    const c1 = l.segs[1].chunkAt(1);
    try std.testing.expectEqual(@as(u32, 149_504), c1.data);
    try std.testing.expectEqual(l.segs[1].offset + up(2 * 149_504), c1.off);
    try std.testing.expectEqual(l.segs[2].offset, l.head.total);
    l.head.charge = 123_456;
    l.digests[1][5] = 9;
    var buf: [8192]u8 = undefined;
    l.encode(&buf);
    var back = try Layout.decode(gpa, &buf, 1 << 20);
    defer back.deinit(gpa);
    try std.testing.expectEqual(l.head.total, back.head.total);
    try std.testing.expectEqual(@as(u64, 123_456), back.head.charge);
    try std.testing.expectEqual(@as(u8, 9), back.digests[1][5]);
    try std.testing.expectEqualStrings("comp.20", back.find(.pool, "comp.20").?.nameOf());
    buf[200] ^= 0x40;
    try std.testing.expectError(error.ChecksumMismatch, Layout.decode(gpa, &buf, 1 << 20));
}

test "security: a file whose chunk is larger than the reader's buffer is refused" {
    const gpa = std.testing.allocator;
    const head: Head = .{ .key = @splat(1), .compat = @splat(2), .tag = 3, .kind = 0, .page = 256, .world = 1, .rank = 0, .first_page = 0, .npages = 1, .nseg = 0, .ndigest = 0, .pos = 0 };
    var l = try Layout.build(gpa, head, &.{.{ .name = segName("ids"), .kind = .ids, .family = 0, .nbytes = 3 << 20, .chunk = 2 << 20 }});
    defer l.deinit(gpa);
    var buf: [8192]u8 = undefined;
    l.encode(&buf);
    // the header is whole and its checksum holds; only the buffer it would be read into is too small
    try std.testing.expectError(error.BadHeader, Layout.decode(gpa, &buf, 1 << 20));
    try std.testing.expectError(error.BadHeader, Layout.decode(gpa, &buf, (2 << 20) - 4096));
    var fits = try Layout.decode(gpa, &buf, 2 << 20);
    defer fits.deinit(gpa);
    try std.testing.expectEqual(@as(u32, 2 << 20), fits.segs[0].chunk);
}

/// One blob segment built whole, then given `nbytes` or `offset` as a file could carry them, re-hashed and decoded.
fn decodeWrapped(nbytes: ?u64, offset: ?u64) !void {
    const gpa = std.testing.allocator;
    const head: Head = .{ .key = @splat(1), .compat = @splat(2), .tag = 3, .kind = 0, .page = 256, .world = 1, .rank = 0, .first_page = 0, .npages = 1, .nseg = 0, .ndigest = 0, .pos = 1 };
    var l = try Layout.build(gpa, head, &.{.{ .name = segName("taps"), .kind = .blob, .family = 0, .nbytes = if (nbytes != null) 0 else 1, .chunk = 4096 }});
    defer l.deinit(gpa);
    var buf: [8192]u8 = undefined;
    l.encode(&buf);
    var whole = try Layout.decode(gpa, &buf, 1 << 20);
    whole.deinit(gpa);
    if (nbytes) |n| l.segs[0].nbytes = n;
    if (offset) |o| l.segs[0].offset = o;
    l.encode(&buf);
    try std.testing.expectError(error.BadHeader, Layout.decode(gpa, &buf, 1 << 20));
}

const isolate = @import("sys").isolate;

// In a child: if decode's `s.nbytes + s.chunk - 1` is unchecked, a safe build panics and only this test fails
test "a segment of 2^64 - 1 bytes claiming no chunks is refused, not counted by a size that wraps" {
    try std.testing.expectEqual(isolate.Outcome.passed, try isolate.run(decodeWrapped, .{ std.math.maxInt(u64), null }));
}

// In a child: if decode's end-of-segment sum is unchecked, a safe build panics and only this test fails
test "a segment whose last chunk ends past 2^64 is refused, not wrapped under the file's total" {
    try std.testing.expectEqual(isolate.Outcome.passed, try isolate.run(decodeWrapped, .{ null, std.math.maxInt(u64) - 4095 }));
}

test "security: duplicate blob names, including NUL-truncated collisions, are refused" {
    const gpa = std.testing.allocator;
    const head: Head = .{ .key = @splat(1), .compat = @splat(2), .tag = 3, .kind = 0, .page = 256, .world = 1, .rank = 0, .first_page = 0, .npages = 1, .nseg = 0, .ndigest = 0, .pos = 0 };
    const names = [_][2][]const u8{
        .{ "taps", "taps" },
        .{ "123456789012345678901234567890123456789-a", "123456789012345678901234567890123456789-b" },
    };
    for (names) |pair| {
        var l = try Layout.build(gpa, head, &.{
            .{ .name = segName(pair[0]), .kind = .blob, .family = 0, .nbytes = 4096, .chunk = 4096 },
            .{ .name = segName(pair[1]), .kind = .blob, .family = 0, .nbytes = 8192, .chunk = 4096 },
        });
        defer l.deinit(gpa);
        var buf: [8192]u8 = undefined;
        l.encode(&buf);
        try std.testing.expectError(error.BadHeader, Layout.decode(gpa, &buf, 1 << 20));
    }
}

test "a file of another format version is refused by name, a damaged magic as a bad header" {
    const gpa = std.testing.allocator;
    const head: Head = .{ .key = @splat(1), .compat = @splat(2), .tag = 3, .kind = 0, .page = 256, .world = 1, .rank = 0, .first_page = 0, .npages = 1, .nseg = 0, .ndigest = 0, .pos = 0 };
    var l = try Layout.build(gpa, head, &.{.{ .name = segName("ids"), .kind = .ids, .family = 0, .nbytes = 4096, .chunk = 4096 }});
    defer l.deinit(gpa);
    var buf: [8192]u8 = undefined;
    l.encode(&buf);
    std.mem.writeInt(u32, buf[@offsetOf(Head, "version")..][0..4], 2, .little);
    try std.testing.expectError(error.UnsupportedSessionVersion, Layout.decode(gpa, &buf, 1 << 20));
    buf[0] ^= 0x40;
    try std.testing.expectError(error.BadHeader, Layout.decode(gpa, &buf, 1 << 20));
}
