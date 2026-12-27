//! The host-metadata and byte layout shared by Hy4 kept-state copies and their disk image.
const std = @import("std");

pub const key_width: usize = 576;
pub const index_width: usize = 128;
pub const max_held: usize = 6;
pub const magic = [8]u8{ 'H', 'Y', '4', 'K', 'E', 'P', 'T', 3 };
pub const version: u32 = 3;

/// The first position a sliding layer keeps of `at`: its next row's 511 keys back, on a 512 boundary.
pub fn tailStart(at: u32) u32 {
    return (at -| 511) / 512 * 512;
}

pub const Spec = struct {
    layers: u32,
    sparse: u32,
    capacity: u32,
    vocab: u32,
    draft_width: u32,
    drafts: u32, // the most a pass holds: the width, less DFly2's anchor slot
    rows: u32, // a pass's rows at most: the anchor is one of them
};

pub const Header = extern struct {
    magic: [8]u8,
    version: u32,
    flags: u32, // bit 0: the anchor pass used sparse recall lists
    at: u32,
    anchor: u32,
    layers: u32,
    sparse: u32,
    capacity: u32,
    vocab: u32,
    draft_width: u32,
    nheld: u32,
    held: [max_held]u32,
    metadata_bytes: u64,
    image_bytes: u64,
};

pub const Layout = struct {
    metadata: usize,
    image: usize,
    kv: usize, // a sparse layer's keys: the whole history
    tail: usize, // a sliding layer's
    token: usize, // the index's per-token keys, from the same row as the tail
    group: usize,
};

fn mul(a: usize, b: usize) !usize {
    return std.math.mul(usize, a, b) catch error.SnapshotSize;
}

fn add(a: usize, b: usize) !usize {
    return std.math.add(usize, a, b) catch error.SnapshotSize;
}

pub fn layout(spec: Spec, at: u32) !Layout {
    if (at == 0 or at > spec.capacity or spec.layers == 0 or spec.sparse > spec.layers or spec.vocab == 0 or
        spec.draft_width == 0 or spec.drafts > spec.draft_width or spec.drafts > max_held) return error.DiskLayout;
    const history = try mul(at, @sizeOf(u32));
    const logits = try mul(spec.vocab, @sizeOf(u16));
    const metadata = std.mem.alignForward(usize, try add(try add(@sizeOf(Header), history), logits), 4);
    const kv = try mul(at, key_width * @sizeOf(u16));
    const tail = try mul(at - tailStart(at), key_width * @sizeOf(u16));
    const token = try mul(at - tailStart(at), index_width * @sizeOf(u16));
    const group = try mul(at / 4, index_width * @sizeOf(u16)); // only complete groups; the next pass recomputes a partial one
    var image = metadata;
    for (0..spec.layers) |layer| {
        image = try add(image, if (layer < spec.sparse) kv else tail);
        if (layer < spec.sparse) {
            image = try add(image, token);
            image = try add(image, group);
        }
    }
    return .{ .metadata = metadata, .image = image, .kv = kv, .tail = tail, .token = token, .group = group };
}

/// The metadata's deterministic bytes. Draft slots past `nheld` are never serialized stale.
pub fn encodeHeader(bytes: []u8, spec: Spec, at: u32, anchor: u32, selected: bool, held: [max_held]u32, nheld: u32) !Layout {
    const l = try layout(spec, at);
    if (bytes.len != l.image) return error.SnapshotSize;
    if (anchor >= spec.rows or nheld > spec.drafts) return error.SnapshotOutOfStep;
    var clean: [max_held]u32 = @splat(0);
    @memcpy(clean[0..nheld], held[0..nheld]);
    const h: Header = .{
        .magic = magic,
        .version = version,
        .flags = @intFromBool(selected),
        .at = at,
        .anchor = anchor,
        .layers = spec.layers,
        .sparse = spec.sparse,
        .capacity = spec.capacity,
        .vocab = spec.vocab,
        .draft_width = spec.draft_width,
        .nheld = nheld,
        .held = clean,
        .metadata_bytes = l.metadata,
        .image_bytes = l.image,
    };
    @memcpy(bytes[0..@sizeOf(Header)], std.mem.asBytes(&h));
    return l;
}

/// Validate a header slice against the expected whole-image byte size before mutating a state buffer.
pub fn decodeHeaderBytes(header_bytes: []const u8, total_bytes: usize, spec: Spec, at: u32) !Header {
    if (header_bytes.len < @sizeOf(Header)) return error.SnapshotSize;
    var h: Header = undefined;
    @memcpy(std.mem.asBytes(&h), header_bytes[0..@sizeOf(Header)]);
    if (!std.mem.eql(u8, &h.magic, &magic) or h.version != version or h.flags & ~@as(u32, 1) != 0 or
        h.at != at or h.anchor >= spec.rows or h.layers != spec.layers or h.sparse != spec.sparse or
        h.capacity != spec.capacity or h.vocab != spec.vocab or h.draft_width != spec.draft_width or
        h.nheld > spec.drafts) return error.DiskLayout;
    const l = try layout(spec, at);
    if (total_bytes != l.image) return error.SnapshotSize;
    if (h.metadata_bytes != l.metadata or h.image_bytes != l.image) return error.DiskLayout;
    for (h.held[h.nheld..]) |token| if (token != 0) return error.DiskLayout;
    return h;
}

/// A foreign version, geometry, position or truncated image is refused before any live cache changes.
pub fn decodeHeader(bytes: []const u8, spec: Spec, at: u32) !Header {
    return decodeHeaderBytes(bytes, bytes.len, spec, at);
}

/// Compare serialized history words directly without mutating any live cache.
pub fn historyEquals(bytes: []const u8, at: u32, expected: []const u32) !bool {
    if (expected.len != at or bytes.len < @sizeOf(Header) + expected.len * @sizeOf(u32)) return error.SnapshotSize;
    return std.mem.eql(u8, bytes[@sizeOf(Header)..][0 .. expected.len * @sizeOf(u32)], std.mem.sliceAsBytes(expected));
}

pub fn putHistory(bytes: []u8, l: Layout, history: []const u32, vocab: u32) !void {
    const raw = @sizeOf(Header) + history.len * @sizeOf(u32) + vocab * @sizeOf(u16);
    if (raw > l.metadata or history.len == 0) return error.SnapshotSize;
    const log_begin = @sizeOf(Header) + history.len * @sizeOf(u32);
    @memcpy(bytes[@sizeOf(Header)..log_begin], std.mem.sliceAsBytes(history));
    @memset(bytes[log_begin + vocab * @sizeOf(u16) .. l.metadata], 0);
}

pub fn getHistory(bytes: []const u8, at: u32, out: []u32) !void {
    if (out.len != at or bytes.len < @sizeOf(Header) + out.len * @sizeOf(u32)) return error.SnapshotSize;
    @memcpy(std.mem.sliceAsBytes(out), bytes[@sizeOf(Header)..][0 .. out.len * @sizeOf(u32)]);
}

pub fn putLogits(bytes: []u8, l: Layout, history_len: usize, logits: []const u16) !void {
    const begin = @sizeOf(Header) + history_len * @sizeOf(u32);
    const end = begin + logits.len * @sizeOf(u16);
    if (history_len == 0 or end > l.metadata) return error.SnapshotSize;
    @memcpy(bytes[begin..end], std.mem.sliceAsBytes(logits));
}

pub fn getLogits(bytes: []const u8, history_len: usize, out: []u16) !void {
    const begin = @sizeOf(Header) + history_len * @sizeOf(u32);
    const end = begin + out.len * @sizeOf(u16);
    if (history_len == 0 or end > bytes.len) return error.SnapshotSize;
    @memcpy(std.mem.sliceAsBytes(out), bytes[begin..end]);
}

test "kept image layout excludes rollback-stale rows and serializes independent metadata" {
    const t = std.testing;
    const spec: Spec = .{ .layers = 3, .sparse = 2, .capacity = 32, .vocab = 5, .draft_width = 6, .drafts = 5, .rows = 512 };
    const at: u32 = 7;
    const l = try layout(spec, at);
    try t.expectEqual(@as(usize, 7 * 576 * 2), l.kv);
    try t.expectEqual(@as(usize, 7 * 128 * 2), l.token);
    try t.expectEqual(@as(usize, 1 * 128 * 2), l.group); // group 4..7 is partial and is rebuilt on continuation
    try t.expectEqual(l.metadata + 3 * l.kv + 2 * (l.token + l.group), l.image);

    const bytes = try t.allocator.alloc(u8, l.image);
    defer t.allocator.free(bytes);
    @memset(bytes, 0xa5);
    const held = [max_held]u32{ 31, 32, 99, 99, 99, 99 };
    _ = try encodeHeader(bytes, spec, at, 4, true, held, 2);
    var history = [_]u32{ 4, 8, 15, 16, 23, 42, 108 };
    var logits = [_]u16{ 1, 2, 3, 4, 5 };
    try putHistory(bytes, l, &history, spec.vocab);
    try putLogits(bytes, l, history.len, &logits);
    const h = try decodeHeader(bytes, spec, at);
    try t.expectEqual(@as(u32, 2), h.nheld);
    try t.expectEqualSlices(u32, &.{ 31, 32, 0, 0, 0, 0 }, &h.held);
    try t.expect(h.flags == 1);
    var got_history: [history.len]u32 = undefined;
    var got_logits: [logits.len]u16 = undefined;
    try getHistory(bytes, at, &got_history);
    try getLogits(bytes, history.len, &got_logits);
    try t.expectEqualSlices(u32, &history, &got_history);
    try t.expectEqualSlices(u16, &logits, &got_logits);

    // A later live-state mutation cannot alias the serialized copy.
    history[0] = 999;
    logits[0] = 999;
    var saved_history: [history.len]u32 = undefined;
    var saved_logits: [logits.len]u16 = undefined;
    try getHistory(bytes, at, &saved_history);
    try getLogits(bytes, history.len, &saved_logits);
    try t.expectEqual(@as(u32, 4), saved_history[0]);
    try t.expectEqual(@as(u16, 1), saved_logits[0]);
}

test "kept image: a sliding layer keeps its next row's window, never more than two chunks" {
    const t = std.testing;
    const spec: Spec = .{ .layers = 3, .sparse = 1, .capacity = 1 << 20, .vocab = 5, .draft_width = 6, .drafts = 5, .rows = 512 };
    for ([_][2]u32{ .{ 1, 0 }, .{ 511, 0 }, .{ 1022, 0 }, .{ 1023, 512 }, .{ 1024, 512 }, .{ 1534, 512 }, .{ 1535, 1024 }, .{ 1 << 20, (1 << 20) - 512 } }) |c| {
        try t.expectEqual(c[1], tailStart(c[0]));
        const l = try layout(spec, c[0]);
        try t.expectEqual(@as(usize, c[0] - c[1]) * 576 * 2, l.tail);
        try t.expectEqual(@as(usize, c[0] - c[1]) * 128 * 2, l.token);
        try t.expectEqual(l.metadata + l.kv + l.token + l.group + 2 * l.tail, l.image);
        try t.expect(c[0] - c[1] <= 1022 and (c[1] == 0 or c[0] - c[1] >= 511));
    }
}

test "kept image validation catches truncation stale geometry and incomplete metadata" {
    const t = std.testing;
    const spec: Spec = .{ .layers = 2, .sparse = 1, .capacity = 32, .vocab = 5, .draft_width = 6, .drafts = 5, .rows = 512 };
    const l = try layout(spec, 8);
    const bytes = try t.allocator.alloc(u8, l.image);
    defer t.allocator.free(bytes);
    _ = try encodeHeader(bytes, spec, 8, 0, false, @splat(0), 0);
    try t.expectError(error.SnapshotSize, decodeHeader(bytes[0 .. bytes.len - 1], spec, 8));
    bytes[0] ^= 1;
    try t.expectError(error.DiskLayout, decodeHeader(bytes, spec, 8));
    bytes[0] ^= 1;
    var changed: Spec = spec;
    changed.capacity += 512;
    try t.expectError(error.DiskLayout, decodeHeader(bytes, changed, 8));
    changed = spec;
    changed.vocab += 1;
    try t.expectError(error.DiskLayout, decodeHeader(bytes, changed, 8));
    changed = spec;
    changed.draft_width -= 1;
    try t.expectError(error.DiskLayout, decodeHeader(bytes, changed, 8));
    try t.expectError(error.DiskLayout, decodeHeader(bytes, spec, 7));
    changed = spec;
    changed.rows = 1024;
    _ = try encodeHeader(bytes, changed, 8, 512, false, @splat(0), 0);
    _ = try decodeHeader(bytes, changed, 8);
    try t.expectError(error.DiskLayout, decodeHeader(bytes, spec, 8)); // no row 512 in a 512-row pass
    var short_history: [8]u32 = @splat(0);
    try t.expectError(error.SnapshotSize, getHistory(bytes[0..16], 8, &short_history));
    try t.expectError(error.SnapshotOutOfStep, encodeHeader(bytes, spec, 8, spec.rows, false, @splat(0), 0));
}

test "kept image holds a full set of drafts, one fewer than the width for DFly2 and all of it for DFly2.1" {
    const t = std.testing;
    const held = [max_held]u32{ 11, 12, 13, 14, 15, 16 };
    for ([_]u32{ 4, 5 }) |drafts| {
        const spec: Spec = .{ .layers = 2, .sparse = 1, .capacity = 32, .vocab = 5, .draft_width = 5, .drafts = drafts, .rows = 512 };
        const l = try layout(spec, 8);
        const bytes = try t.allocator.alloc(u8, l.image);
        defer t.allocator.free(bytes);
        _ = try encodeHeader(bytes, spec, 8, 0, false, held, drafts);
        const h = try decodeHeader(bytes, spec, 8);
        try t.expectEqual(drafts, h.nheld);
        try t.expectEqualSlices(u32, held[0..drafts], h.held[0..drafts]);
        try t.expectError(error.SnapshotOutOfStep, encodeHeader(bytes, spec, 8, 0, false, held, drafts + 1));
        var fewer = spec;
        fewer.drafts -= 1;
        try t.expectError(error.DiskLayout, decodeHeader(bytes, fewer, 8));
    }
}
