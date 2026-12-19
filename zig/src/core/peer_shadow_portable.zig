//! Portable byte-image export and receiving-engine import for cross-GPU peer shadow-prefill snapshots.
const std = @import("std");
const pc = @import("prompt_cache.zig");

pub const Error = error{
    SnapshotNotPortable,
    SnapshotNotWhole,
    SnapshotEmpty,
    SnapshotLayoutMismatch,
} || std.mem.Allocator.Error;

/// Self-contained CPU byte image exported from a peer engine; carries zero peer pointers or IDs.
pub const PortableImage = struct {
    gpa: std.mem.Allocator,
    bytes: []u8,
    part_sizes: []u64,
    at: u32,

    pub fn deinit(img: *PortableImage) void {
        std.crypto.secureZero(u8, img.bytes);
        img.gpa.free(img.bytes);
        img.gpa.free(img.part_sizes);
        img.gpa.destroy(img);
    }

    pub fn destroyDrop(_: *anyopaque, saved: pc.Saved) void {
        const img: *PortableImage = @ptrCast(@alignCast(saved));
        img.deinit();
    }
};

const PartLayout = struct {
    total: u64,
    part_sizes: []u64,
    ranges: std.ArrayList(pc.rows.image.Range),

    fn deinit(l: *PartLayout, gpa: std.mem.Allocator) void {
        gpa.free(l.part_sizes);
        l.ranges.deinit(gpa);
    }
};

fn buildPartLayout(gpa: std.mem.Allocator, ptr: *anyopaque, row_img: *const pc.rows.Image, at: u32) !PartLayout {
    var parts: std.ArrayList(pc.rows.image.Part) = .empty;
    defer parts.deinit(gpa);
    try row_img.parts(ptr, at, &parts, gpa);

    const sizes = try gpa.alloc(u64, parts.items.len);
    errdefer gpa.free(sizes);
    var ranges: std.ArrayList(pc.rows.image.Range) = .empty;
    errdefer ranges.deinit(gpa);

    var off: u64 = 0;
    for (parts.items, 0..) |p, i| {
        sizes[i] = p.bytes;
        if (p.bytes > 0) {
            try ranges.append(gpa, .{ .off = off, .len = p.bytes });
            off = std.math.add(u64, off, p.bytes) catch return error.SnapshotLayoutMismatch;
        }
    }
    if (off == 0) return error.SnapshotEmpty;
    return .{ .total = off, .part_sizes = sizes, .ranges = ranges };
}

/// Exports a peer-owned Saved state into a portable byte buffer via part-bounded rows.Image ranges.
pub fn exportSaved(gpa: std.mem.Allocator, snaps: pc.Snapshots, saved: pc.Saved, at: u32) !*PortableImage {
    return exportSavedChunked(gpa, snaps, saved, at, pc.rows.image.copyChunk);
}

/// Exports a peer-owned Saved state while splitting ranges at chunk_cap without crossing part seams.
pub fn exportSavedChunked(
    gpa: std.mem.Allocator,
    snaps: pc.Snapshots,
    saved: pc.Saved,
    at: u32,
    chunk_cap: u64,
) !*PortableImage {
    const row_img = snaps.vtable.rows orelse return error.SnapshotNotPortable;
    if (chunk_cap == 0) return error.SnapshotLayoutMismatch;
    if (row_img.whole) |whole_fn| if (!whole_fn(snaps.ptr, saved)) return error.SnapshotNotWhole;

    var layout = try buildPartLayout(gpa, snaps.ptr, row_img, at);
    defer layout.ranges.deinit(gpa);
    errdefer gpa.free(layout.part_sizes);

    const total_usize = std.math.cast(usize, layout.total) orelse return error.OutOfMemory;
    const buf = try gpa.alloc(u8, total_usize);
    errdefer {
        std.crypto.secureZero(u8, buf);
        gpa.free(buf);
    }

    var cursor: pc.rows.image.Cursor = .{};
    var chunk: std.ArrayList(pc.rows.image.Range) = .empty;
    defer chunk.deinit(gpa);
    var done: usize = 0;
    while (cursor.index < layout.ranges.items.len) {
        const bytes = try pc.rows.image.nextChunk(layout.ranges.items, &cursor, chunk_cap, &chunk, gpa);
        const n = std.math.cast(usize, bytes) orelse return error.OutOfMemory;
        try row_img.gather(snaps.ptr, saved, chunk.items, buf[done..][0..n]);
        done += n;
    }
    if (done != buf.len) return error.SnapshotLayoutMismatch;

    if (row_img.header) |hdr| {
        if (buf.len < hdr.bytes) return error.SnapshotLayoutMismatch;
        try hdr.check(buf[0..hdr.bytes]);
    }

    const out = try gpa.create(PortableImage);
    out.* = .{ .gpa = gpa, .bytes = buf, .part_sizes = layout.part_sizes, .at = at };
    return out;
}

/// Validates and imports a portable byte image into a newly allocated receiving-engine Saved handle.
pub fn importImage(gpa: std.mem.Allocator, snaps: pc.Snapshots, payload: *const PortableImage) !pc.Saved {
    return importImageChunked(gpa, snaps, payload, pc.rows.image.copyChunk);
}

/// Validates exact part layout and imports a portable byte image without crossing part boundaries.
pub fn importImageChunked(
    gpa: std.mem.Allocator,
    snaps: pc.Snapshots,
    payload: *const PortableImage,
    chunk_cap: u64,
) !pc.Saved {
    const row_img = snaps.vtable.rows orelse return error.SnapshotNotPortable;
    if (chunk_cap == 0) return error.SnapshotLayoutMismatch;
    if (row_img.header) |hdr| {
        if (payload.bytes.len < hdr.bytes) return error.SnapshotLayoutMismatch;
        try hdr.check(payload.bytes[0..hdr.bytes]);
    }

    var layout = try buildPartLayout(gpa, snaps.ptr, row_img, payload.at);
    defer layout.deinit(gpa);
    if (layout.total != payload.bytes.len or !std.mem.eql(u64, layout.part_sizes, payload.part_sizes)) {
        return error.SnapshotLayoutMismatch;
    }

    const dst = try row_img.blank(snaps.ptr, payload.at);
    errdefer snaps.vtable.drop(snaps.ptr, dst);

    var cursor: pc.rows.image.Cursor = .{};
    var chunk: std.ArrayList(pc.rows.image.Range) = .empty;
    defer chunk.deinit(gpa);
    var done: usize = 0;
    while (cursor.index < layout.ranges.items.len) {
        const bytes = try pc.rows.image.nextChunk(layout.ranges.items, &cursor, chunk_cap, &chunk, gpa);
        const n = std.math.cast(usize, bytes) orelse return error.OutOfMemory;
        try row_img.scatter(snaps.ptr, dst, chunk.items, payload.bytes[done..][0..n]);
        done += n;
    }
    if (done != payload.bytes.len) return error.SnapshotLayoutMismatch;
    return dst;
}
