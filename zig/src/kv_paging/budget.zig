//! How a KV byte budget splits into device frames, a per-layer staging ring and pinned host pages when paging is on.
const std = @import("std");

/// A page's bytes, layer-major: layer l of a page is the `layerBytes()` bytes at `l * layerBytes()`.
pub const Geometry = struct {
    page_bytes: usize,
    layers: u32,

    pub fn layerBytes(g: Geometry) usize {
        return g.page_bytes / g.layers;
    }

    pub fn check(g: Geometry) error{HostKvGeometry}!void {
        if (g.layers == 0 or g.page_bytes == 0 or g.page_bytes % g.layers != 0) return error.HostKvGeometry;
    }
};

/// The split: `frames` resident pages, `ring_pages` staged a layer group, `host_pages` pinned cold pages.
pub const Budget = struct {
    geometry: Geometry,
    frames: usize,
    host_pages: usize = 0,
    ring_pages: usize = 0,
    lookahead: u32 = 0,

    /// Layers whose staged copies coexist: the one attention reads and those prefetched ahead of it.
    pub fn groups(b: Budget) usize {
        return @as(usize, b.lookahead) + 1;
    }

    pub fn ringBytes(b: Budget) error{HostKvTooLarge}!usize {
        if (b.host_pages == 0) return 0;
        return product(&.{ b.groups(), b.ring_pages, b.geometry.layerBytes() }) orelse error.HostKvTooLarge;
    }

    /// Device bytes the split takes: resident frames and the ring.
    pub fn deviceBytes(b: Budget) error{HostKvTooLarge}!usize {
        const frames = product(&.{ b.frames, b.geometry.page_bytes }) orelse return error.HostKvTooLarge;
        return std.math.add(usize, frames, try b.ringBytes()) catch error.HostKvTooLarge;
    }

    /// A split whose geometry holds and whose every size, and `arena` plus its frames, fits the address space.
    pub fn check(b: Budget, arena: u64) error{ HostKvGeometry, HostKvTooLarge }!void {
        try b.geometry.check();
        _ = try b.deviceBytes();
        const frames = product(&.{ b.frames, b.geometry.page_bytes }) orelse return error.HostKvTooLarge;
        _ = std.math.add(u64, arena, frames) catch return error.HostKvTooLarge;
        _ = product(&.{ b.host_pages, b.geometry.page_bytes }) orelse return error.HostKvTooLarge;
        if (b.frames > std.math.maxInt(u32) or b.host_pages > std.math.maxInt(u32)) return error.HostKvTooLarge;
    }

    /// Pages the pool can hold at once, the number admission counts.
    pub fn pages(b: Budget) usize {
        return b.frames + b.host_pages;
    }

    pub fn paged(b: Budget) bool {
        return b.host_pages > 0;
    }
};

/// What the plan reads: device and pinned host bytes for KV, frames every lane's tail needs, the prefetch depth.
pub const Ask = struct {
    geometry: Geometry,
    device_bytes: usize,
    host_bytes: usize = 0,
    tail_frames: usize = 0,
    lookahead: u32 = 1,
    enabled: bool = false,
};

/// The split for `ask`. Off, or when paging would not add a page: every byte stays frames, as without paging.
pub fn plan(ask: Ask) error{HostKvGeometry}!Budget {
    try ask.geometry.check();
    const g = ask.geometry;
    const plain: Budget = .{ .geometry = g, .frames = ask.device_bytes / g.page_bytes };
    if (!ask.enabled or ask.lookahead == 0 or ask.host_bytes < g.page_bytes) return plain;
    const groups = @as(usize, ask.lookahead) + 1;
    // device bytes one streamed page costs in the ring; past usize it costs more than a frame too
    const stage = product(&.{ groups, g.layerBytes() }) orelse return plain;
    if (stage >= g.page_bytes) return plain; // streaming a page costs a frame or more: nothing to gain
    const tails = product(&.{ ask.tail_frames, g.page_bytes }) orelse return plain;
    var host = @min(ask.host_bytes / g.page_bytes, (ask.device_bytes -| tails) / stage);
    while (host > 0) : (host -= 1) {
        const ring = product(&.{ host, stage }) orelse continue;
        if (ring > ask.device_bytes) continue;
        const frames = (ask.device_bytes - ring) / g.page_bytes;
        if (frames < ask.tail_frames or frames == 0) continue;
        const b: Budget = .{ .geometry = g, .frames = frames, .host_pages = host, .ring_pages = host, .lookahead = ask.lookahead };
        return if (b.pages() > plain.pages()) b else plain;
    }
    return plain;
}

/// The product of `factors`, or null when it overflows usize.
pub fn product(factors: []const usize) ?usize {
    var n: usize = 1;
    for (factors) |f| n = std.math.mul(usize, n, f) catch return null;
    return n;
}

test {
    _ = @import("budget_test.zig");
}
