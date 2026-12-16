const std = @import("std");

pub const Request = struct {
    bytes: usize,
    alignment: usize = 16,
    first: usize,
    last: usize,

    pub fn intersects(a: Request, b: Request) bool {
        return a.first <= b.last and b.first <= a.last;
    }
};

pub const Stats = struct { peak: usize = 0, separate: usize = 0 };

fn check(r: Request) !void {
    if (r.alignment == 0 or !std.math.isPowerOfTwo(r.alignment)) return error.ScratchAlignment;
    if (r.first > r.last) return error.ScratchInterval;
}

pub fn aligned(n: usize, alignment: usize) !usize {
    if (alignment == 0 or !std.math.isPowerOfTwo(alignment)) return error.ScratchAlignment;
    return (try std.math.add(usize, n, alignment - 1)) & ~(alignment - 1);
}

pub fn overlaps(a: usize, an: usize, b: usize, bn: usize) bool {
    if (an == 0 or bn == 0) return false;
    return if (a <= b) b - a < an else a - b < bn;
}

/// Stable input order and lowest available aligned address make the plan independent of allocator state.
pub fn plan(requests: []const Request, offsets: []usize) !Stats {
    if (requests.len != offsets.len) return error.ScratchCount;
    for (requests) |r| try check(r);
    var stats: Stats = .{};
    for (requests, 0..) |r, i| {
        offsets[i] = 0;
        if (r.bytes == 0) continue;
        stats.separate = try std.math.add(usize, try aligned(stats.separate, r.alignment), r.bytes);
        var at: usize = 0;
        while (true) {
            const end = try std.math.add(usize, at, r.bytes);
            var next = at;
            for (requests[0..i], offsets[0..i]) |prior, offset| {
                if (r.intersects(prior) and overlaps(at, r.bytes, offset, prior.bytes)) {
                    next = @max(next, try aligned(try std.math.add(usize, offset, prior.bytes), r.alignment));
                }
            }
            if (next == at) {
                offsets[i] = at;
                stats.peak = @max(stats.peak, end);
                break;
            }
            at = next;
        }
    }
    try validate(requests, offsets, stats.peak);
    return stats;
}

/// Inclusive endpoints protect inputs read by the same launch that first writes an output.
pub fn validate(requests: []const Request, offsets: []const usize, capacity: usize) !void {
    if (requests.len != offsets.len) return error.ScratchCount;
    for (requests, offsets, 0..) |r, offset, i| {
        try check(r);
        if (offset % r.alignment != 0) return error.ScratchAlignment;
        const end = try std.math.add(usize, offset, r.bytes);
        if (end > capacity) return error.ScratchExtent;
        for (requests[0..i], offsets[0..i]) |prior, before| {
            if (r.intersects(prior) and overlaps(offset, r.bytes, before, prior.bytes))
                return error.ScratchLiveAlias;
        }
    }
}
