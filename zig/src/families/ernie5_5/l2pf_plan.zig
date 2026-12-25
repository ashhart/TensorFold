//! Each site's bounded prefix of the calling rank's next reads, in projection order.
const std = @import("std");
const cuda = @import("cuda");
const Weight = cuda.qmmf.Weight;

pub const Site = enum(u2) { a, b, c };
pub const Span = struct { at: u32 = 0, rows: u32 = 0, bytes: u64 = 0 };
pub const budget: u64 = 12 << 20;
const max_sources = 16;

/// Whether an unset TF_ERNIE55_L2PF prefetches on a GPU of capability `cap`: a GB10's (sm_121) alone.
pub fn byDefault(cap: usize) bool {
    return cap == 121;
}

pub const Rank = struct {
    world: usize,
    index: usize,

    pub fn enabled(r: Rank) !bool {
        if (r.index >= r.world) return error.BadRank;
        return r.world > 1;
    }

    /// Divide whole units, assigning one extra to each leading owner until the remainder is exhausted.
    pub fn range(r: Rank, total: usize, unit: usize) !struct { start: usize, end: usize } {
        _ = try r.enabled();
        if (unit == 0 or total % unit != 0) return error.InvalidPartition;
        const units = total / unit;
        const whole = units / r.world;
        const tail = units % r.world;
        const start = (r.index * whole + @min(r.index, tail)) * unit;
        return .{ .start = start, .end = start + (whole + @as(usize, @intFromBool(r.index < tail))) * unit };
    }

    pub fn groups(r: Rank, all: []const Weight) ![]const Weight {
        const span = try r.range(all.len, 1);
        return all[span.start..span.end];
    }

    /// Already packed per owner. Slicing a packed matrix again would select the wrong tiles.
    pub fn pick(r: Rank, parts: []const Weight) !Weight {
        _ = try r.enabled();
        if (parts.len != r.world) return error.InvalidPartition;
        return parts[r.index];
    }
};

pub const View = struct {
    groups: []const Weight = &.{},
    gate: Weight,
    out: Weight,
    fnw: u64,
    ff_gate: Weight,
    up: Weight,
    moe: ?struct { router: Weight, fc1: Weight, fc2: Weight } = null,
    next: ?struct { fnw: u64, q: Weight, kv: Weight } = null,

    fn sources(v: *const View, site: Site) Sources {
        var s: Sources = .{};
        switch (site) {
            .a => {
                for (v.groups) |w| s.lane(w);
                s.lane(v.gate);
                s.lane(v.out);
            },
            .b => {
                s.add(v.fnw);
                if (v.moe) |m| {
                    s.lane(m.router);
                    s.lane(m.fc1);
                }
                s.lane(v.ff_gate);
                s.lane(v.up);
            },
            .c => {
                if (v.moe) |m| s.lane(m.fc2);
                if (v.next) |n| {
                    s.add(n.fnw);
                    s.lane(n.q);
                    s.lane(n.kv);
                }
            },
        }
        return s;
    }
};

const Sources = struct {
    ptrs: [max_sources]u64 = undefined,
    len: usize = 0,
    invalid: bool = false,

    fn add(s: *Sources, p: u64) void {
        if (p == 0 or s.len == max_sources) {
            s.invalid = true;
            return;
        }
        s.ptrs[s.len] = p;
        s.len += 1;
    }

    fn lane(s: *Sources, w: Weight) void {
        if (w.scales != 0) s.add(w.scales);
        s.add(w.codes);
    }
};

/// The bytes of each of `sizes` in order within `limit`, 16-byte multiples, the last one's head, 0 past it.
pub fn take(sizes: []const u64, limit: u64, out: []u64) void {
    var left = limit;
    for (sizes, out) |n, *got| {
        got.* = if (left < 16) 0 else @min(left, n) / 16 * 16;
        left -= got.*;
    }
}

/// Check every source, including those outside the budget, against the starts of this rank's uploads.
pub fn append(gpa: std.mem.Allocator, bufs: []const cuda.DeviceBuffer, view: View, limit: u64, rows: *std.ArrayList([2]i64), spans: *[3]Span) !bool {
    for ([_]Site{ .a, .b, .c }, spans) |site, *sp| {
        sp.* = .{ .at = @intCast(rows.items.len) };
        const src = view.sources(site);
        if (src.invalid) return false;
        var sizes: [max_sources]u64 = undefined;
        for (src.ptrs[0..src.len], sizes[0..src.len]) |p, *n| n.* = for (bufs) |b| {
            if (b.ptr == p and b.len > 0) break b.len;
        } else return false;
        var got: [max_sources]u64 = undefined;
        take(sizes[0..src.len], limit, got[0..src.len]);
        for (src.ptrs[0..src.len], got[0..src.len]) |p, b| if (b > 0) {
            try rows.append(gpa, .{ @intCast(p), @intCast(b) });
            sp.rows += 1;
            sp.bytes += b;
        };
    }
    return true;
}
