//! TF_VERIFY_SINK_AUDIT=1: NaN canaries in sinks and committed KV rows, live pages hashed around each verify step.
const std = @import("std");
const vs = @import("verify_sink.zig");
const Sha256 = std.crypto.hash.sha2.Sha256;

pub const name: [:0]const u8 = "TF_VERIFY_SINK_AUDIT";

/// A quiet NaN whose payload marks the sink: arithmetic that reads it stays NaN.
pub const canary: u32 = 0x7fd5_1a4b;

/// Another quiet NaN, in the KV rows a round commits: one still holding it was never written.
pub const blank: u32 = 0x7fd5_0b1a;

/// The strict reading: unset or 0 off, 1 on; anything else is refused by name.
pub fn enabled(raw: ?[]const u8) error{InvalidEnvironment}!bool {
    return @import("sys").environment.value(bool, name, raw, false);
}

/// The process's setting, read once by an engine that runs the audit.
pub fn fromProcess() error{InvalidEnvironment}!bool {
    return enabled((@import("sys").environment.Process{}).get(name));
}

/// Every live page's digest before a step; a page the round commits rows in is hashed without those rows.
pub const Audit = struct {
    digests: [vs.kinds][][32]u8,
    /// Per pool, one bit per live row: the rows the checked map commits, copied once in `before`.
    committed: [vs.kinds]std.DynamicBitSetUnmanaged,
    armed: bool = false,
    found: vs.Finding = .{},

    pub fn init(a: std.mem.Allocator, pools: *const vs.Pools) !Audit {
        try vs.validate(pools);
        var x: Audit = .{ .digests = undefined, .committed = undefined };
        var made: usize = 0;
        errdefer for (x.digests[0..made], x.committed[0..made]) |d, *c| {
            a.free(d);
            c.deinit(a);
        };
        for (pools, &x.digests, &x.committed) |p, *d, *c| {
            d.* = try a.alloc([32]u8, try p.digests());
            errdefer a.free(d.*);
            c.* = try .initEmpty(a, try p.liveRows());
            made += 1;
        }
        return x;
    }
    pub fn deinit(x: *Audit, a: std.mem.Allocator) void {
        for (x.digests, &x.committed) |d, *c| {
            a.free(d);
            c.deinit(a);
        }
    }

    /// The pools, buffers and this audit's tables agree in size before any byte is read or written.
    fn sized(x: *const Audit, pools: *const vs.Pools, mem: *const [vs.kinds][]f32) vs.Error!void {
        try vs.validate(pools);
        try vs.checkMem(pools, mem);
        for (pools, x.digests, x.committed) |p, d, c| {
            if (d.len != try p.digests() or c.bit_length != try p.liveRows()) return error.VerifySinkBufferSize;
        }
    }

    /// Checks the map, keeps its committed rows, fills each sink and the committed KV rows, then hashes live pages.
    pub fn before(x: *Audit, pools: *const vs.Pools, mem: *const [vs.kinds][]f32, lanes: []const vs.Lane, m: *const vs.Map) vs.Error!void {
        x.armed = false;
        try vs.check(pools, lanes, m, &x.found);
        try x.sized(pools, mem);
        for (pools, &x.committed, 0..) |p, *c, k| {
            c.unsetAll();
            for (m.owner, m.to[k]) |o, t| if (o != null and t.slot != p.sink()) {
                const i = try p.index(t.slot, t.row);
                if (i >= c.bit_length) return error.VerifySinkSlotOutOfPool;
                c.set(i);
            };
        }
        for (pools, mem, x.committed) |p, buf, c| {
            for (0..p.rows) |r| fill(try p.at(buf, p.sink(), @intCast(r)));
            if (p.kind == .recurrent) continue;
            var rows = c.iterator(.{});
            while (rows.next()) |i| @memset(try p.at(buf, @intCast(i / p.rows), @intCast(i % p.rows)), @bitCast(blank));
        }
        for (pools, mem, x.digests, x.committed) |p, buf, d, c| {
            const pages = try p.pages();
            for (0..p.live) |s| for (0..pages) |g| {
                d[try vs.sum(usize, try vs.product(usize, s, pages), g)] = try digest(p, buf, c, @intCast(s), @intCast(g));
            };
        }
        x.armed = true;
    }

    /// Every live page outside the committed rows hashes as before; every committed row holds only finite values.
    pub fn after(x: *Audit, pools: *const vs.Pools, mem: *const [vs.kinds][]f32) vs.Error!void {
        if (!x.armed) return error.VerifySinkNotArmed;
        x.armed = false;
        try x.sized(pools, mem);
        for (pools, mem, x.digests, x.committed) |p, buf, d, c| {
            const pages = try p.pages();
            for (0..p.live) |s| for (0..pages) |g| {
                const now = try digest(p, buf, c, @intCast(s), @intCast(g));
                if (std.mem.eql(u8, &d[try vs.sum(usize, try vs.product(usize, s, pages), g)], &now)) continue;
                x.found = .{ .pool = p.kind, .slot = @intCast(s), .row = try vs.product(u32, @intCast(g), p.page_rows) };
                return error.VerifySinkLiveMutated;
            };
        }
        for (pools, mem, x.committed) |p, buf, c| {
            var rows = c.iterator(.{});
            while (rows.next()) |i| {
                const s: u32 = @intCast(i / p.rows);
                const r: u32 = @intCast(i % p.rows);
                var nan = false;
                var finite = true;
                var unwritten = true;
                for (try p.at(buf, s, r)) |v| {
                    nan = nan or std.math.isNan(v);
                    finite = finite and std.math.isFinite(v);
                    unwritten = unwritten and @as(u32, @bitCast(v)) == blank;
                }
                if (finite) continue;
                x.found = .{ .pool = p.kind, .slot = s, .row = r };
                if (unwritten) return error.VerifySinkRowUnwritten;
                return if (nan) error.VerifySinkCanaryRead else error.VerifySinkNonFinite;
            }
        }
    }
};

fn fill(row: []f32) void {
    @memset(row, @bitCast(canary));
}

/// SHA-256 of page `g` of slot `s`, the rows the audit's committed mask holds left out.
fn digest(p: vs.Pool, buf: []f32, committed: std.DynamicBitSetUnmanaged, s: u32, g: u32) vs.Error![32]u8 {
    var h = Sha256.init(.{});
    const first = try vs.product(u32, g, p.page_rows);
    for (first..@min(try vs.sum(u32, first, p.page_rows), p.rows)) |r| {
        if (committed.isSet(try p.index(s, @intCast(r)))) continue;
        h.update(std.mem.sliceAsBytes(try p.at(buf, s, @intCast(r))));
    }
    return h.finalResult();
}
