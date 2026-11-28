//! Host fixtures for spill concurrency and fault tests; every store has independent filesystem hooks.
const std = @import("std");
const waits = @import("rows_test_wait.zig");
const platform = @import("sys");
const pc = @import("prompt_cache.zig");
const rows = @import("rows_store.zig");
const Fake = @import("rows_fake.zig").Fake;
const rmTree = @import("prompt_imprint_test.zig").rmTree;
pub const a = std.testing.allocator;

pub const Fixture = struct {
    root: []u8,
    f: Fake,
    s: pc.Store,
    r: *rows.Rows,

    pub fn open(tag: []const u8, spill: rows.Spill, synchronous: bool, limit: u64) !*Fixture {
        return sized(tag, spill, synchronous, limit, 0);
    }

    /// A store whose permit also takes one state of `longest` tokens whole (rows.Options.longest).
    pub fn sized(tag: []const u8, spill: rows.Spill, synchronous: bool, limit: u64, longest: u32) !*Fixture {
        return keyed(tag, spill, synchronous, limit, longest, 1, false);
    }

    /// A store keeping `lookahead` tokens past each state; `planned`: keyed by its chunk starts (`f.starts`).
    pub fn keyed(tag: []const u8, spill: rows.Spill, synchronous: bool, limit: u64, longest: u32, lookahead: u32, planned: bool) !*Fixture {
        const x = try a.create(Fixture);
        errdefer a.destroy(x);
        const tmp = if (platform.c.getenv("TMPDIR")) |p| std.mem.span(p) else ".";
        const root = try std.fmt.allocPrint(a, "{s}/tf-rows-{s}-{d}", .{ tmp, tag, platform.c.getpid() });
        errdefer a.free(root);
        x.* = .{ .root = root, .f = .{ .gpa = a, .planned = planned }, .s = undefined, .r = undefined };
        x.s = pc.Store.init(a, x.f.snapshots(), .{ .lookahead = lookahead, .min_prompt = 0, .min_gap = 1, .planned = planned }, 1 << 30);
        x.r = try rows.attach(a, &x.s, .{ .root = root, .identity = 7, .cap = 1 << 30, .floor = 0, .daily = 1 << 30, .lookahead = lookahead, .planned = planned, .spill = spill, .sync_writes = synchronous, .staging_bytes = limit, .longest = longest });
        return x;
    }

    pub fn close(x: *Fixture) void {
        x.s.deinit();
        x.r.deinit();
        rmTree(x.root);
        a.free(x.root);
        a.destroy(x);
    }
    pub fn reopen(x: *Fixture, synchronous: bool) !void {
        x.s.deinit();
        x.r.deinit();
        x.s = pc.Store.init(a, x.f.snapshots(), .{ .lookahead = 1, .min_prompt = 0, .min_gap = 1 }, 1 << 30);
        x.r = try rows.attach(a, &x.s, .{
            .root = x.root,
            .identity = 7,
            .cap = 1 << 30,
            .floor = 0,
            .daily = 1 << 30,
            .lookahead = 1,
            .spill = .evicted,
            .sync_writes = synchronous,
            .staging_bytes = 1 << 20,
        });
    }

    pub fn keep(x: *Fixture, tokens: []const u32, at: u32) !void {
        x.f.prompt = tokens;
        x.f.at = at;
        try std.testing.expect(x.s.keep(tokens, at, null, x.f.starts, x.f.spans));
        if (!x.r.sync_writes and x.r.spill != .evicted) _ = rows.write.step(x.r);
    }

    pub fn settle(x: *Fixture) !void {
        const end = waits.deadline();
        while (x.r.worker) |w| {
            rows.write.reap(x.r);
            if (w.pending() == 0) return;
            if (rows.write.nowNs() >= end) return error.WriterTimedOut;
            rows.write.io.nap();
        }
    }

    /// The engine's idle turns until `states` are on disk: a queued save is staged whenever `ready` says so.
    pub fn idle(x: *Fixture, states: usize) !void {
        const end = waits.deadline();
        while (x.r.states.items.len < states) {
            if (rows.write.nowNs() >= end) return error.WriterTimedOut;
            if (rows.write.ready(x.r)) _ = rows.write.step(x.r) else rows.write.io.nap();
        }
    }
};

pub fn prompt(salt: u32) [1100]u32 {
    var p: [1100]u32 = undefined;
    for (&p, 0..) |*t, i| t.* = @as(u32, @intCast(i)) *% 7919 +% salt;
    return p;
}

pub fn files(dir: [:0]const u8, ext: []const u8) usize {
    const d = platform.c.opendir(dir) orelse return 0;
    defer _ = platform.c.closedir(d);
    var n: usize = 0;
    while (platform.c.readdir(d)) |ent| {
        if (std.mem.endsWith(u8, std.mem.sliceTo(&ent.name, 0), ext)) n += 1;
    }
    return n;
}

pub fn digest(dir: [:0]const u8, name: []const u8) ![32]u8 {
    var buf: [1400]u8 = undefined;
    const path = try std.fmt.bufPrintSentinel(&buf, "{s}/{s}", .{ dir, name }, 0);
    const fd = platform.c.open(path, .{ .ACCMODE = .RDONLY }, @as(platform.c.mode_t, 0));
    if (fd < 0) return error.OpenFailed;
    defer _ = platform.c.close(fd);
    var h = std.crypto.hash.sha2.Sha256.init(.{});
    var bytes: [4096]u8 = undefined;
    while (true) {
        const n = platform.c.read(fd, &bytes, bytes.len);
        if (n < 0) return error.ReadFailed;
        if (n == 0) break;
        h.update(bytes[0..@intCast(n)]);
    }
    return h.finalResult();
}

pub const Gate = struct {
    entered: std.atomic.Value(bool) = .init(false),
    release: std.atomic.Value(bool) = .init(false),
    left: std.atomic.Value(bool) = .init(false),
    mode: enum { good, full, short, sync_failure, first_fails } = .good,
    hold_ns: i128 = 10 * std.time.ns_per_s, // safety bound; timeout controls select hold_ns = 0
    calls: usize = 0,
    sync_entered: std.atomic.Value(bool) = .init(false),
    sync_release: std.atomic.Value(bool) = .init(true),

    pub fn io(g: *Gate) rows.file.IO {
        return .{ .ctx = g, .write = write, .sync = sync };
    }

    /// A gate times out loudly: silently doing I/O would invalidate the blocked-writer schedule.
    fn write(ctx: ?*anyopaque, fd: c_int, bytes: []const u8) !usize {
        const g: *Gate = @ptrCast(@alignCast(ctx.?));
        g.entered.store(true, .release);
        defer g.left.store(true, .release);
        const end = rows.write.nowNs() + g.hold_ns;
        while (!g.release.load(.acquire)) {
            if (rows.write.nowNs() >= end) return error.GateTimedOut;
            rows.write.io.nap();
        }
        g.calls += 1;
        if (g.mode == .full or (g.mode == .first_fails and g.calls == 1)) return error.NoSpaceLeft;
        if (g.mode == .short and g.calls > 1) return 0;
        const n = platform.c.write(fd, bytes.ptr, if (g.mode == .short) @min(bytes.len, 7) else bytes.len);
        if (n < 0) return error.RowsWrite;
        return @intCast(n);
    }

    fn sync(ctx: ?*anyopaque, fd: c_int) !void {
        const g: *Gate = @ptrCast(@alignCast(ctx.?));
        g.sync_entered.store(true, .release);
        const end = rows.write.nowNs() + g.hold_ns;
        while (!g.sync_release.load(.acquire)) {
            if (rows.write.nowNs() >= end) return error.GateTimedOut;
            rows.write.io.nap();
        }
        if (g.mode == .sync_failure) return error.SyncFailed;
        if (platform.c.fsync(fd) != 0) return error.RowsWrite;
    }

    pub fn wait(flag: *std.atomic.Value(bool)) !void {
        const end = waits.deadline();
        while (!flag.load(.acquire)) {
            if (rows.write.nowNs() >= end) return error.GateTimedOut;
            rows.write.io.nap();
        }
    }
};
