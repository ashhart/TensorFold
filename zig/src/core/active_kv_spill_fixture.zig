//! Canonical-image fixture with independent clock and per-store disk-thread probes.
const std = @import("std");
pub const t = std.testing;
pub const pc = @import("prompt_cache.zig");
pub const rows = @import("rows_store.zig");
const platform = @import("sys");
pub const fx = @import("rows_async_fixture.zig");
pub const Fake = @import("rows_fake.zig").Fake;
const a = t.allocator;
pub const Clock = struct {
    pub var tick: std.atomic.Value(i64) = .init(100000);
    pub fn now() ?i64 {
        return tick.load(.acquire);
    }
};
pub const Probe = struct {
    main: std.Thread.Id,
    on_engine: std.atomic.Value(usize) = .init(0),
    entered: std.atomic.Value(bool) = .init(false),
    block: std.atomic.Value(bool) = .init(false),
    allow: std.atomic.Value(bool) = .init(false),
    syncs: std.atomic.Value(u32) = .init(0),
    fail_at: std.atomic.Value(u32) = .init(0),
    fail_sync: std.atomic.Value(bool) = .init(false),
    fail_unlink: std.atomic.Value(bool) = .init(false),
    pub var current: *Probe = undefined;
    pub fn free(ctx: ?*anyopaque, _: [:0]const u8) ?u64 {
        const p: *Probe = @ptrCast(@alignCast(ctx.?));
        if (std.Thread.getCurrentId() == p.main) _ = p.on_engine.fetchAdd(1, .monotonic);
        p.entered.store(true, .release);
        if (std.Thread.getCurrentId() != p.main) while (p.block.load(.acquire) and !p.allow.load(.acquire)) {
            std.Thread.yield() catch {};
        };
        return std.math.maxInt(u64);
    }
    pub fn oldFree(dir: [:0]const u8) ?u64 {
        return free(current, dir);
    }
    pub fn unlink(ctx: ?*anyopaque, path: [:0]const u8) !void {
        const p: *Probe = @ptrCast(@alignCast(ctx.?));
        if (std.Thread.getCurrentId() == p.main) _ = p.on_engine.fetchAdd(1, .monotonic);
        if (p.fail_unlink.load(.acquire)) return error.PlantedUnlink;
        return @import("rows_file.zig").IO.unlinkDefault(null, path);
    }
    pub fn sync(ctx: ?*anyopaque, fd: c_int) !void {
        const p: *Probe = @ptrCast(@alignCast(ctx.?));
        if (std.Thread.getCurrentId() == p.main) _ = p.on_engine.fetchAdd(1, .monotonic);
        const n = p.syncs.fetchAdd(1, .acq_rel) + 1;
        if (p.fail_sync.load(.acquire) or p.fail_at.load(.acquire) == n) return error.PlantedSync;
        if (platform.c.fsync(fd) != 0) return error.RowsSync;
    }
};
pub const Fixture = struct {
    probe: Probe,
    root: []u8,
    f: Fake,
    s: pc.Store,
    r: *rows.Rows,
    pub fn open(tag: []const u8, cap: u64) !*Fixture {
        Clock.tick.store(100000, .release);
        const x = try a.create(Fixture);
        errdefer a.destroy(x);
        const root = try std.fmt.allocPrint(a, "/tmp/tf-active-cache-{s}-{d}", .{ tag, platform.c.getpid() });
        errdefer a.free(root);
        x.* = .{ .probe = .{ .main = std.Thread.getCurrentId() }, .root = root, .f = .{ .gpa = a }, .s = undefined, .r = undefined };
        Probe.current = &x.probe;
        x.s = pc.Store.init(a, x.f.snapshots(), .{ .lookahead = 1, .min_prompt = 0, .min_gap = 1 }, 1 << 26);
        var o: rows.Options = .{ .root = root, .identity = 871, .cap = cap, .floor = 0, .daily = 1 << 30, .spill = .evicted, .lookahead = 1, .staging_bytes = 1 << 22 };
        if (comptime @hasField(rows.Options, "eviction")) o.eviction = .{ .ctx = &x.probe, .free = Probe.free, .clock = Clock.now, .wait_lock = true, .io = .{ .ctx = &x.probe, .sync = Probe.sync, .unlink = Probe.unlink } };
        x.r = try rows.attach(a, &x.s, o);
        x.r.admission.free = Probe.oldFree;
        x.r.file_io = .{ .ctx = &x.probe, .sync = Probe.sync };
        return x;
    }
    pub fn close(x: *Fixture) void {
        x.probe.allow.store(true, .release);
        x.s.deinit();
        x.r.deinit();
        @import("prompt_imprint_test.zig").rmTree(x.root);
        a.free(x.root);
        a.destroy(x);
    }
    pub fn keep(x: *Fixture, tokens: []const u32, at: u32) !void {
        x.f.prompt = tokens;
        x.f.at = at;
        try t.expect(x.s.keep(tokens, at, null, x.f.starts, x.f.spans));
    }
};
pub fn wait(ctx: anytype, comptime ready: fn (@TypeOf(ctx)) bool) !void {
    const deadline = std.Io.Clock.awake.now(t.io).toNanoseconds() + 5 * std.time.ns_per_s;
    while (!ready(ctx)) {
        if (std.Io.Clock.awake.now(t.io).toNanoseconds() > deadline) return error.SpillTimedOut;
        try std.Io.sleep(t.io, .fromMilliseconds(1), .awake);
    }
}
