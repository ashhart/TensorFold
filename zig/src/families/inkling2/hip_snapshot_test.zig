//! Inkling 2 HIP snapshots on gfx1151/gfx942: byte-exact saved and restored state.
const std = @import("std");
const hip = @import("hip");
const family = @import("inkling2_family");
const config = family.config;
const loop = family.loop;
const snapshot = @import("hip_snapshot.zig");
const engine = @import("hip_engine.zig");
const host = @import("hip_engine_test.zig");
const config_test = family.config_test;
const t = std.testing;

const Gpu = struct {
    r: hip.Runtime,
    ctx: hip.Context,
    s: hip.Stream,

    fn open(g: *Gpu) !void {
        g.r = try hip.Runtime.open();
        errdefer g.r.close();
        var buf: [64]u8 = undefined;
        const arch = try hip.Device.archName(&g.r, 0, &buf);
        if (!(hip.caps.compatible("gfx1151", arch) or hip.caps.compatible("gfx942", arch))) {
            std.debug.print("device 0 is {s}, not gfx1151 or gfx942\n", .{arch});
            return error.UnsupportedArchitecture;
        }
        g.ctx = try hip.Context.init(&g.r, 0);
        errdefer g.ctx.deinit();
        g.s = try hip.Stream.init(&g.r);
    }

    fn close(g: *Gpu) void {
        g.s.deinit();
        g.ctx.deinit();
        g.r.close();
    }
};

/// A slot's whole cache on the host.
fn download(gpa: std.mem.Allocator, slot: hip.DeviceBuffer) ![]u8 {
    const out = try gpa.alloc(u8, slot.len);
    errdefer gpa.free(out);
    try slot.download(0, out);
    return out;
}

/// What the snapshot buffer must hold: the walk's pieces gathered from the slot's bytes on the host.
const Gather = struct {
    cache: []const u8,
    out: []u8,

    pub fn piece(g: *Gather, p: snapshot.Piece) !void {
        @memcpy(g.out[@intCast(p.saved)..][0..@intCast(p.len)], g.cache[@intCast(p.slot)..][0..@intCast(p.len)]);
    }
};

/// A seeded slot at `context` saved at each `at`, restored in place and into capacity `other`; whole caches compared.
fn roundTrip(g: *Gpu, json: []const u8, context: u32, other: u32, ats: []const u32) !void {
    const gpa = std.heap.page_allocator;
    var shape: host.Shape = undefined;
    try shape.init(json);
    defer shape.deinit();
    var a = try engine.Model.init(gpa, &g.r, g.s, &shape.w, context);
    defer a.deinit();
    var b = try engine.Model.init(gpa, &g.r, g.s, &shape.w, other);
    defer b.deinit();
    const c = &shape.w.c.text;
    const p = &shape.w.p;
    // a fresh slot holds its site table and zeroed conv states
    {
        const fresh = try download(gpa, a.slots[0].cache);
        defer gpa.free(fresh);
        const conv0: usize = @intCast(a.layout.at(0).conv_offset);
        for (fresh[conv0..]) |x| try t.expectEqual(@as(u8, 0), x);
        const sites = try gpa.alloc(u8, a.slots[0].sites.len);
        defer gpa.free(sites);
        try a.slots[0].sites.download(0, sites);
        const table = std.mem.bytesAsSlice(engine.RewindSite, @as([]align(8) u8, @alignCast(sites)));
        try t.expectEqual(@as(usize, p.n_visits * 4), table.len);
        try t.expectEqual(a.slots[0].cache.base() + conv0, table[0].state);
        try t.expectEqual(a.slots[0].cache.base() + a.layout.at(p.n_visits - 1).conv_offset + 3 * (2 * @as(u64, c.local.kv * c.local.dim) + c.hidden) * 4, table[p.n_visits * 4 - 1].state);
    }
    const original = try gpa.alloc(u8, a.slots[0].cache.len);
    defer gpa.free(original);
    host.pattern(original, 0x1151 ^ @as(u64, context));
    try a.slots[0].cache.upload(0, original);
    const want = try gpa.alloc(u8, original.len);
    defer gpa.free(want);
    for (ats) |at| {
        const saved = try a.save(g.s, at);
        defer a.drop(g.s, saved);
        try g.s.synchronize();
        // the snapshot holds exactly the walk's pieces of the seeded slot
        const snap = try gpa.alloc(u8, @intCast(a.snapshotBytes(at)));
        defer gpa.free(snap);
        try saved.buf.download(0, snap);
        @memset(want[0..snap.len], 0);
        var gather: Gather = .{ .cache = original, .out = want[0..snap.len] };
        try t.expectEqual(@as(u64, snap.len), try snapshot.walk(c, p, &a.layout, at, &gather));
        try t.expectEqualSlices(u8, want[0..snap.len], snap);
        // clobbered, then restored: the kept rows and conv states come back, every other byte stays clobbered
        try a.slots[0].cache.fill8Async(0xa5, g.s);
        try a.restore(g.s, saved);
        try g.s.synchronize();
        const back = try download(gpa, a.slots[0].cache);
        defer gpa.free(back);
        @memset(want, 0xa5);
        host.restoredReference(c, p, &a.layout, original, &a.layout, want, at);
        try t.expectEqualSlices(u8, want, back);
        try a.slots[0].cache.upload(0, original);
        if (at > other) {
            try t.expectError(error.BadLoopSnapshot, b.restore(g.s, saved));
            continue;
        }
        // another capacity: each position lands at its own ring row there
        const before = try gpa.alloc(u8, b.slots[0].cache.len);
        defer gpa.free(before);
        host.pattern(before, 0x5b ^ @as(u64, at));
        try b.slots[0].cache.upload(0, before);
        try b.restore(g.s, saved);
        try g.s.synchronize();
        const there = try download(gpa, b.slots[0].cache);
        defer gpa.free(there);
        const want_b = try gpa.dupe(u8, before);
        defer gpa.free(want_b);
        host.restoredReference(c, p, &a.layout, original, &b.layout, want_b, at);
        try t.expectEqualSlices(u8, want_b, there);
    }
}

test "inkling2 hip snapshots on gfx1151: tiny-inkling2-mini's shapes, in place and at another capacity" {
    var g: Gpu = undefined;
    try g.open();
    defer g.close();
    // sliding rings of 2,176 positions at both capacities; global rings of 8,192 and 4,096
    try roundTrip(&g, config_test.tiny_mini, 8192, 4096, &.{ 1, 127, 128, 2176 + 50, 4096, 8192 });
}

test "inkling2 hip snapshots on gfx1151: Mini's shapes on synthetic slots, in place and at another capacity" {
    var g: Gpu = undefined;
    try g.open();
    defer g.close();
    // sliding rings of 3,072 positions; global rings of 4,096 and 3,584
    try roundTrip(&g, config_test.mini, 4096, 3584, &.{ 1, 1023, 3072 + 100, 4096 });
}
