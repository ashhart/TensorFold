//! Mock-runtime checks for shape-compatible prefill and off-grid snapshot callbacks.
const std = @import("std");
const lanes = @import("lanes");
const serve = @import("hip_serve");
const pc = @import("engine_api").prompt_cache;
const Hip = @import("lanes.zig").Hip;
const expect = std.testing.expect;
const eq = std.testing.expectEqual;
const alloc = std.testing.allocator;

pub fn extension(h: *Hip) !void {
    const e = h.e;
    const b = h.backend();
    const k = h.offer().kept.?;
    const ids: [17]u32 = @splat(7);
    var src = try lanes.Stream.init(alloc, .{ .id = "prime", .prompt = ids[0..16], .max_new = 1 });
    defer src.deinit(alloc);
    while (src.fill_at.load(.acquire) < 15) try expect(!try b.vtable.prefill_step.?(b.ptr, &src, 0));
    const saved = try k.save(k.ctx, &src, 15);
    defer k.drop(k.ctx, saved);
    b.release(&src);
    for ([_]usize{ 16, 17 }) |n| {
        var s = try lanes.Stream.init(alloc, .{
            .id = "copy",
            .prompt = ids[0..n],
            .max_new = 1,
            .reuse = .{ .saved = saved, .at = 15 },
        });
        defer s.deinit(alloc);
        try b.prefill(&s);
        defer b.release(&s);
        try eq(@as(usize, if (n == 16) 15 else 0), s.cached);
        try expect(s.reuse_failed == (n == 17));
        if (n == 17) try expect(s.reuse_error.? == error.IncompatiblePromptChunk);
        try eq(n, e.cache.streams[0].pos);
    }
    var split = try lanes.Stream.init(alloc, .{ .id = "split", .prompt = ids[0..16], .chunks = &.{3}, .max_new = 1, .reuse = .{ .saved = saved, .at = 15 } });
    defer split.deinit(alloc);
    defer b.release(&split);
    for ([_]u32{ 3, 7, 11, 15 }) |at| {
        try expect(!try b.vtable.prefill_step.?(b.ptr, &split, 0));
        try eq(at, split.fill_at.load(.acquire));
    }
    try expect(split.reuse_failed and split.cached == 0);
    try std.testing.expectError(error.IncompatiblePromptChunk, k.save(k.ctx, &split, 15));
}

pub fn marks(h: *Hip) !void {
    const b = h.backend();
    const ids: [17]u32 = @splat(7);
    var s = try lanes.Stream.init(alloc, .{ .id = "marks", .prompt = &ids, .max_new = 1, .reuse = .{ .marks = &.{ 3, 15, 16 } } });
    defer s.deinit(alloc);
    defer b.release(&s);
    for ([_]u32{ 4, 8, 12, 16, 17 }) |at| {
        try expect((try b.vtable.prefill_step.?(b.ptr, &s, 0)) == (at == 17));
        try eq(at, s.fill_at.load(.acquire));
    }
}

const Capture = struct {
    h: *Hip,
    k: serve.Kept,
    seen: u32 = 0,
    saved: ?pc.Saved = null,
    failed: ?anyerror = null,

    fn at(ptr: *anyopaque, s: *lanes.Stream, mark: u32) void {
        const c: *Capture = @ptrCast(@alignCast(ptr));
        c.run(s, mark) catch |err| {
            c.failed = err;
        };
    }

    fn run(c: *Capture, s: *lanes.Stream, mark: u32) !void {
        const cache = &c.h.e.cache;
        const slot = try c.h.find(s);
        try eq(mark, cache.streams[slot.id].pos);
        c.seen += 1;
        if (mark == 17) c.saved = try c.k.save(c.k.ctx, s, mark);
        // A temporary pass may overwrite recurrent state. Poison both planes to check rollback.
        for (cache.layout.gdp) |g| {
            try cache.storage.device.upload(g.S.off, &.{0x5a});
            try cache.storage.device.upload(g.conv.off, &.{0xa5});
        }
    }
};

pub fn interior(h: *Hip) !void {
    const e = h.e;
    const b = h.backend();
    var c: Capture = .{ .h = h, .k = h.offer().kept.? };
    defer if (c.saved) |v| c.k.drop(c.k.ctx, v);
    const ids: [24]u32 = @splat(7);
    var s = try lanes.Stream.init(alloc, .{
        .id = "off-grid",
        .prompt = &ids,
        .max_new = 1,
        .reuse = .{ .marks = &.{ 2, 17 }, .hook = .{ .ptr = &c, .at = Capture.at } },
    });
    defer s.deinit(alloc);
    for ([_]u32{ 4, 8, 12, 16, 20, 23, 24 }) |at| {
        try expect((try b.vtable.prefill_step.?(b.ptr, &s, 0)) == (at == 24));
        try eq(at, s.fill_at.load(.acquire));
        if (c.failed) |err| return err;
    }
    try eq(2, c.seen);
    try expect(c.saved != null);
    try eq(if (e.depth > 0) @as(u32, 23) else 0, e.cache.streams[0].mtp_pos);
    for (e.cache.layout.gdp) |g| {
        var byte: [1]u8 = undefined;
        try e.cache.storage.device.download(g.S.off, &byte);
        try eq(0, byte[0]);
        try e.cache.storage.device.download(g.conv.off, &byte);
        try eq(0, byte[0]);
    }
    b.release(&s);
    var hit = try lanes.Stream.init(alloc, .{
        .id = "interior-hit",
        .prompt = ids[0..18],
        .max_new = 1,
        .reuse = .{ .saved = c.saved, .at = 17 },
    });
    defer hit.deinit(alloc);
    defer b.release(&hit);
    try b.prefill(&hit);
    try eq(17, hit.cached);
    try eq(18, e.cache.streams[0].pos);
    try eq(if (e.depth > 0) @as(u32, 17) else 0, e.cache.streams[0].mtp_pos);
}
