//! Prompt passes and shared forwards past 16 and 32 streams: backend widths kept, each stream's tokens its solo run's.
const std = @import("std");
const Engine = @import("engine.zig").Engine;
const Config = @import("config.zig").Config;
const legacy_streams = @import("config.zig").legacy_streams;
const fake = @import("fake.zig");
const sm = @import("stream.zig");
const be = @import("backend.zig");
const t = std.testing;
const gpa = t.allocator;

const counts = [_]usize{ 1, 16, 32, 64, 128 };

fn prompt(buf: *[6]u32, i: usize) []const u32 {
    buf.* = .{ 3, 1, 4, 1, @intCast(5 + i % 90), @intCast(i / 90) };
    return buf;
}

/// Stream `i` run alone on its own engine: the reference every concurrent run must equal token for token.
fn solo(i: usize, max_new: u32) ![]u32 {
    var cfg = try Config.init(gpa, .{ .exact_width = 1, .plain_share = true, .hidden_rows = true }, 1, 0);
    defer cfg.deinit(gpa);
    var target: fake.Fake = .{ .gpa = gpa };
    defer target.deinit();
    var clock: fake.FixedClock = .{};
    var e = Engine.init(gpa, &cfg, target.backend(), clock.clock());
    defer e.deinit();
    var buf: [6]u32 = undefined;
    var s = try sm.Stream.init(gpa, .{ .id = "solo", .prompt = prompt(&buf, i), .max_new = max_new, .eos = &.{} });
    defer s.deinit(gpa);
    try e.addStream(&s);
    while (e.activeCount() > 0) try e.step();
    return gpa.dupe(u32, s.emitted());
}

/// Streams end only at their count (no end token), so every stream stays live for the whole run.
const Shape = struct { width: u32 = 0, admitted: u32 = 0, rows: u32 = 256, max_streams: u32 = 0 };

const Seen = struct { passes: usize, streams: usize, widest: usize };

/// `n` streams added together through `addStreams` and served to the end; each must equal its solo run.
fn together(n: usize, shape: Shape, refs: []const []const u32) !Seen {
    var cfg = try Config.init(gpa, .{ .exact_width = 1, .plain_share = true, .hidden_rows = true, .batch_rows = shape.rows, .max_streams = shape.max_streams }, 1, 0);
    defer cfg.deinit(gpa);
    var target: fake.Fake = .{ .gpa = gpa };
    defer target.deinit();
    var backend = target.batched();
    var vt = backend.vtable.*;
    vt.many_streams = shape.width;
    backend.vtable = &vt;
    var clock: fake.FixedClock = .{};
    var e = Engine.init(gpa, &cfg, backend, clock.clock());
    defer e.deinit();
    e.admitted = shape.admitted;
    const bufs = try gpa.alloc([6]u32, n);
    defer gpa.free(bufs);
    const streams = try gpa.alloc(sm.Stream, n);
    defer gpa.free(streams);
    const ptrs = try gpa.alloc(*sm.Stream, n);
    defer gpa.free(ptrs);
    const errs = try gpa.alloc(?anyerror, n);
    defer gpa.free(errs);
    const done = try gpa.alloc(bool, n);
    defer gpa.free(done);
    var made: usize = 0;
    defer for (streams[0..made]) |*s| s.deinit(gpa);
    for (streams, ptrs, bufs, 0..) |*s, *p, *b, i| {
        s.* = try sm.Stream.init(gpa, .{ .id = "s", .prompt = prompt(b, i), .max_new = @intCast(refs[i].len), .eos = &.{} });
        made += 1;
        p.* = s;
    }
    e.addStreams(ptrs, errs, done);
    for (errs, done) |err, d| {
        if (err) |x| return x;
        try t.expect(d);
    }
    var widest: usize = 0;
    while (e.activeCount() > 0) {
        try e.step();
        widest = @max(widest, target.last_rows);
    }
    for (streams, refs) |*s, want| try t.expectEqualSlices(u32, want, s.emitted());
    return .{ .passes = target.many_passes, .streams = target.many_streams, .widest = widest };
}

fn references(n: usize) ![][]u32 {
    const refs = try gpa.alloc([]u32, n);
    for (refs, 0..) |*r, i| r.* = try solo(i, @intCast(6 + i % 5));
    return refs;
}

fn free(refs: [][]u32) void {
    for (refs) |r| gpa.free(r);
    gpa.free(refs);
}

test "unbounded streams: 1 to 128 prompts in one pass when the backend names no width, tokens equal solo runs" {
    for (counts) |n| {
        const refs = try references(n);
        defer free(refs);
        const seen = try together(n, .{}, refs);
        try t.expectEqual(@as(usize, if (n < 2) 0 else 1), seen.passes);
        try t.expectEqual(if (n < 2) 0 else n, seen.streams);
    }
}

test "unbounded streams: a backend's own width cuts the prompts into its passes, none past it, tokens unchanged" {
    for ([_]u32{ 16, 5 }) |width| for (counts) |n| {
        const refs = try references(n);
        defer free(refs);
        const seen = try together(n, .{ .width = width }, refs);
        const full = n / width;
        const tail = n % width;
        try t.expectEqual(full + @intFromBool(tail >= 2), seen.passes); // a lone remainder goes alone
        try t.expectEqual(full * width + if (tail >= 2) tail else 0, seen.streams);
    };
}

test "unbounded streams: a shared forward takes the host's admitted streams within the backend's rows" {
    const refs = try references(128);
    defer free(refs);
    try t.expectEqual(@as(usize, legacy_streams), (try together(128, .{}, refs)).widest); // as before
    try t.expectEqual(@as(usize, 128), (try together(128, .{ .admitted = 128 }, refs)).widest);
    try t.expectEqual(@as(usize, 64), (try together(128, .{ .admitted = 128, .rows = 64 }, refs)).widest);
    try t.expectEqual(@as(usize, 40), (try together(128, .{ .admitted = 128, .max_streams = 40 }, refs)).widest);
    try t.expectEqual(@as(usize, legacy_streams), (try together(128, .{ .admitted = 20 }, refs)).widest); // 64 floor
    for ([_]usize{ 1, 16 }) |n| try t.expectEqual(n, (try together(n, .{ .admitted = @intCast(n) }, refs[0..n])).widest);
}

test "unbounded streams: 33 to 64 streams run in one legacy shared forward, bit-identical to solo" {
    try t.expectEqual(@as(u32, 64), legacy_streams);
    for ([_]usize{ 33, 48, 64 }) |n| {
        const refs = try references(n);
        defer free(refs);
        const seen = try together(n, .{}, refs);
        try t.expectEqual(n, seen.widest);
    }
}

test "unbounded streams: streamsAtOnce keeps a named count, else the admitted count within rows, 64 at least" {
    var cfg = try Config.init(gpa, .{ .exact_width = 8, .hidden_rows = true, .batch_rows = 512 }, 8, 7);
    defer cfg.deinit(gpa);
    try t.expectEqual(legacy_streams, cfg.batch_streams); // as main derives it
    try t.expect(cfg.host_streams);
    for ([_][2]u32{ .{ 0, 64 }, .{ 1, 64 }, .{ 16, 64 }, .{ 32, 64 }, .{ 33, 64 }, .{ 64, 64 }, .{ 65, 65 }, .{ 128, 128 }, .{ 5000, 512 } }) |c| try t.expectEqual(c[1], cfg.streamsAtOnce(c[0]));
    var named = try Config.init(gpa, .{ .exact_width = 8, .hidden_rows = true, .batch_rows = 512, .max_streams = 6 }, 8, 7);
    defer named.deinit(gpa);
    try t.expectEqual(@as(u32, 6), named.streamsAtOnce(128));
    var lone = try Config.init(gpa, .{ .exact_width = 1 }, 1, 0);
    defer lone.deinit(gpa);
    try t.expectEqual(@as(u32, 1), lone.streamsAtOnce(128));
}

test "unbounded streams: a backend out of room past a pass refuses it, each stream then goes alone, none leaked" {
    var cfg = try Config.init(gpa, .{ .exact_width = 1, .plain_share = true, .hidden_rows = true }, 1, 0);
    defer cfg.deinit(gpa);
    var target: fake.Fake = .{ .gpa = gpa, .memory_lanes = 20 }; // no room past 20 live lanes
    defer target.deinit();
    var backend = target.batched();
    var vt = backend.vtable.*;
    vt.many_streams = 16;
    backend.vtable = &vt;
    var clock: fake.FixedClock = .{};
    var e = Engine.init(gpa, &cfg, backend, clock.clock());
    defer e.deinit();
    var bufs: [40][6]u32 = undefined;
    var streams: [40]sm.Stream = undefined;
    var ptrs: [40]*sm.Stream = undefined;
    for (&streams, &ptrs, &bufs, 0..) |*s, *p, *b, i| {
        s.* = try sm.Stream.init(gpa, .{ .id = "s", .prompt = prompt(b, i), .max_new = 4, .eos = &.{} });
        p.* = s;
    }
    defer for (&streams) |*s| s.deinit(gpa);
    var errs: [40]?anyerror = undefined;
    var done: [40]bool = undefined;
    e.addStreams(&ptrs, &errs, &done);
    try t.expectEqual(@as(usize, 1), target.many_passes); // the first 16 together; the next pass would pass 20
    for (errs, done, 0..) |err, d, i| {
        if (i < 20) {
            try t.expect(d and err == null);
        } else try t.expectEqual(@as(?anyerror, error.LaneMemory), err);
    }
    while (e.activeCount() > 0) try e.step();
    for (streams[0..20], 0..) |*s, i| {
        const want = try solo(i, 4);
        defer gpa.free(want);
        try t.expectEqualSlices(u32, want, s.emitted());
    }
}
