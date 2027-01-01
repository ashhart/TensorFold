const std = @import("std");
const cuda = @import("cuda");
const rep = @import("cuda_repetition.zig");
const dev_mod = @import("cuda_repetition_device.zig");
const lanes = @import("lanes");
const a = std.testing.allocator;

test "GLM repetition: the shared FP32 host reference matches a row's staged membership" {
    var h = try rep.History.init(a, 8, &.{ 0, 2 });
    defer h.deinit(a);
    _ = try h.sync(a, &.{ 0, 2, 5 });
    var s = try rep.Stage.init(8);
    defer s.deinit(a);
    try s.add(a, 1, 4, 1.1, &h, &.{ 3, 5, 6 });
    var values = [_]f32{ 1.0, -2.0, 3.0, 0.5, 4.0, -1.0, 6.0, 7.0 };
    try lanes.repetition.apply(a, &values, 1.1, &.{ 0, 2, 5, 3, 5 });
    try std.testing.expectEqual(@as(f32, 1.0) / @as(f32, 1.1), values[0]);
    try std.testing.expectEqual(@as(f32, -2.0), values[1]);
    try std.testing.expectEqual(@as(f32, 3.0) / @as(f32, 1.1), values[2]);
    try std.testing.expectEqual(@as(f32, 4.0), values[4]);
    try std.testing.expectEqual(@as(f32, -1.0) * @as(f32, 1.1), values[5]);
    // row 1's mask is the committed prefix plus the pending row 0 and its own draft, not the later draft
    const mask = s.masks.items[s.words..][0..s.words];
    try std.testing.expect(mask[0] & (1 << 0) != 0 and mask[0] & (1 << 2) != 0 and mask[0] & (1 << 3) != 0);
    try std.testing.expect(mask[0] & (1 << 6) == 0);
}

test "GLM repetition: table installation refuses gapped positions before replacing the installed table" {
    var table: rep.Table = .{};
    try table.set(&.{.{ .slot = 7, .position = 5, .factor = 1.1 }}, 65, 3, 8, 100);
    try std.testing.expectError(error.BadProcessorTable, table.set(&.{
        .{ .slot = 0, .position = 10, .factor = 1.1 },
        .{ .slot = 0, .position = 12, .factor = 1.1 },
    }, 65, 3, 8, 100));
    try std.testing.expectEqual(@as(?usize, 0), try table.find(7, 5, 1));
}

test "GLM repetition: table installation refuses interleaved slot groups" {
    var table: rep.Table = .{};
    try std.testing.expectError(error.BadProcessorTable, table.set(&.{
        .{ .slot = 0, .position = 10, .factor = 1.1 },
        .{ .slot = 1, .position = 10, .factor = 1.1 },
        .{ .slot = 0, .position = 11, .factor = 1.1 },
    }, 65, 3, 8, 100));
}

test "GLM repetition: table installation refuses a factor change within one slot" {
    var table: rep.Table = .{};
    try std.testing.expectError(error.BadProcessorTable, table.set(&.{
        .{ .slot = 0, .position = 10, .factor = 1.1 },
        .{ .slot = 0, .position = 11, .factor = 1.2 },
    }, 65, 3, 8, 100));
}

test "GLM repetition: row prefixes include pending and earlier held drafts without future draft pollution" {
    var h = try rep.History.init(a, 65, &.{ 0, 32 });
    defer h.deinit(a);
    var s = try rep.Stage.init(65);
    defer s.deinit(a);
    try s.add(a, 7, 3, 1.1, &h, &.{ 1, 64, 2 });
    try std.testing.expectEqualSlices(u32, &.{ 3, 1, 0, 3, 1, 1, 7, 1, 1 }, s.masks.items);
    try std.testing.expectEqualSlices(u32, &.{ 1, 1, 0 }, h.bits);
    try std.testing.expectEqual(@as(u32, 3), s.rows[0].position);
    try std.testing.expectEqual(@as(u32, 5), s.rows[2].position);
}

test "GLM repetition: partial acceptance commits actual context and leaves rejected draft absent" {
    var h = try rep.History.init(a, 64, &.{0});
    defer h.deinit(a);
    var s = try rep.Stage.init(64);
    defer s.deinit(a);
    try s.add(a, 0, 2, 2, &h, &.{ 1, 2, 3 });
    _ = try h.sync(a, &.{ 0, 1 });
    s.reset();
    try s.add(a, 0, 3, 2, &h, &.{4});
    try std.testing.expectEqualSlices(u32, &.{ 19, 0 }, s.masks.items);
    try std.testing.expectEqualSlices(u32, &.{ 3, 0 }, h.bits);
}

test "GLM repetition: shortened and replaced committed prefixes rebuild from actual IDs" {
    var h = try rep.History.init(a, 64, &.{ 0, 1, 2 });
    defer h.deinit(a);
    _ = try h.sync(a, &.{ 0, 1, 2, 3 });
    _ = try h.sync(a, &.{0});
    try std.testing.expectEqualSlices(u32, &.{ 1, 0 }, h.bits);
    _ = try h.sync(a, &.{32});
    try std.testing.expectEqualSlices(u32, &.{ 0, 1 }, h.bits);
}

test "GLM repetition: repeated extensions preserve the exact committed prefix" {
    var h = try rep.History.init(a, 96, &.{});
    defer h.deinit(a);

    for ([_]struct { []const u32, usize }{
        .{ &.{}, 0 },
        .{ &.{ 4, 4 }, 2 },
        .{ &.{ 4, 4, 31 }, 1 },
        .{ &.{ 4, 4, 31, 32, 95 }, 2 },
    }) |case| {
        try std.testing.expectEqual(case[1], try h.sync(a, case[0]));
        const prefix = case[0];
        try std.testing.expectEqualSlices(u32, prefix, h.prefix.items);
    }
    try std.testing.expectEqualSlices(u32, &.{ (1 << 4) | (1 << 31), 1, 1 << 31 }, h.bits);

    try std.testing.expectEqual(@as(usize, 1), try h.sync(a, &.{4}));
    try std.testing.expectEqualSlices(u32, &.{4}, h.prefix.items);
    try std.testing.expectEqualSlices(u32, &.{ 1 << 4, 0, 0 }, h.bits);
    try std.testing.expectEqual(@as(usize, 2), try h.sync(a, &.{ 7, 33 }));
    try std.testing.expectEqualSlices(u32, &.{ 7, 33 }, h.prefix.items);
    try std.testing.expectEqualSlices(u32, &.{ 1 << 7, 1 << 1, 0 }, h.bits);
}

test "GLM repetition: mixed slots retain separate masks and factors including identity" {
    var h = try rep.History.init(a, 32, &.{4});
    defer h.deinit(a);
    var s = try rep.Stage.init(32);
    defer s.deinit(a);
    try s.add(a, 0, 2, 1, null, &.{1});
    try s.add(a, 7, 2, 0.5, &h, &.{2});
    try s.add(a, 3, 2, 1, null, &.{3});
    try std.testing.expectEqualSlices(u32, &.{ 0, 20, 0 }, s.masks.items);
    try std.testing.expectEqual(@as(f32, 1), s.rows[0].factor);
    try std.testing.expectEqual(@as(f32, 0.5), s.rows[1].factor);
    try std.testing.expectEqual(@as(usize, 3), s.descriptors().len);
}

test "GLM repetition: identity after active resets same slot and position without stale masks" {
    var h = try rep.History.init(a, 32, &.{4});
    defer h.deinit(a);
    var s = try rep.Stage.init(32);
    defer s.deinit(a);
    try s.add(a, 0, 8, 2, &h, &.{});
    var t: rep.Table = .{};
    try t.set(s.descriptors(), 32, 1, 8, 100);
    try std.testing.expectEqual(@as(?usize, 0), try t.find(0, 8, 1));
    s.reset();
    try s.add(a, 0, 8, 1, null, &.{});
    try t.set(s.descriptors(), 32, 1, 8, 100);
    try std.testing.expectEqual(@as(?usize, null), try t.find(0, 8, 1));
}

test "GLM repetition: wire rejects malformed length geometry slot position factor and duplicate keys" {
    const good = [_]u32{ 7, 100, 0x3f8ccccd, 0 };
    const t = try rep.decode(&good, 1, 65, 3, 8, 1000);
    try std.testing.expectEqual(@as(?usize, 0), try t.find(7, 100, 1));
    try std.testing.expectError(error.BadProcessorTable, rep.decode(good[0..3], 1, 65, 3, 8, 1000));
    try std.testing.expectError(error.BadProcessorTable, rep.decode(&good, 1, 65, 2, 8, 1000));
    try std.testing.expectError(error.BadProcessorTable, rep.decode(&good, 1, 65, 3, 7, 1000));
    try std.testing.expectError(error.BadProcessorTable, rep.decode(&good, 1, 65, 3, 8, 99));
    for ([_]u32{ 0, 0x80000000, 0xbf800000, 0x7f800000, 0x7fc00000 }) |bad| {
        const row = [_]u32{ 0, 1, bad, 0 };
        try std.testing.expectError(error.BadProcessorTable, rep.decode(&row, 1, 65, 3, 8, 1000));
    }
    try std.testing.expectError(error.BadProcessorTable, rep.decode(&(good ++ good), 2, 65, 3, 8, 1000));
    try std.testing.expectError(error.ProcessorPositionMismatch, t.find(7, 101, 1));
    try std.testing.expectError(error.ProcessorPositionMismatch, t.find(7, 100, 2));
    const huge = [_]u32{ 0, 0x80000000, 0x3f800000, 0 };
    try std.testing.expectError(error.BadProcessorTable, rep.decode(&huge, 1, 65, 3, 8, 0xffffffff));
}

test "GLM repetition: invalid token IDs are refused before modifying committed or staged state" {
    try std.testing.expectError(error.InvalidToken, rep.History.init(a, 32, &.{32}));
    var h = try rep.History.init(a, 32, &.{0});
    defer h.deinit(a);
    try std.testing.expectError(error.InvalidToken, h.sync(a, &.{ 0, 32 }));
    try std.testing.expectEqualSlices(u32, &.{1}, h.bits);
    var s = try rep.Stage.init(32);
    defer s.deinit(a);
    try std.testing.expectError(error.InvalidToken, s.add(a, 0, 2, 2, &h, &.{32}));
    try std.testing.expectEqual(@as(usize, 0), s.len);
}

test "GLM repetition: identity table avoids allocating history and membership storage" {
    var s = try rep.Stage.init(100000);
    defer s.deinit(a);
    try s.add(a, 0, 1000000, 1, null, &.{});
    try std.testing.expectEqual(@as(usize, 0), s.masks.capacity);
    try std.testing.expectEqual(@as(usize, 0), s.descriptors().len);
}

test "GLM repetition: eight slots fill a 32 row batch with independent masks and an exact bound" {
    var s = try rep.Stage.init(32);
    defer s.deinit(a);
    const expected = [_]u32{ 0xf0001, 0xf0002, 0xf0004, 0xf0008, 0xf0010, 0xf0020, 0xf0040, 0xf0080 };
    for (0..8) |slot| {
        var h = try rep.History.init(a, 32, &.{@intCast(slot)});
        defer h.deinit(a);
        try s.add(a, @intCast(slot), 10, if (slot % 2 == 0) 1.1 else 0.5, &h, &.{ 16, 17, 18, 19 });
        try std.testing.expectEqual(expected[slot], s.masks.items[slot * 4 + 3]);
    }
    var table: rep.Table = .{};
    try table.set(s.descriptors(), 32, 1, 8, 100);
    for (0..8) |slot| try std.testing.expectEqual(@as(?usize, slot * 4), try table.find(@intCast(slot), 10, 4));
    try std.testing.expectError(error.BadProcessorTable, s.add(a, 8, 10, 1, null, &.{}));
    try std.testing.expectEqual(@as(usize, 32), s.len);
}

test "GLM repetition: forced committed tokens enter history while original prompt membership stays immutable" {
    var h = try rep.History.init(a, 32, &.{ 0, 1 });
    defer h.deinit(a);
    _ = try h.sync(a, &.{ 0, 1, 10 });
    try std.testing.expectEqualSlices(u32, &.{1027}, h.bits);
    try std.testing.expectEqualSlices(u32, &.{3}, h.prompt_bits);
}

test "GLM repetition: device stage reuses persistent pinned buffer and unwinds OOM cleanly" {
    const t = std.testing;
    const R = cuda.abi.Result;
    const Fake = struct {
        var dev_next: u64 = 0x4100_0000;
        var dev_live: usize = 0;
        var host_buf: ?[]align(16) u8 = null;
        var host_allocs: usize = 0;
        var host_live: usize = 0;
        var fail_host: bool = false;
        var event_live: usize = 0;
        var event_syncs: usize = 0;
        var h2d_calls: usize = 0;
        var first_src: usize = 0;
        var last_src: usize = 0;
        var last_factors: [2]f32 = .{ 0, 0 };
        var dev_free_before_host_free: usize = 0;
        fn reset() void {
            dev_next = 0x4100_0000;
            dev_live = 0;
            host_buf = null;
            host_allocs = 0;
            host_live = 0;
            fail_host = false;
            event_live = 0;
            event_syncs = 0;
            h2d_calls = 0;
            first_src = 0;
            last_src = 0;
            last_factors = .{ 0, 0 };
            dev_free_before_host_free = 0;
        }
        fn memAlloc(out: *u64, len: usize) callconv(.c) R {
            out.* = dev_next;
            dev_next += std.mem.alignForward(u64, @max(len, 256), 256);
            dev_live += 1;
            return cuda.abi.success;
        }
        fn memFree(_: u64) callconv(.c) R {
            if (host_live > 0) dev_free_before_host_free += 1;
            dev_live -= 1;
            return cuda.abi.success;
        }
        fn hostAlloc(out: *?*anyopaque, len: usize, _: c_uint) callconv(.c) R {
            if (fail_host) return cuda.abi.error_not_ready;
            const b = t.allocator.alignedAlloc(u8, .@"16", @max(len, 16)) catch return cuda.abi.error_not_ready;
            @memset(b, 0);
            host_buf = b;
            host_allocs += 1;
            host_live += 1;
            out.* = b.ptr;
            return cuda.abi.success;
        }
        fn hostFree(_: ?*anyopaque) callconv(.c) R {
            if (host_buf) |b| t.allocator.free(b);
            host_buf = null;
            host_live -= 1;
            return cuda.abi.success;
        }
        fn evCreate(out: *cuda.abi.Event, _: c_uint) callconv(.c) R {
            event_live += 1;
            out.* = @ptrFromInt(0x6100);
            return cuda.abi.success;
        }
        fn evRecord(_: cuda.abi.Event, _: cuda.abi.Stream) callconv(.c) R {
            return cuda.abi.success;
        }
        fn evSync(_: cuda.abi.Event) callconv(.c) R {
            event_syncs += 1;
            return cuda.abi.success;
        }
        fn evDestroy(_: cuda.abi.Event) callconv(.c) R {
            event_live -= 1;
            return cuda.abi.success;
        }
        fn h2dAsync(_: u64, src: ?*const anyopaque, len: usize, _: cuda.abi.Stream) callconv(.c) R {
            h2d_calls += 1;
            last_src = @intFromPtr(src.?);
            if (first_src == 0) first_src = last_src;
            const bytes = @as([*]const u8, @ptrCast(src.?))[0..len];
            @memcpy(std.mem.sliceAsBytes(&last_factors)[0..@min(len, 8)], bytes[0..@min(len, 8)]);
            return cuda.abi.success;
        }
    };
    const prev = cuda.copy_source.current();
    cuda.copy_source.setCurrent(@ptrFromInt(0x6118));
    defer cuda.copy_source.setCurrent(prev);
    Fake.reset();
    var d: cuda.Driver = .{ .lib = undefined, .api = undefined };
    d.api.cuMemAlloc_v2 = Fake.memAlloc;
    d.api.cuMemFree_v2 = Fake.memFree;
    d.api.cuMemHostAlloc = Fake.hostAlloc;
    d.api.cuMemFreeHost = Fake.hostFree;
    d.api.cuEventCreate = Fake.evCreate;
    d.api.cuEventRecord = Fake.evRecord;
    d.api.cuEventSynchronize = Fake.evSync;
    d.api.cuEventDestroy_v2 = Fake.evDestroy;
    d.api.cuMemcpyHtoDAsync_v2 = Fake.h2dAsync;
    const stream = cuda.Stream.borrowed(&d, @ptrFromInt(0x62));

    // Empty table allocates nothing on device or host.
    var p: dev_mod.Device = .{};
    try p.prepare(&d, stream, .{}, 4);
    try t.expectEqual(@as(usize, 0), Fake.dev_live);
    try t.expectEqual(@as(usize, 0), Fake.host_allocs);

    // OOM on pinned stage unwinds both masks and factors buffers with zero leaks.
    var active: rep.Table = .{};
    try active.set(&.{
        .{ .slot = 0, .position = 10, .factor = 1.25 },
        .{ .slot = 1, .position = 20, .factor = 0.75 },
    }, 64, 2, 8, 100);
    Fake.fail_host = true;
    try t.expectError(error.NotReady, p.prepare(&d, stream, active, 2));
    try t.expectEqual(@as(usize, 0), Fake.dev_live);
    try t.expectEqual(@as(usize, 0), Fake.host_live);
    try t.expect(p.masks == null and p.factors == null and p.stage == null);

    // Three active steps reuse the single persistent pinned buffer and drain before device free.
    Fake.fail_host = false;
    for (0..3) |step| {
        const f0: f32 = 1.1 + @as(f32, @floatFromInt(step)) * 0.1;
        var tbl: rep.Table = .{};
        try tbl.set(&.{
            .{ .slot = 0, .position = @intCast(10 + step), .factor = f0 },
            .{ .slot = 1, .position = @intCast(20 + step), .factor = 0.5 },
        }, 64, 2, 8, 100);
        try p.prepare(&d, stream, tbl, 2);
        try t.expectEqual(f0, Fake.last_factors[0]);
        try t.expectEqual(@as(f32, 0.5), Fake.last_factors[1]);
    }
    try t.expectEqual(@as(usize, 2), Fake.dev_live);
    try t.expectEqual(@as(usize, 1), Fake.host_allocs);
    try t.expectEqual(@as(usize, 3), Fake.h2d_calls);
    try t.expectEqual(@as(usize, 2), Fake.event_syncs);
    try t.expectEqual(Fake.first_src, Fake.last_src);
    p.deinit();
    try t.expectEqual(@as(usize, 3), Fake.event_syncs);
    try t.expectEqual(@as(usize, 0), Fake.dev_free_before_host_free);
    try t.expectEqual(@as(usize, 0), Fake.dev_live);
    try t.expectEqual(@as(usize, 0), Fake.host_live);
    try t.expectEqual(@as(usize, 0), Fake.event_live);
}
