//! Actual Muse cache allocation requests versus admission, with device allocation/fill recording only.
const std = @import("std");
const cuda = @import("cuda");
const fwd = @import("forward.zig");
const load = @import("load.zig");
const admission = @import("admission.zig");

test "Muse admission: actual cache allocations fit the chosen count and arena reservation" {
    const Record = struct {
        bytes: u64 = 0,
        next: u64 = 1 << 32,
        fn alloc(ptr: *anyopaque, len: usize) ?u64 {
            const r: *@This() = @ptrCast(@alignCast(ptr));
            r.bytes += len;
            r.next += len;
            return r.next;
        }
        fn free(_: *anyopaque, _: u64) bool {
            return true;
        }
        fn fill(_: u64, _: u8, _: usize) callconv(.c) c_int {
            return 0;
        }
    };
    var record: Record = .{};
    const before = cuda.memory.currentHook();
    cuda.memory.setHook(.{ .ctx = &record, .alloc = Record.alloc, .free = Record.free });
    defer cuda.memory.setHook(before);
    var driver: cuda.Driver = undefined;
    driver.api.cuMemsetD8_v2 = Record.fill;
    var layers: [62]load.Layer = undefined;
    var w: load.Weights = undefined;
    w.layers = &layers;
    w.cfg.kv_heads = 8;
    w.cfg.head_dim = 64;
    @memset(&w.cfg.full, false);
    @memset(w.cfg.full[0..16], true);
    var model: fwd.Model = undefined;
    model.w = &w;
    model.gpa = std.testing.allocator;
    model.context = 131072;
    model.ring = 2176;
    model.kv_bytes = 0;
    model.arena = .{ .d = &driver, .gpa = std.testing.allocator };
    defer model.arena.deinit();
    model.kc = try std.testing.allocator.alloc(u64, 62);
    defer std.testing.allocator.free(model.kc);
    model.vc = try std.testing.allocator.alloc(u64, 62);
    defer std.testing.allocator.free(model.vc);
    const Plan = struct {
        m: *fwd.Model,
        pub fn bytes(p: *@This(), n: usize) !u64 {
            return p.m.cacheReservation(n);
        }
        pub fn agree(_: *@This(), n: usize) !usize {
            return n;
        }
        pub fn allocate(p: *@This(), n: usize) !void {
            try p.m.allocateCaches(n);
        }
    };
    var p: Plan = .{ .m = &model };
    const room: u64 = 20 << 30;
    const n = try admission.finish(&p, room, 32, false);
    try std.testing.expectEqual(@as(usize, 4), n);
    const payload = n * (16 * 131072 + 46 * 2176) * 2 * 8 * 64 * 2;
    try std.testing.expectEqual(payload, model.kv_bytes);
    try std.testing.expectEqual(record.bytes, model.arena.reserved());
    try std.testing.expect(record.bytes <= room);
}

test "Muse admission: failed state lists stay empty for the owned drafter cleanup" {
    const Drafter = @import("dflash2.zig").Drafter;
    const Layer = @import("dflash2.zig").DLayer;
    for (0..3) |at| {
        var failing = std.testing.FailingAllocator.init(std.testing.allocator, .{ .fail_index = at });
        var model: fwd.Model = undefined;
        model.slots = 1;
        var layers: [1]Layer = undefined;
        var dr: Drafter = undefined;
        dr.gpa = failing.allocator();
        dr.m = &model;
        dr.c.hidden = 1;
        dr.c.kv_heads = 1;
        dr.ring = 64;
        dr.layers = &layers;
        dr.kc = &.{};
        dr.vc = &.{};
        dr.h_anc = &.{};
        try std.testing.expectError(error.OutOfMemory, @import("dflash2_load.zig").allocState(&dr, undefined));
        try std.testing.expectEqual(@as(usize, 0), dr.kc.len);
        try std.testing.expectEqual(@as(usize, 0), dr.vc.len);
        // The owner may safely run its later cleanup after the initializer has unwound.
        dr.gpa.free(dr.kc);
        dr.gpa.free(dr.vc);
        try std.testing.expectEqual(failing.allocated_bytes, failing.freed_bytes);
    }
}
