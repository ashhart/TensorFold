//! The actual session owner runs on retained recording command buffers; no Metal call or device is opened.
const std = @import("std");
const a = std.testing.allocator;
const T = std.testing;
pub const Fake = struct {
    pub const CommandSession = @import("metal").CommandSessionFor(@This());
    pub const Device = struct { id: usize = 1 };
    const Event = enum { compute, end_compute, blit, copy, fill, end_blit, commit };
    var events: [64]Event = undefined;
    var used: usize = 0;
    var made: usize = 0;
    var pools: usize = 0;
    var waits: usize = 0;
    var refs: [16]usize = @splat(0);
    var autoreleased: [16]bool = @splat(false);
    var done: [16]bool = @splat(false);
    pub var bad: [16]bool = @splat(false);
    var compute_open = false;
    var blit_open = false;
    var can_complete = true;
    pub var never_signals = false; // a GPU that stopped signalling: a bounded wait runs out
    fn log(e: Event) void {
        events[used] = e;
        used += 1;
    }
    pub fn reset() void {
        used = 0;
        made = 0;
        pools = 0;
        waits = 0;
        refs = @splat(0);
        autoreleased = @splat(false);
        done = @splat(false);
        bad = @splat(false);
        compute_open = false;
        blit_open = false;
        can_complete = true;
        never_signals = false;
    }
    pub const Buffer = struct {
        pub fn deviceId(_: Buffer) usize {
            return 1;
        }
        pub fn length(_: Buffer) usize {
            return 64;
        }
    };
    pub const objc = struct {
        pub const Id = usize;
        pub fn msg(comptime R: type, id: Id, comptime selector: [:0]const u8, _: anytype) R {
            std.debug.assert(std.mem.eql(u8, selector, "device"));
            return id;
        }
        pub const Pool = struct {
            first: usize,
            pub fn push() Pool {
                pools += 1;
                return .{ .first = made };
            }
            pub fn pop(p: Pool) void {
                for (p.first..made) |i| if (autoreleased[i]) {
                    refs[i] -= 1;
                    autoreleased[i] = false;
                };
                pools -= 1;
            }
        };
    };
    pub const Queue = struct {
        id: usize = 1,
        pub fn commandBuffer(_: Queue) CommandBuffer {
            const i = made;
            made += 1;
            refs[i] = 1;
            autoreleased[i] = true;
            return .{ .index = i };
        }
    };
    pub const CommandBuffer = struct {
        index: usize,
        pub fn retain(c: CommandBuffer) CommandBuffer {
            refs[c.index] += 1;
            return c;
        }
        pub fn release(c: CommandBuffer) void {
            std.debug.assert(refs[c.index] > 0);
            refs[c.index] -= 1;
        }
        pub fn compute(_: CommandBuffer, _: enum { serial, concurrent }) ComputeEncoder {
            std.debug.assert(!compute_open and !blit_open);
            compute_open = true;
            log(.compute);
            return .{};
        }
        pub fn blit(_: CommandBuffer) Blit {
            std.debug.assert(!compute_open and !blit_open);
            blit_open = true;
            log(.blit);
            return .{};
        }
        pub fn commit(_: CommandBuffer) void {
            std.debug.assert(!compute_open and !blit_open);
            log(.commit);
        }
        pub fn wait(c: CommandBuffer) void {
            waits += 1;
            if (can_complete) done[c.index] = true;
        }
        pub fn waitWithin(c: CommandBuffer, _: u64) error{MetalCommandTimeout}!void {
            if (never_signals) return error.MetalCommandTimeout;
            c.wait();
        }
        pub fn status(c: CommandBuffer) enum { committed, completed, @"error" } {
            return if (!done[c.index]) .committed else if (bad[c.index]) .@"error" else .completed;
        }
        pub fn failure(c: CommandBuffer) ?[*:0]const u8 {
            return if (bad[c.index]) "planted" else null;
        }
        pub fn gpuSeconds(c: CommandBuffer) f64 {
            return if (done[c.index]) 0.25 * @as(f64, @floatFromInt(c.index + 1)) else -1;
        }
    };
    pub const ComputeEncoder = struct {
        pub fn end(_: ComputeEncoder) void {
            std.debug.assert(compute_open);
            compute_open = false;
            log(.end_compute);
        }
    };
    pub const Blit = struct {
        pub fn copy(_: Blit, _: Buffer, _: usize, _: Buffer, _: usize, _: usize) void {
            std.debug.assert(blit_open);
            log(.copy);
        }
        pub fn fill(_: Blit, _: Buffer, _: usize, _: usize, _: u8) void {
            std.debug.assert(blit_open);
            log(.fill);
        }
        pub fn end(_: Blit) void {
            std.debug.assert(blit_open);
            blit_open = false;
            log(.end_blit);
        }
    };
};
const Session = Fake.CommandSession;
test "Metal session: compute and blit stay in one ordered buffer without host waits" {
    Fake.reset();
    var s = Session.init(a, .{});
    defer s.deinit() catch unreachable;
    try s.begin();
    _ = try s.encoder();
    _ = try s.encoder();
    try s.copy(.{}, 0, .{}, 0, 64);
    _ = try s.encoder();
    try s.zero(.{}, 0, 64);
    _ = try s.encoder();
    try T.expectError(error.MetalCommandUnsubmitted, s.drain());
    try s.submit();
    try T.expectEqual(@as(usize, 1), Fake.made);
    try T.expectEqual(@as(usize, 0), Fake.waits);
    try T.expectEqualSlices(Fake.Event, &.{ .compute, .end_compute, .blit, .copy, .end_blit, .compute, .end_compute, .blit, .fill, .end_blit, .compute, .end_compute, .commit }, Fake.events[0..Fake.used]);
    try T.expectEqual(@as(usize, 1), Fake.refs[0]);
    try T.expectEqual(@as(usize, 0), Fake.pools);
    try s.poll();
    try T.expectEqual(@as(usize, 1), s.pending.items.len);
    try T.expectEqual(@as(usize, 0), Fake.waits);
    Fake.done[0] = true;
    try s.poll();
    try T.expectEqual(@as(usize, 0), s.pending.items.len);
    try T.expectEqual(@as(usize, 0), Fake.refs[0]);
    try s.begin();
    _ = try s.encoder();
    s.discard();
    try T.expectEqual(@as(usize, 0), Fake.refs[1]);
    try T.expectEqual(@as(usize, 0), Fake.pools);
}
test "Metal session: a later successful empty buffer cannot hide an earlier device fault" {
    Fake.reset();
    var s = Session.init(a, .{});
    try s.copy(.{}, 0, .{}, 0, 64);
    try s.begin();
    try s.submit();
    Fake.done[0] = true;
    Fake.bad[0] = true;
    Fake.done[1] = true;
    try T.expectError(error.MetalDeviceFailed, s.poll());
    try T.expect(s.failed);
    try T.expectEqual(@as(usize, 0), s.pending.items.len);
    try T.expectEqual(@as(usize, 0), Fake.refs[0] + Fake.refs[1]);
    try T.expectError(error.MetalDeviceFailed, s.begin());
    try s.deinit();
}
const Storage = @import("../../src/families/qwen4/metal_storage.zig").Backend(Fake);

test "Metal session: stopped storage reports a new fault once and never revives the failed session" {
    Fake.reset();
    var s = Session.init(a, .{});
    defer s.deinit() catch unreachable;
    var b: Storage = .{ .device = .{}, .queue = .{}, .commands = &s };
    const epoch = s.currentEpoch();
    try b.zero(.{}, 0, 64);
    Fake.bad[0] = true;
    try T.expectError(error.MetalDeviceFailed, b.drainForTeardown());
    try T.expectEqual(0, Fake.refs[0]);
    try b.drainForTeardown();
    try b.drain();
    try T.expect(s.failed and s.epochState() == .faulted);
    try T.expectEqual(epoch, s.currentEpoch());
    try T.expectEqualStrings("planted", s.lastFault().?.reasonText());
    try T.expectError(error.MetalDeviceFailed, s.drain());
    try T.expectError(error.MetalDeviceFailed, s.begin());
    try T.expectError(error.MetalDeviceFailed, s.submit());
    try T.expectError(error.MetalSessionStopped, s.recoverAt(.{}, null, 1));
    try T.expectEqual(1, Fake.made);
}

test "Metal session: teardown refuses an open command and retains incomplete and timed out work" {
    Fake.reset();
    var s = Session.init(a, .{});
    defer s.deinit() catch unreachable;
    var b: Storage = .{ .device = .{}, .queue = .{}, .commands = &s };
    try s.zero(.{}, 0, 64);
    try s.begin();
    _ = try s.encoder();
    try T.expectError(error.MetalCommandUnsubmitted, b.drainForTeardown());
    try T.expectEqual(0, Fake.waits);
    try T.expectError(error.MetalSessionStopped, s.encoder());
    try T.expectError(error.MetalSessionStopped, s.submit());
    s.discard();
    Fake.can_complete = false;
    try T.expectError(error.MetalCommandIncomplete, b.drain());
    Fake.never_signals = true;
    try T.expectError(error.MetalCommandTimeout, b.drainForTeardown());
    try T.expectEqual(1, Fake.refs[0]);
    try T.expectEqual(1, s.pending.items.len);
    Fake.never_signals = false;
    Fake.done[0] = true;
    try b.drain();
    try T.expectEqual(0, Fake.refs[0]);
    try T.expectEqual(0, s.pending.items.len);
    try T.expectError(error.MetalDeviceFailed, s.drain());
}

test "Metal session: even a clean teardown closes encoding and preserves queue context checks" {
    Fake.reset();
    var s = Session.init(a, .{});
    defer s.deinit() catch unreachable;
    var b: Storage = .{ .device = .{}, .queue = .{}, .commands = &s };
    try b.copy(.{}, 0, .{}, 0, 64);
    try b.drain();
    try s.begin();
    try s.submit();
    try b.drainForTeardown();
    try b.drain();
    try T.expectEqual(0, Fake.refs[0] + Fake.refs[1]);
    try T.expectError(error.Qwen4StorageStopped, b.copy(.{}, 0, .{}, 0, 64));
    try T.expectError(error.Qwen4StorageStopped, b.zero(.{}, 0, 64));
    try T.expectError(error.MetalSessionStopped, s.begin());
    try T.expectEqual(2, Fake.made);
    b.queue.id = 2;
    try T.expectError(error.Qwen4DeviceContext, b.drain());
}

test "Metal session: storage without a session still waits on a queue fence during teardown" {
    Fake.reset();
    var b: Storage = .{ .device = .{}, .queue = .{} };
    try b.drainForTeardown();
    Fake.bad[1] = true;
    try T.expectError(error.Qwen4DeviceFailed, b.drain());
    try T.expectEqual(2, Fake.waits);
    try T.expectEqual(0, Fake.refs[0] + Fake.refs[1]);
    try T.expectError(error.Qwen4StorageStopped, b.zero(.{}, 0, 64));
}

test "Metal session: incomplete drains retain buffers; a retry releases only after completion" {
    Fake.reset();
    var s = Session.init(a, .{});
    try s.zero(.{}, 0, 64);
    Fake.can_complete = false;
    try T.expectError(error.MetalCommandIncomplete, s.deinit());
    try T.expectEqual(@as(usize, 1), Fake.refs[0]);
    try T.expectEqual(@as(usize, 1), s.pending.items.len);
    Fake.can_complete = true;
    try s.deinit();
    try T.expectEqual(@as(usize, 0), Fake.refs[0]);
}
test "Metal session: a buffer the GPU never signals fails the drain by name and stays retained" {
    Fake.reset();
    var s = Session.init(a, .{});
    try s.zero(.{}, 0, 64);
    Fake.can_complete = false;
    Fake.never_signals = true;
    try T.expectError(error.MetalCommandTimeout, s.deinit()); // main: an unbounded wait, then MetalCommandIncomplete
    try T.expectEqual(@as(usize, 1), Fake.refs[0]);
    try T.expectEqual(@as(usize, 1), s.pending.items.len);
    Fake.never_signals = false;
    Fake.can_complete = true;
    try s.deinit();
    try T.expectEqual(@as(usize, 0), Fake.refs[0]);
}
test "Metal session: allocation failure before commit retains the active buffer until explicit discard" {
    Fake.reset();
    var failure = std.testing.FailingAllocator.init(a, .{ .fail_index = 0 });
    var s = Session.init(failure.allocator(), .{});
    try s.begin();
    _ = try s.encoder();
    try T.expectError(error.OutOfMemory, s.submit());
    try T.expect(s.active != null);
    try T.expectEqual(@as(usize, 2), Fake.refs[0]);
    try T.expectEqual(@as(usize, 1), Fake.pools);
    s.discard();
    try T.expectEqual(@as(usize, 0), Fake.refs[0]);
    try T.expectEqual(@as(usize, 0), Fake.pools);
    try s.deinit();
}
test "Metal session: a diagnostic cut commits and waits for the open buffer, then reopens one" {
    Fake.reset();
    var s = Session.init(a, .{});
    try T.expectError(error.MetalCommandMissing, s.cut());
    try s.begin();
    _ = try s.encoder();
    try T.expectEqual(@as(f64, 0.25), try s.cut());
    try T.expectEqualSlices(Fake.Event, &.{ .compute, .end_compute, .commit }, Fake.events[0..Fake.used]);
    try T.expectEqual(@as(usize, 1), Fake.waits);
    try T.expectEqual(@as(usize, 0), Fake.refs[0]);
    try T.expectEqual(@as(usize, 0), s.pending.items.len);
    try T.expect(s.encoding == null);
    try T.expectEqual(@as(usize, 1), s.active.?.index);
    try T.expectEqual(@as(usize, 1), Fake.pools);
    try s.submit();
    try s.deinit();
    try T.expectEqual(@as(usize, 0), Fake.refs[1]);
    try T.expectEqual(@as(usize, 0), Fake.pools);
}

const ResFake = struct {
    pub const objc = struct {
        pub const Id = *anyopaque;
        pub const Pool = struct {
            pub fn push() Pool {
                return .{};
            }
            pub fn pop(_: Pool) void {}
        };
    };
    pub const Buffer = struct {};
    pub const Queue = struct {
        id: usize = 0,
        pub fn commandBuffer(_: Queue) CommandBuffer {
            return .{};
        }
    };
    var fail_next: bool = false;
    var reason: [9:0]u8 = "gpu-fault".*;
    pub const CommandBuffer = struct {
        pub fn retain(c: CommandBuffer) CommandBuffer {
            return c;
        }
        pub fn release(_: CommandBuffer) void {}
        pub fn compute(_: CommandBuffer, _: enum { serial, concurrent }) ComputeEncoder {
            return .{ .id = @ptrFromInt(0x1000) };
        }
        pub fn blit(_: CommandBuffer) Blit {
            return .{};
        }
        pub fn commit(_: CommandBuffer) void {}
        pub fn waitWithin(_: CommandBuffer, _: u64) error{MetalCommandTimeout}!void {}
        pub fn status(_: CommandBuffer) enum { committed, completed, @"error" } {
            return if (fail_next) .@"error" else .completed;
        }
        pub fn failure(_: CommandBuffer) ?[*:0]const u8 {
            return if (fail_next) &reason else null;
        }
    };
    pub const Blit = struct {
        pub fn copy(_: Blit, _: Buffer, _: usize, _: Buffer, _: usize, _: usize) void {}
        pub fn fill(_: Blit, _: Buffer, _: usize, _: usize, _: u8) void {}
        pub fn end(_: Blit) void {}
    };
    var calls: usize = 0;
    var declared_count: usize = 0;
    var last_ids: [16]objc.Id = undefined;
    var last_len: usize = 0;
    var last_usage: usize = 0;
    pub const ComputeEncoder = struct {
        id: objc.Id,
        pub fn end(_: ComputeEncoder) void {}
        pub fn useResources(_: ComputeEncoder, ids: []const objc.Id, usage: usize) void {
            calls += 1;
            declared_count += ids.len;
            last_len = @min(ids.len, last_ids.len);
            @memcpy(last_ids[0..last_len], ids[0..last_len]);
            last_usage = usage;
        }
    };
    fn reset() void {
        fail_next = false;
        calls = 0;
        declared_count = 0;
        last_len = 0;
        last_usage = 0;
    }
};
const ResSession = @import("metal").CommandSessionFor(ResFake);

test "Metal session: per-encoder resource tracking dedups, upgrades usage, and resets on encoder changes" {
    ResFake.reset();
    var s = ResSession.init(a, .{});
    defer s.deinit() catch unreachable;
    const id_a: ResFake.objc.Id = @ptrFromInt(0x10000);
    const id_b: ResFake.objc.Id = @ptrFromInt(0x10010);
    const id_c: ResFake.objc.Id = @ptrFromInt(0x10020);
    try s.begin();
    const e1 = try s.encoder();
    s.declareResources(e1, &[_]ResFake.objc.Id{ id_a, id_b, id_a }, 1);
    try T.expectEqual(@as(usize, 1), ResFake.calls);
    try T.expectEqual(@as(usize, 2), ResFake.declared_count);
    s.declareResources(e1, &[_]ResFake.objc.Id{ id_a, id_b }, 1);
    try T.expectEqual(@as(usize, 1), ResFake.calls);
    s.declareResources(e1, &[_]ResFake.objc.Id{ id_a, id_c }, 1);
    try T.expectEqual(@as(usize, 2), ResFake.calls);
    try T.expectEqual(@as(usize, 1), ResFake.last_len);
    try T.expectEqual(id_c, ResFake.last_ids[0]);
    s.declareResources(e1, &[_]ResFake.objc.Id{id_a}, 3);
    try T.expectEqual(@as(usize, 3), ResFake.calls);
    try T.expectEqual(@as(usize, 3), ResFake.last_usage);
    s.declareResources(e1, &[_]ResFake.objc.Id{id_a}, 1);
    try T.expectEqual(@as(usize, 3), ResFake.calls);
    const external: ResFake.ComputeEncoder = .{ .id = @ptrFromInt(0x2000) };
    s.declareResources(external, &[_]ResFake.objc.Id{id_a}, 3);
    try T.expectEqual(@as(usize, 4), ResFake.calls);
    try s.copy(.{}, 0, .{}, 0, 16);
    const e2 = try s.encoder();
    try T.expectEqual(e1.id, e2.id);
    s.declareResources(e2, &[_]ResFake.objc.Id{ id_a, id_b }, 3);
    try T.expectEqual(@as(usize, 5), ResFake.calls);
    try T.expectEqual(@as(usize, 2), ResFake.last_len);
    s.adopt(.{}, .{ .id = e2.id });
    const e3 = try s.encoder();
    try T.expectEqual(e2.id, e3.id);
    s.declareResources(e3, &[_]ResFake.objc.Id{id_a}, 3);
    try T.expectEqual(@as(usize, 6), ResFake.calls);
    try T.expectEqual(@as(usize, 1), ResFake.last_len);
    s.encoder_gen = std.math.maxInt(u32);
    try s.submit();
    try s.begin();
    const e4 = try s.encoder();
    try T.expectEqual(@as(u32, 1), s.encoder_gen);
    s.declareResources(e4, &[_]ResFake.objc.Id{id_a}, 3);
    try T.expectEqual(@as(usize, 7), ResFake.calls);
    try s.submit();
}

test "Metal session: resource tracking stays sound under hash collisions, table saturation, and queue recovery" {
    ResFake.reset();
    var s = ResSession.init(a, .{ .id = 0 });
    defer s.deinit() catch unreachable;
    var same_bucket: [20]ResFake.objc.Id = undefined;
    var found: usize = 0;
    var cand: usize = 0x10000;
    while (found < same_bucket.len) : (cand += 16) {
        const k64: u64 = @intCast(cand);
        const bucket: usize = @intCast(((k64 >> 4) *% 0x9e3779b97f4a7c15) >> (64 - 9));
        if (bucket == 0) {
            same_bucket[found] = @ptrFromInt(cand);
            found += 1;
        }
    }
    try s.begin();
    const e1 = try s.encoder();
    s.declareResources(e1, same_bucket[0..], 3);
    try T.expectEqual(@as(usize, 20), ResFake.declared_count);
    const before_repeat = ResFake.declared_count;
    s.declareResources(e1, same_bucket[0..], 3);
    try T.expectEqual(@as(usize, 4), ResFake.declared_count - before_repeat);
    try s.submit();

    var many: [600]ResFake.objc.Id = undefined;
    for (&many, 0..) |*slot, i| slot.* = @ptrFromInt(0x100000 + i * 16);
    ResFake.reset();
    try s.begin();
    const e2 = try s.encoder();
    s.declareResources(e2, many[0..], 3);
    try T.expectEqual(@as(usize, 600), ResFake.declared_count);
    try T.expect(ResFake.calls >= 5);
    const before_sat_repeat = ResFake.declared_count;
    s.declareResources(e2, many[0..], 3);
    try T.expect(ResFake.declared_count > before_sat_repeat);
    try T.expect(ResFake.declared_count - before_sat_repeat < 600);
    s.discard();

    ResFake.reset();
    try s.begin();
    const e3 = try s.encoder();
    const id_x: ResFake.objc.Id = @ptrFromInt(0x80000);
    s.declareResources(e3, &[_]ResFake.objc.Id{id_x}, 3);
    try T.expectEqual(@as(usize, 1), ResFake.calls);
    ResFake.fail_next = true;
    try s.submit();
    try T.expectError(error.MetalDeviceFailed, s.drain());
    ResFake.fail_next = false;
    _ = try s.recoverAt(.{ .id = 1 }, null, 1_000_000);
    try s.begin();
    const e4 = try s.encoder();
    try T.expectEqual(e3.id, e4.id);
    s.declareResources(e4, &[_]ResFake.objc.Id{id_x}, 3);
    try T.expectEqual(@as(usize, 2), ResFake.calls);
    try T.expectEqual(@as(usize, 2), ResFake.declared_count);
    try s.submit();
}
