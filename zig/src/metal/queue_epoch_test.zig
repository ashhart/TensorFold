//! Host unit tests for Metal command-queue epoch recovery, residency rebind, stale rejection and circuit breaker.
const std = @import("std");
const queue_epoch = @import("queue_epoch.zig");
const command_session = @import("command_session.zig");
const T = std.testing;
const a = std.testing.allocator;

const Fake = struct {
    const RebindEvent = struct { kind: enum { detach, attach }, queue_id: usize };
    const State = struct {
        made: usize = 0,
        pools: usize = 0,
        waits: usize = 0,
        refs: [32]usize = @splat(0),
        autoreleased: [32]bool = @splat(false),
        done: [32]bool = @splat(false),
        bad: [32]bool = @splat(false),
        cb_queue: [32]usize = @splat(0),
        rebinds: [32]RebindEvent = undefined,
        rebind_len: usize = 0,
        attached_queue: ?usize = 0,
        timeout: bool = false,
        hide_reason: bool = false,
        poison_reason: bool = false,
        reason: [9:0]u8 = "gpu-fault".*,
    };
    var st: State = .{};
    fn reset() void {
        st = .{};
    }
    pub const Buffer = struct {};
    pub const objc = struct {
        pub const Pool = struct {
            first: usize,
            pub fn push() Pool {
                st.pools += 1;
                return .{ .first = st.made };
            }
            pub fn pop(p: Pool) void {
                for (p.first..st.made) |i| if (st.autoreleased[i]) {
                    st.refs[i] -= 1;
                    st.autoreleased[i] = false;
                };
                st.pools -= 1;
            }
        };
    };
    pub const Queue = struct {
        id: usize = 0,
        pub fn commandBuffer(q: Queue) CommandBuffer {
            const i = st.made;
            st.made += 1;
            st.refs[i] = 1;
            st.autoreleased[i] = true;
            st.cb_queue[i] = q.id;
            return .{ .index = i };
        }
    };
    pub const CommandBuffer = struct {
        index: usize,
        pub fn retain(c: CommandBuffer) CommandBuffer {
            st.refs[c.index] += 1;
            return c;
        }
        pub fn release(c: CommandBuffer) void {
            std.debug.assert(st.refs[c.index] > 0);
            st.refs[c.index] -= 1;
            if (st.refs[c.index] == 0 and st.poison_reason) st.reason = "released!".*;
        }
        pub fn compute(_: CommandBuffer, _: enum { serial, concurrent }) ComputeEncoder {
            return .{};
        }
        pub fn blit(_: CommandBuffer) Blit {
            return .{};
        }
        pub fn commit(_: CommandBuffer) void {}
        pub fn waitWithin(c: CommandBuffer, _: u64) error{MetalCommandTimeout}!void {
            st.waits += 1;
            if (st.timeout) return error.MetalCommandTimeout;
            st.done[c.index] = true;
        }
        pub fn status(c: CommandBuffer) enum { committed, completed, @"error" } {
            return if (!st.done[c.index]) .committed else if (st.bad[c.index]) .@"error" else .completed;
        }
        pub fn failure(c: CommandBuffer) ?[*:0]const u8 {
            return if (st.bad[c.index] and !st.hide_reason) &st.reason else null;
        }
        pub fn gpuSeconds(_: CommandBuffer) f64 {
            return 0.1;
        }
    };
    pub const ComputeEncoder = struct {
        pub fn end(_: ComputeEncoder) void {}
    };
    pub const Blit = struct {
        pub fn copy(_: Blit, _: Buffer, _: usize, _: Buffer, _: usize, _: usize) void {}
        pub fn fill(_: Blit, _: Buffer, _: usize, _: usize, _: u8) void {}
        pub fn end(_: Blit) void {}
    };
};

const Session = command_session.Session(Fake);

const RebindRecorder = struct {
    fn detach(_: *anyopaque, old_q: Fake.Queue) void {
        Fake.st.rebinds[Fake.st.rebind_len] = .{ .kind = .detach, .queue_id = old_q.id };
        Fake.st.rebind_len += 1;
        Fake.st.attached_queue = null;
    }
    fn attach(_: *anyopaque, new_q: Fake.Queue) void {
        Fake.st.rebinds[Fake.st.rebind_len] = .{ .kind = .attach, .queue_id = new_q.id };
        Fake.st.rebind_len += 1;
        Fake.st.attached_queue = new_q.id;
    }
    fn hook(self: *RebindRecorder) Session.RebindHook {
        return .{ .ctx = self, .detach = detach, .attach = attach };
    }
};

fn injectFault(s: *Session) !void {
    const idx = Fake.st.made;
    try s.begin();
    _ = try s.encoder();
    try s.submit();
    Fake.st.done[idx] = true;
    Fake.st.bad[idx] = true;
    try T.expectError(error.MetalDeviceFailed, s.poll());
}

test "queue epoch: fault -> poison -> recover -> residency rebind -> stale rejection -> healthy work" {
    Fake.reset();
    var rec: RebindRecorder = .{};
    var s = Session.initWithConfig(a, .{ .id = 0 }, .{}, "decode-q");
    defer s.deinit() catch unreachable;
    const sub0 = try s.beginTagged();
    try T.expectEqual(@as(u64, 0), sub0.epoch);
    _ = try s.encoderFor(sub0);
    try s.submitFor(sub0);
    try s.copy(.{}, 0, .{}, 0, 64);
    Fake.st.done[0] = true;
    Fake.st.bad[0] = true;
    try T.expectError(error.MetalDeviceFailed, s.poll());
    try T.expect(s.failed and s.epochState() == .faulted and s.pending.items.len == 1);
    const fault = s.lastFault().?;
    try T.expectEqual(@as(u64, 0), fault.epoch);
    try T.expectEqualStrings("gpu-fault", fault.reasonText());
    try T.expectEqualStrings("decode-q", fault.labelText());
    try T.expectError(error.MetalDeviceFailed, s.begin());
    const e1 = try s.recoverAt(.{ .id = 1 }, rec.hook(), 10 * std.time.ns_per_s);
    try T.expectEqual(@as(u64, 1), e1);
    try T.expect(s.currentEpoch() == 1 and s.epochState() == .active and !s.failed);
    try T.expect(s.pending.items.len == 0 and Fake.st.refs[0] == 0 and Fake.st.refs[1] == 0 and Fake.st.pools == 0);
    try T.expectEqual(@as(usize, 2), Fake.st.rebind_len);
    try T.expect(Fake.st.rebinds[0].kind == .detach and Fake.st.rebinds[0].queue_id == 0);
    try T.expect(Fake.st.rebinds[1].kind == .attach and Fake.st.rebinds[1].queue_id == 1);
    try T.expectEqual(@as(?usize, 1), Fake.st.attached_queue);
    try T.expectError(error.MetalQueueEpochStale, s.checkEpoch(sub0.epoch));
    try T.expectError(error.MetalQueueEpochStale, s.encoderFor(sub0));
    try T.expectError(error.MetalQueueEpochStale, s.submitFor(sub0));
    try T.expectError(error.MetalQueueEpochStale, s.copyFor(sub0, .{}, 0, .{}, 0, 32));
    try T.expectError(error.MetalQueueEpochStale, s.zeroFor(sub0, .{}, 0, 32));
    const sub1 = try s.beginTagged();
    try T.expectEqual(@as(u64, 1), sub1.epoch);
    _ = try s.encoderFor(sub1);
    try s.submitFor(sub1);
    try T.expectEqual(@as(usize, 1), Fake.st.cb_queue[2]);
    try s.drain();
    try T.expectEqual(@as(usize, 0), Fake.st.refs[2]);
}

test "queue epoch: circuit breaker quarantines permanently after 3 rapid recoveries in 60s window" {
    Fake.reset();
    var rec: RebindRecorder = .{};
    const sec = std.time.ns_per_s;
    var s = Session.initWithConfig(a, .{ .id = 0 }, .{ .max_recoveries = 3, .window_ns = 60 * sec }, "q-cb");
    defer s.deinit() catch unreachable;
    for ([_]u64{ 10 * sec, 20 * sec, 30 * sec }, 1..) |ts, qid| {
        try injectFault(&s);
        const ep = try s.recoverAt(.{ .id = qid }, rec.hook(), ts);
        try T.expectEqual(@as(u64, qid), ep);
    }
    try injectFault(&s);
    const rebinds_before = Fake.st.rebind_len;
    try T.expectError(error.MetalQueueQuarantined, s.recoverAt(.{ .id = 4 }, rec.hook(), 40 * sec));
    try T.expect(s.epochState() == .quarantined and s.failed and s.currentEpoch() == 3);
    try T.expectEqual(rebinds_before, Fake.st.rebind_len);
    try T.expectError(error.MetalQueueQuarantined, s.begin());
    try T.expectError(error.MetalQueueQuarantined, s.recoverAt(.{ .id = 5 }, rec.hook(), 200 * sec));
}

test "queue epoch: sliding window resets once 60s elapses without tripping quarantine" {
    Fake.reset();
    var rec: RebindRecorder = .{};
    const sec = std.time.ns_per_s;
    var s = Session.initWithConfig(a, .{ .id = 0 }, .{ .max_recoveries = 3, .window_ns = 60 * sec }, "q-win");
    defer s.deinit() catch unreachable;
    for ([_]u64{ 10 * sec, 20 * sec, 30 * sec }, 1..) |ts, qid| {
        try injectFault(&s);
        _ = try s.recoverAt(.{ .id = qid }, rec.hook(), ts);
    }
    try T.expectEqual(@as(usize, 3), s.epochs.recoveriesInWindow(35 * sec));
    try T.expectEqual(@as(usize, 0), s.epochs.recoveriesInWindow(95 * sec));
    try injectFault(&s);
    const ep4 = try s.recoverAt(.{ .id = 4 }, rec.hook(), 95 * sec);
    try T.expectEqual(@as(u64, 4), ep4);
    try T.expect(s.epochState() == .active and !s.failed);
    const sub4 = try s.beginTagged();
    try T.expectEqual(@as(u64, 4), sub4.epoch);
    try s.submitFor(sub4);
    try s.drain();
}

test "queue epoch: timeout poisons open and future submissions until recovery" {
    Fake.reset();
    var s = Session.init(a, .{});
    defer s.deinit() catch unreachable;
    try s.copy(.{}, 0, .{}, 0, 64);
    Fake.st.timeout = true;
    try T.expectError(error.MetalCommandTimeout, s.drain());
    Fake.st.timeout = false;
    const begin_result = s.begin();
    s.discard();
    try T.expectError(error.MetalDeviceFailed, begin_result);
    try T.expect(s.epochState() == .faulted);
    try T.expectEqual(@as(usize, 1), Fake.st.made);
}

test "queue epoch: fault telemetry owns reason before command buffer release" {
    Fake.reset();
    var s = Session.init(a, .{});
    defer s.deinit() catch unreachable;
    Fake.st.poison_reason = true;
    try injectFault(&s);
    const fault = s.lastFault().?;
    try T.expectEqualStrings("gpu-fault", fault.reasonText());
    try T.expectEqualStrings("released!", &Fake.st.reason);
}

test "queue epoch: error status fails even without optional error text" {
    Fake.reset();
    var s = Session.init(a, .{});
    defer s.deinit() catch unreachable;
    Fake.st.hide_reason = true;
    try injectFault(&s);
    const fault = s.lastFault().?;
    try T.expectEqualStrings("Metal command buffer failed", fault.reasonText());
}

test "queue epoch: successful drain cannot hide a previously polled fault" {
    Fake.reset();
    var s = Session.init(a, .{});
    defer s.deinit() catch unreachable;
    try injectFault(&s);
    try T.expectError(error.MetalDeviceFailed, s.drain());
}

test "queue epoch: timeout recovery attempts exhaust the breaker without advancing epoch" {
    Fake.reset();
    var s = Session.init(a, .{});
    defer {
        Fake.st.timeout = false;
        s.deinit() catch unreachable;
    }
    try s.copy(.{}, 0, .{}, 0, 64);
    Fake.st.timeout = true;
    try T.expectError(error.MetalCommandTimeout, s.drain());
    for (1..4) |i| {
        try T.expectError(error.MetalCommandTimeout, s.recoverAt(.{ .id = i }, null, i * std.time.ns_per_s));
        try T.expectEqual(@as(u64, 0), s.currentEpoch());
    }
    try T.expectError(error.MetalQueueQuarantined, s.recoverAt(.{ .id = 4 }, null, 4 * std.time.ns_per_s));
    try T.expectEqual(@as(usize, 1), s.pending.items.len);
    try T.expectEqual(@as(usize, 0), Fake.st.rebind_len);
}

test "queue epoch: faulted current epoch cannot authorize output reads" {
    Fake.reset();
    var s = Session.init(a, .{});
    defer s.deinit() catch unreachable;
    const epoch = s.currentEpoch();
    try injectFault(&s);
    try T.expectError(error.MetalDeviceFailed, s.checkEpoch(epoch));
}

test "queue epoch: healthy recovery refuses without discarding active work" {
    Fake.reset();
    var s = Session.init(a, .{});
    defer {
        s.discard();
        s.deinit() catch unreachable;
    }
    try s.begin();
    try T.expectError(error.MetalQueueNotFaulted, s.recoverAt(.{ .id = 1 }, null, 1));
    try T.expect(s.active != null);
    try T.expectEqual(@as(u64, 0), s.currentEpoch());
}

test "queue epoch: lastBuffer names the buffer a copy went into, open or just committed" {
    Fake.reset();
    var s = Session.init(a, .{ .id = 0 });
    defer s.deinit() catch unreachable;
    try T.expect(s.lastBuffer() == null);
    try s.copy(.{}, 0, .{}, 0, 16); // no open buffer: the copy commits its own
    try T.expectEqual(@as(usize, 0), s.lastBuffer().?.index);
    try s.begin();
    try s.copy(.{}, 0, .{}, 0, 16);
    try T.expectEqual(@as(usize, 1), s.lastBuffer().?.index);
    try s.submit();
    try T.expectEqual(@as(usize, 1), s.lastBuffer().?.index);
    Fake.st.done[0] = true;
    Fake.st.done[1] = true;
    try s.drain();
    try T.expect(s.lastBuffer() == null);
}

test "queue epoch: the encode cap commits a full buffer and reopens, keeping queue order" {
    Fake.reset();
    var s = Session.init(a, .{});
    defer s.deinit() catch unreachable;
    try s.begin();
    for (0..Session.encode_cap) |_| _ = try s.encoder();
    try T.expectEqual(@as(usize, 1), Fake.st.made);
    _ = try s.encoder(); // encode_cap + 1 rolls the open buffer and serves a fresh one
    try T.expectEqual(@as(usize, 2), Fake.st.made);
    try T.expectEqual(@as(usize, 1), s.pending.items.len);
    Fake.st.done[0] = true;
    for (0..Session.encode_cap) |_| _ = try s.encoder();
    _ = try s.encoder(); // the second roll retires the first buffer in its poll
    try T.expectEqual(@as(usize, 3), Fake.st.made);
    try T.expectEqual(@as(usize, 0), Fake.st.refs[0]);
    try T.expectEqual(@as(usize, 1), s.pending.items.len);
    try s.submit();
    try T.expectEqual(@as(usize, 2), s.pending.items.len);
    try T.expectEqual(@as(usize, 0), s.encodes);
    try s.drain();
    try T.expectEqual(@as(usize, 0), Fake.st.refs[1]);
    try T.expectEqual(@as(usize, 0), Fake.st.refs[2]);
    try T.expectEqual(@as(usize, 0), Fake.st.pools);
    try s.begin();
    for (0..7) |_| _ = try s.encoder();
    try T.expectEqual(@as(usize, 7), s.encodes);
    s.discard();
    try T.expectEqual(@as(usize, 0), s.encodes);
    try s.drain();
}
