//! Host checks for Qwen4 Metal UTQ routed overlap unwind across 512-borrow command-buffer rollover.
const std = @import("std");
const command_session = @import("src/metal/command_session.zig");
const arena = @import("src/families/qwen4/arena.zig");
const fused = @import("src/families/qwen4/metal_utq_fused.zig");

const T = std.testing;

const Fake = struct {
    const max_items = 16;
    const State = struct {
        cbs: usize = 0,
        encs: usize = 0,
        refs: [max_items]usize = @splat(0),
        autoreleased: [max_items]bool = @splat(false),
        done: [max_items]bool = @splat(false),
        ended: [max_items]bool = @splat(false),
        held: [max_items]bool = @splat(false),
        overlap_on: [max_items]usize = @splat(0),
        overlap_off: [max_items]usize = @splat(0),
        barriers: [max_items]usize = @splat(0),
        calls_after_end: usize = 0,
    };
    var st: State = .{};
    fn reset() void {
        st = .{};
    }

    pub const Buffer = struct {
        len: usize = 1 << 20,
        pub fn length(b: Buffer) usize {
            return b.len;
        }
    };
    pub const objc = struct {
        pub const Pool = struct {
            first: usize,
            pub fn push() Pool {
                return .{ .first = st.cbs };
            }
            pub fn pop(p: Pool) void {
                for (p.first..st.cbs) |i| if (st.autoreleased[i]) {
                    st.refs[i] -= 1;
                    st.autoreleased[i] = false;
                };
            }
        };
    };
    pub const Queue = struct {
        pub fn commandBuffer(_: Queue) CommandBuffer {
            const i = st.cbs;
            st.cbs += 1;
            st.refs[i] = 1;
            st.autoreleased[i] = true;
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
        }
        pub fn compute(_: CommandBuffer, _: enum { serial, concurrent }) ComputeEncoder {
            const id = st.encs;
            st.encs += 1;
            st.ended[id] = false;
            st.held[id] = false;
            return .{ .id = id };
        }
        pub fn commit(c: CommandBuffer) void {
            st.done[c.index] = true;
        }
        pub fn waitWithin(c: CommandBuffer, _: u64) error{MetalCommandTimeout}!void {
            st.done[c.index] = true;
        }
        pub fn status(c: CommandBuffer) enum { committed, completed, @"error" } {
            return if (st.done[c.index]) .completed else .committed;
        }
        pub fn failure(_: CommandBuffer) ?[*:0]const u8 {
            return null;
        }
    };
    pub const ComputeEncoder = struct {
        id: usize,
        fn touch(e: ComputeEncoder) void {
            if (st.ended[e.id]) st.calls_after_end += 1;
        }
        pub fn overlap(e: ComputeEncoder, on: bool) void {
            e.touch();
            st.held[e.id] = on;
            if (on) st.overlap_on[e.id] += 1 else st.overlap_off[e.id] += 1;
        }
        pub fn barrier(e: ComputeEncoder) void {
            e.touch();
            st.barriers[e.id] += 1;
        }
        pub fn setPipeline(e: ComputeEncoder, _: u8) void {
            e.touch();
        }
        pub fn setBuffer(e: ComputeEncoder, _: Buffer, _: usize, _: usize) void {
            e.touch();
        }
        pub fn setBytes(e: ComputeEncoder, _: []const u8, _: usize) void {
            e.touch();
        }
        pub fn dispatchThreads(e: ComputeEncoder, _: anytype, _: anytype) void {
            e.touch();
        }
        pub fn end(e: ComputeEncoder) void {
            e.touch();
            st.ended[e.id] = true;
        }
    };
};

const Session = command_session.Session(Fake);
const Tensor = arena.Arena(Fake).Tensor;

const Matrix = struct {
    weight: Fake.Buffer = .{},
    scales: Fake.Buffer = .{},
    exl3_halves: usize = 0,
    utq_int8_gs64: bool = false,
    utq_name: ?[]const u8 = null,
    params: struct { n: u32, k: u32, format: enum { bf16 } = .bf16 },
    pub fn isUtq(_: Matrix) bool {
        return false;
    }
};

const Utq = struct {
    pub const few_rows = 8;
    pub const Ref = struct { buf: Fake.Buffer, off: usize = 0 };
    pub const Fused = struct {
        pub const Slot = struct {
            kind: enum { bf16, int8_gs64, trellis },
            w: Ref,
            s: Ref,
            signs: Ref = .{ .buf = .{} },
            code: u8 = 0,
            n: usize,
            y: Ref,
            y_stride: usize,
            act: enum { none, silu, inject } = .none,
        };
        pub fn groups(_: []const Slot) usize {
            return 1;
        }
    };
    pub const launch = struct {
        pub const dense = struct {
            pub const Shape = enum {
                narrow,
                quick,
                wide,
                pub fn pick(rows: usize, _: usize) Shape {
                    return if (rows == 1) .narrow else .quick;
                }
            };
        };
        pub const moe = struct {
            pub const Shape = struct { experts: usize, top_k: usize, hidden: usize, inter: usize };
        };
    };

    layers: []const u8 = &.{0},
    shared: []const ?u8 = &.{0},
    few: Fake.Buffer = .{},
    scratch: Fake.Buffer = .{},
    max_rows: usize = 8,
    route: u8 = 0,
    mix: u8 = 1,
    shape: launch.moe.Shape = .{ .experts = 4, .top_k = 2, .hidden = 64, .inter = 64 },
    fused: struct {
        fail: bool = false,
        pub fn encodeMulti(self: @This(), _: Fake.ComputeEncoder, _: anytype, _: Ref, _: Ref, _: usize, _: usize, _: usize, _: anytype, _: anytype) !void {
            if (self.fail) return error.InjectedFusedFail;
        }
    } = .{},
    moe: struct {
        fail_gate: bool = false,
        fail_moe: bool = false,
        pub fn gateUpRows(self: @This(), _: Fake.ComputeEncoder, _: anytype, _: anytype, _: anytype, _: usize) !void {
            if (self.fail_gate) return error.InjectedGateUpFail;
        }
        pub fn encode(self: @This(), _: Fake.ComputeEncoder, _: anytype, _: anytype, _: anytype, _: usize) !void {
            if (self.fail_moe) return error.InjectedMoeFail;
        }
    } = .{},

    pub fn lut(_: *const Utq) Ref {
        return .{ .buf = .{} };
    }
    pub fn shareInput(_: *Utq, _: bool) void {}
    pub fn overwriteScratch(self: *Utq) Ref {
        return .{ .buf = self.scratch };
    }
    pub fn matrix(_: *const Utq, _: []const u8, _: usize, _: usize) !struct { words: Ref, scales: Ref, signs: Ref, code: u8 } {
        return error.MissingUtqTensor;
    }
};

const Harness = struct {
    c: struct { hidden: usize = 64, intermediate: usize = 64, experts: usize = 4, top_k: usize = 2 } = .{},
    trace: ?void = null,
    utq: ?Utq = .{},
    backend: struct { commands: ?*Session },
    fail_project: bool = false,

    pub fn encoder(g: *Harness) !Fake.ComputeEncoder {
        return (g.backend.commands orelse return error.Qwen4CommandSessionMissing).encoder();
    }
    pub fn project(g: *Harness, _: u8, _: Tensor, _: Tensor) !void {
        _ = try g.encoder();
        if (g.fail_project) return error.InjectedProjectFail;
    }
};

fn tensor(rows: usize, width: usize, kind: arena.Kind) Tensor {
    return .{ .buffer = .{}, .offset = 0, .rows = rows, .width = width, .kind = kind, .allocation_bytes = rows * width * kind.bytes() };
}

fn runRouted(g: *Harness, rows: usize) !bool {
    const router: Matrix = .{ .params = .{ .n = 4, .k = 64 } };
    const shared_router: Matrix = .{ .params = .{ .n = 1, .k = 64 } };
    return fused.routed(
        g,
        0,
        router,
        shared_router,
        .{ .down = @as(u8, 0) },
        tensor(rows, 64, .bf16),
        tensor(rows, 4, .bf16),
        tensor(rows, 1, .bf16),
        tensor(rows, 64, .bf16),
        tensor(rows, 64, .bf16),
        tensor(rows, 2, .i32),
        tensor(rows, 2, .bf16),
        tensor(rows, 64, .bf16),
    );
}

fn warmBorrows(s: *Session, count: usize) !void {
    for (0..count) |_| _ = try s.encoder();
}

test "Qwen4 UTQ overlap: 512-borrow rollover pending admission failure makes zero calls on ended encoder" {
    for ([_]usize{ Session.encode_cap - 1, Session.encode_cap - 2 }) |prefill| {
        Fake.reset();
        var failing = T.FailingAllocator.init(T.allocator, .{ .fail_index = 0 });
        var session = Session.init(failing.allocator(), .{});
        try session.begin();
        defer {
            session.discard();
            session.deinit() catch unreachable;
        }
        try warmBorrows(&session, prefill);
        var g: Harness = .{ .backend = .{ .commands = &session } };
        try T.expectError(error.OutOfMemory, runRouted(&g, 1));
        try T.expect(Fake.st.ended[0]);
        try T.expectEqual(@as(usize, 0), Fake.st.calls_after_end);
        try T.expectEqual(@as(usize, 2), Fake.st.overlap_on[0]);
        try T.expectEqual(@as(usize, 1), Fake.st.overlap_off[0]);
        try T.expect(session.encoding == null);
        try T.expect(!session.overlap_open);
    }
}

test "Qwen4 UTQ overlap: post-rollover error unwind makes zero calls on ended encoder" {
    // Subcase A: rollover succeeds inside g.project, then g.project returns an error.
    {
        Fake.reset();
        var session = Session.init(T.allocator, .{});
        try session.begin();
        defer {
            session.discard();
            session.deinit() catch unreachable;
        }
        try warmBorrows(&session, Session.encode_cap - 1);
        var g: Harness = .{ .backend = .{ .commands = &session }, .fail_project = true };
        try T.expectError(error.InjectedProjectFail, runRouted(&g, 1));
        try T.expect(Fake.st.ended[0]);
        try T.expect(!Fake.st.ended[1]);
        try T.expectEqual(@as(usize, 0), Fake.st.calls_after_end);
        try T.expectEqual(@as(usize, 2), Fake.st.overlap_on[0]);
        try T.expectEqual(@as(usize, 1), Fake.st.overlap_off[0]);
        try T.expectEqual(@as(usize, 0), Fake.st.overlap_on[1]);
        try T.expectEqual(@as(usize, 0), Fake.st.overlap_off[1]);
        try T.expect(!session.overlap_open);
    }
    // Subcase B: rollover succeeds inside g.project, ops.forward routes on encoder 1, then moe.encode fails.
    {
        Fake.reset();
        var session = Session.init(T.allocator, .{});
        try session.begin();
        defer {
            session.discard();
            session.deinit() catch unreachable;
        }
        try warmBorrows(&session, Session.encode_cap - 1);
        var g: Harness = .{ .backend = .{ .commands = &session } };
        g.utq.?.moe.fail_moe = true;
        try T.expectError(error.InjectedMoeFail, runRouted(&g, 1));
        try T.expect(Fake.st.ended[0]);
        try T.expect(!Fake.st.ended[1]);
        try T.expectEqual(@as(usize, 0), Fake.st.calls_after_end);
        try T.expectEqual(@as(usize, 1), Fake.st.overlap_off[0]);
        try T.expectEqual(@as(usize, 0), Fake.st.overlap_off[1]);
        try T.expectEqual(@as(usize, 1), Fake.st.barriers[1]);
        try T.expect(!session.overlap_open);
    }
}

test "Qwen4 UTQ overlap: same-encoder unwind closes active spans once and stays disarmed after explicit close" {
    // Error during Span 1 closes overlap once on the open encoder.
    {
        Fake.reset();
        var session = Session.init(T.allocator, .{});
        try session.begin();
        defer {
            session.discard();
            session.deinit() catch unreachable;
        }
        var g: Harness = .{ .backend = .{ .commands = &session } };
        g.utq.?.moe.fail_gate = true;
        try T.expectError(error.InjectedGateUpFail, runRouted(&g, 1));
        try T.expectEqual(@as(usize, 1), Fake.st.overlap_on[0]);
        try T.expectEqual(@as(usize, 1), Fake.st.overlap_off[0]);
        try T.expect(!Fake.st.held[0]);
        try T.expectEqual(@as(usize, 0), Fake.st.calls_after_end);
    }
    // Explicit close after Span 1 disarms unwind when Span 2 stays non-overlapping (rows == 2 -> .quick).
    {
        Fake.reset();
        var session = Session.init(T.allocator, .{});
        try session.begin();
        defer {
            session.discard();
            session.deinit() catch unreachable;
        }
        var g: Harness = .{ .backend = .{ .commands = &session }, .fail_project = true };
        try T.expectError(error.InjectedProjectFail, runRouted(&g, 2));
        try T.expectEqual(@as(usize, 1), Fake.st.overlap_on[0]);
        try T.expectEqual(@as(usize, 1), Fake.st.overlap_off[0]);
        try T.expect(!Fake.st.held[0]);
        try T.expectEqual(@as(usize, 0), Fake.st.calls_after_end);
    }
    // Error during Span 2 without rollover closes Span 2 once on the open encoder.
    {
        Fake.reset();
        var session = Session.init(T.allocator, .{});
        try session.begin();
        defer {
            session.discard();
            session.deinit() catch unreachable;
        }
        var g: Harness = .{ .backend = .{ .commands = &session }, .fail_project = true };
        try T.expectError(error.InjectedProjectFail, runRouted(&g, 1));
        try T.expectEqual(@as(usize, 2), Fake.st.overlap_on[0]);
        try T.expectEqual(@as(usize, 2), Fake.st.overlap_off[0]);
        try T.expect(!Fake.st.held[0]);
        try T.expectEqual(@as(usize, 0), Fake.st.calls_after_end);
    }
    // Error in moe.encode after ops.forward closed Span 2 does not emit a duplicate overlap(false) or barrier.
    {
        Fake.reset();
        var session = Session.init(T.allocator, .{});
        try session.begin();
        defer {
            session.discard();
            session.deinit() catch unreachable;
        }
        var g: Harness = .{ .backend = .{ .commands = &session } };
        g.utq.?.moe.fail_moe = true;
        try T.expectError(error.InjectedMoeFail, runRouted(&g, 1));
        try T.expectEqual(@as(usize, 2), Fake.st.overlap_on[0]);
        try T.expectEqual(@as(usize, 2), Fake.st.overlap_off[0]);
        try T.expectEqual(@as(usize, 0), Fake.st.barriers[0]);
        try T.expect(!Fake.st.held[0]);
        try T.expectEqual(@as(usize, 0), Fake.st.calls_after_end);
    }
}
