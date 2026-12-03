//! Decode's shared expert owns a stream and TFQ scratch; fork/join events become edges in a captured graph.
const cuda = @import("cuda");
const moe = @import("cuda_moe.zig");
const fw = @import("cuda_forward.zig");
const dense_exl3 = @import("cuda_dense_exl3.zig");
const schedule = @import("cuda_shared_schedule.zig");
pub const Side = struct {
    s: cuda.Stream,
    fork: cuda.Event,
    join: cuda.Event,
    tfq3: ?cuda.tfq3.Kernels = null,
    tfq5: ?cuda.tfq5.Kernels = null,
    exl3_dense: ?dense_exl3.Runner = null,

    pub fn init(d: *const cuda.Driver, m: *const fw.Modules) !Side {
        var self: Side = .{ .s = try cuda.Stream.init(d, true), .fork = undefined, .join = undefined };
        errdefer self.s.deinit();
        self.fork = try cuda.Event.init(d, false);
        errdefer self.fork.deinit();
        self.join = try cuda.Event.init(d, false);
        errdefer self.join.deinit();
        errdefer self.freeScratch();
        if (m.tfq3) |k| {
            self.tfq3 = k;
            const t = &self.tfq3.?;
            t.xrot = null;
            t.yr = null;
            t.act_rot = null;
            t.xrot_elems = 0;
            t.yr_elems = 0;
            t.act_rot_elems = 0;
            // Retain the parent's split-K choice and row chunking; handles are borrowed, all scratch is private.
            try t.reserve(k.xrot_elems, k.yr_elems, 0);
        }
        if (m.tfq5) |k| {
            self.tfq5 = k;
            const t = &self.tfq5.?;
            t.xrot = null;
            t.partials = null;
            t.moe_act = null;
            t.xrot_elems = 0;
            t.partials_floats = 0;
            t.moe_act_floats = 0;
            try t.reserve(k.xrot_elems, k.partials_floats);
        }
        if (m.exl3_dense) |*k| {
            self.exl3_dense = try dense_exl3.Runner.cloneForSide(k, d, self.s);
        }
        return self;
    }
    fn freeScratch(self: *Side) void {
        if (self.tfq3) |*k| {
            if (k.xrot) |*b| b.free();
            if (k.yr) |*b| b.free();
        }
        if (self.tfq5) |*k| {
            if (k.xrot) |*b| b.free();
            if (k.partials) |*b| b.free();
        }
        if (self.exl3_dense) |*k| {
            k.freeScratch();
        }
        self.tfq3 = null;
        self.tfq5 = null;
        self.exl3_dense = null;
    }
    pub fn deinit(self: *Side) void {
        cuda.completion.drain(self.s.d, self.s, "GLM shared expert did not drain before scratch release");
        self.freeScratch();
        self.join.deinit();
        self.fork.deinit();
        self.s.deinit();
    }
    pub fn run(self: *Side, k: moe.Kernels, main: cuda.Stream, l: moe.Layer, b: moe.Scratch, x: u64, stride: usize, rows: usize, out: u64) !void {
        var shared = k;
        shared.prof = null; // The main FFN span encloses both branches; profiling events are main-stream-owned.
        shared.set.tfq3 = if (self.tfq3) |*t| t else null;
        shared.set.tfq5 = if (self.tfq5) |*t| t else null;
        shared.set.exl3_dense = if (self.exl3_dense) |*t| t else null;
        var work: Work = .{ .side = self, .main = main, .k = k, .shared_k = shared, .l = l, .b = b, .x = x, .stride = stride, .rows = rows, .out = out };
        try schedule.run(&work);
    }
    const Work = struct {
        side: *Side,
        main: cuda.Stream,
        k: moe.Kernels,
        shared_k: moe.Kernels,
        l: moe.Layer,
        b: moe.Scratch,
        x: u64,
        stride: usize,
        rows: usize,
        out: u64,
        pub fn fork(w: *Work) !void {
            try w.side.fork.record(w.main);
            try w.side.s.wait(w.side.fork);
        }
        pub fn shared(w: *Work) !void {
            try moe.project(w.shared_k, w.side.s, w.l, w.b, w.x, w.stride, 0, w.rows);
        }
        pub fn ready(w: *Work) !void {
            try w.side.join.record(w.side.s);
        }
        pub fn routed(w: *Work) !void {
            try moe.body(w.k, w.main, w.l, w.b, w.x, w.stride, w.rows, false);
        }
        pub fn join(w: *Work) !void {
            try w.main.wait(w.side.join);
        }
        pub fn combine(w: *Work) !void {
            try moe.separate(w.k, w.main, w.l, w.b, w.rows, w.out);
        }
        pub fn recover(w: *Work) void {
            // Even a partially enqueued side branch must join before callers reuse its scratch.
            w.ready() catch {
                cuda.completion.drain(w.side.s.d, w.side.s, "GLM failed shared branch did not drain");
                return;
            };
            w.join() catch cuda.completion.drain(w.side.s.d, w.side.s, "GLM failed shared branch did not join");
        }
    };
};

const std = @import("std");
const abi = cuda.abi;
const TestDriver = struct {
    var next: u64 = 0x100000;
    var live: usize = 0;
    var allocs: usize = 0;
    var destroys: usize = 0;
    fn alloc(p: *u64, n: usize) callconv(.c) c_int {
        allocs += 1;
        p.* = next;
        next += n + 4096;
        live += 1;
        return 0;
    }
    fn free(_: u64) callconv(.c) c_int {
        live -= 1;
        return 0;
    }
    fn stream(p: *abi.Stream, _: c_uint) callconv(.c) c_int {
        p.* = @ptrFromInt(1);
        return 0;
    }
    fn event(p: *abi.Event, _: c_uint) callconv(.c) c_int {
        p.* = @ptrFromInt(2);
        return 0;
    }
    fn destroyEvent(_: abi.Event) callconv(.c) c_int {
        destroys += 1;
        return 0;
    }
    fn destroyStream(_: abi.Stream) callconv(.c) c_int {
        destroys += 1;
        return 0;
    }
    fn sync(_: abi.Stream) callconv(.c) c_int {
        return 0;
    }
};
test "GLM shared expert: private dense scratch keeps plan capacities, borrowed modules, and allocation failures release owners" {
    var d: cuda.Driver = undefined;
    d.api.cuMemAlloc_v2 = TestDriver.alloc;
    d.api.cuMemFree_v2 = TestDriver.free;
    d.api.cuStreamCreate = TestDriver.stream;
    d.api.cuEventCreate = TestDriver.event;
    d.api.cuEventDestroy_v2 = TestDriver.destroyEvent;
    d.api.cuStreamDestroy_v2 = TestDriver.destroyStream;
    d.api.cuStreamSynchronize = TestDriver.sync;
    var m: fw.Modules = undefined;
    var t3: cuda.tfq3.Kernels = undefined;
    t3.d = &d;
    t3.xrot_elems = 512;
    t3.yr_elems = 1024;
    t3.act_rot_elems = 4096;
    t3.xrot = .{ .d = &d, .ptr = 0x1000, .len = 1024 };
    t3.yr = .{ .d = &d, .ptr = 0x2000, .len = 4096 };
    t3.act_rot = .{ .d = &d, .ptr = 0x3000, .len = 8192 };
    var t5: cuda.tfq5.Kernels = undefined;
    t5.d = &d;
    t5.xrot_elems = 512;
    t5.partials_floats = 1024;
    t5.moe_act_floats = 4096;
    t5.xrot = t3.xrot;
    t5.partials = t3.yr;
    t5.moe_act = t3.act_rot;
    m.tfq3 = t3;
    m.tfq5 = t5;
    m.exl3_dense = null;
    for (0..5) |failure| {
        TestDriver.live = 0;
        TestDriver.allocs = 0;
        TestDriver.destroys = 0;
        const usage = cuda.memory.usage(false);
        const previous = try cuda.setAllocationLimit(if (failure == 0) null else usage.device + usage.host + ([_]u64{ 0, 1024, 5120, 6144 })[failure - 1]);
        defer _ = cuda.setAllocationLimit(previous) catch unreachable;
        if (failure == 0) {
            var side = try Side.init(&d, &m);
            try std.testing.expectEqual(@as(usize, 4), TestDriver.live);
            try std.testing.expect(side.tfq3.?.xrot.?.ptr != t3.xrot.?.ptr);
            try std.testing.expect(side.tfq5.?.xrot.?.ptr != side.tfq3.?.xrot.?.ptr);
            try std.testing.expectEqual(t3.yr_elems, side.tfq3.?.yr_elems);
            try std.testing.expectEqual(t5.partials_floats, side.tfq5.?.partials_floats);
            try std.testing.expect(side.tfq3.?.act_rot == null and side.tfq5.?.moe_act == null);
            side.deinit();
        } else try std.testing.expectError(error.OutOfDeviceMemory, Side.init(&d, &m));
        try std.testing.expectEqual(@as(usize, 0), TestDriver.live);
        try std.testing.expectEqual(@as(usize, 3), TestDriver.destroys);
        try std.testing.expectEqual(@as(u64, 0x1000), m.tfq3.?.xrot.?.ptr);
        try std.testing.expectEqual(@as(u64, 0x3000), m.tfq5.?.moe_act.?.ptr);
    }
}

test "GLM shared expert: actual fork and join CUDA calls retain stream and event identities" {
    const Record = struct {
        var rows: [6][3]usize = undefined;
        var n: usize = 0;
        fn event(e: abi.Event, s: abi.Stream) callconv(.c) c_int {
            rows[n] = .{ 0, @intFromPtr(e), @intFromPtr(s) };
            n += 1;
            return 0;
        }
        fn wait(s: abi.Stream, e: abi.Event, flags: c_uint) callconv(.c) c_int {
            std.debug.assert(flags == 0);
            rows[n] = .{ 1, @intFromPtr(s), @intFromPtr(e) };
            n += 1;
            return 0;
        }
    };
    var d: cuda.Driver = undefined;
    d.api.cuEventRecord = Record.event;
    d.api.cuStreamWaitEvent = Record.wait;
    var side: Side = .{ .s = .{ .d = &d, .handle = @ptrFromInt(2) }, .fork = .{ .d = &d, .handle = @ptrFromInt(10) }, .join = .{ .d = &d, .handle = @ptrFromInt(11) } };
    var w: Side.Work = .{ .side = &side, .main = .{ .d = &d, .handle = @ptrFromInt(1) }, .k = undefined, .shared_k = undefined, .l = undefined, .b = undefined, .x = 0, .stride = 0, .rows = 0, .out = 0 };
    Record.n = 0;
    try w.fork();
    try w.ready();
    try w.join();
    const want = [4][3]usize{ .{ 0, 10, 1 }, .{ 1, 2, 10 }, .{ 0, 11, 2 }, .{ 1, 1, 11 } };
    try std.testing.expectEqualDeep(want, Record.rows[0..4].*);
    Record.n = 0;
    w.recover();
    try std.testing.expectEqualDeep(want[2..4].*, Record.rows[0..2].*);
}
