//! Qwen4 Metal attention output gate past hc_pointwise's 128-row cap: each element as one uncapped launch has it.
const std = @import("std");
const cfg = @import("config.zig");
const pw = @import("core").hc_pointwise;
const metal_gpu = @import("metal_gpu.zig");

const Mock = struct {
    pub const Dispatch = struct { pipe: usize, at: [4]u64, params: pw.Params, groups: usize, threads: usize };
    pub const State = struct {
        dispatches: [8]Dispatch = undefined,
        count: usize = 0,
        pending: Dispatch = undefined,
    };
    pub const Size = struct {
        width: usize,
        height: usize,
        depth: usize,
        pub fn of(x: usize, y: usize, z: usize) @This() {
            return .{ .width = x, .height = y, .depth = z };
        }
    };
    pub const CompileOptions = struct {
        pub fn mlx() @This() {
            return .{};
        }
    };
    pub const Device = struct { id: usize = 1 };
    pub const Queue = struct { id: usize = 1 };
    pub const Buffer = struct {
        addr: u64,
        len: usize,
        pub fn deviceId(_: @This()) usize {
            return 1;
        }
        pub fn length(b: @This()) usize {
            return b.len;
        }
        pub fn gpuAddress(b: @This()) u64 {
            return b.addr;
        }
        pub fn deinit(_: @This()) void {}
    };
    pub const Library = struct {
        pub fn fromSource(_: Device, _: []const u8, _: CompileOptions) !@This() {
            return .{};
        }
        pub fn deinit(_: @This()) void {}
    };
    pub const Pipeline = struct {
        idx: usize,
        pub fn init(_: Device, _: Library, name: []const u8, _: bool) !@This() {
            return .{ .idx = if (std.mem.eql(u8, name, "qwen4_hc_pointwise")) 0 else return error.UnknownKernel };
        }
        pub fn maxThreads(_: @This()) usize {
            return 256;
        }
        pub fn deinit(_: @This()) void {}
    };
    pub const ComputeEncoder = struct {
        st: *State,
        pub fn deviceId(_: @This()) usize {
            return 1;
        }
        pub fn setPipeline(e: @This(), p: Pipeline) void {
            e.st.pending = .{ .pipe = p.idx, .at = @splat(0), .params = undefined, .groups = 0, .threads = 0 };
        }
        pub fn setBuffer(e: @This(), b: Buffer, offset: usize, index: usize) void {
            e.st.pending.at[index] = b.addr + offset;
        }
        pub fn setBytes(e: @This(), bytes: []const u8, index: usize) void {
            std.debug.assert(index == 4 and bytes.len == @sizeOf(pw.Params));
            e.st.pending.params = std.mem.bytesToValue(pw.Params, bytes);
        }
        pub fn dispatchGroups(e: @This(), g: Size, t: Size) void {
            e.st.pending.groups = g.width * g.height * g.depth;
            e.st.pending.threads = t.width * t.height * t.depth;
            e.st.dispatches[e.st.count] = e.st.pending;
            e.st.count += 1;
        }
        pub fn barrier(_: @This()) void {}
    };
    pub const CommandSession = struct {
        queue: Queue = .{},
        st: *State,
        pub fn encoder(s: *@This()) !ComputeEncoder {
            return .{ .st = s.st };
        }
    };
};

const Gpu = metal_gpu.Gpu(Mock);
const Tensor = @import("arena.zig").Arena(Gpu.Storage).Tensor;
const Kernels = @typeInfo(@FieldType(Gpu, "pointwise")).optional.child;
const hidden = 512; // two 256-wide gate groups
const stride = 2 * hidden + 128; // a projection row: gate halves plus columns the gate skips
const attn_at: u64 = 0x1000_0000;
const x_at: u64 = 0x2000_0000;
const qn_at: u64 = 0x3000_0000;
const y_at: u64 = 0x4000_0000;

/// The gate input a kernel element `i` of a launch over `p` reads, as `hc_pointwise.metal` indexes it.
fn branchIndex(p: pw.Params, i: u64) u64 {
    const row = i / @as(u64, @intCast(p.hidden));
    const d = i % @as(u64, @intCast(p.hidden));
    const gd: u64 = @intCast(p.gate_dim);
    return row * @as(u64, @intCast(p.gate_stride)) + (d / gd) * (2 * gd) + gd + d % gd;
}

fn gate(st: *Mock.State, rows: usize, rounding: pw.Rounding) !void {
    var session: Mock.CommandSession = .{ .st = st };
    var storage: Gpu.Storage = .{ .device = .{}, .queue = .{}, .commands = &session };
    var c: cfg.Config = undefined;
    var g: Gpu = .{ .backend = &storage, .c = &c, .rounding = rounding, .pointwise = try Kernels.load(.{}, "", false) };
    defer g.pointwise.?.deinit();
    const attn: Tensor = .{ .buffer = .{ .addr = attn_at, .len = rows * hidden * 2 + 64 }, .offset = 0, .rows = rows, .width = hidden, .kind = .bf16 };
    const x: Tensor = .{ .buffer = .{ .addr = x_at, .len = rows * stride * 2 }, .offset = 0, .rows = rows, .width = stride, .kind = .bf16 };
    const y: Tensor = .{ .buffer = .{ .addr = y_at, .len = rows * hidden * 2 }, .offset = 0, .rows = rows, .width = hidden, .kind = .bf16 };
    st.count = 0;
    try g.outputGate(.{ .addr = qn_at, .len = hidden * 2 }, attn, x, y);
}

fn expectUncapped(d: Mock.Dispatch, rows: usize, rounding: pw.Rounding) !void {
    const want: pw.Params = .{ .rows = @intCast(rows), .hidden = hidden, .streams = 1, .op = .output_gate, .round_mid = rounding, .gate_stride = stride, .gate_dim = 256 };
    try std.testing.expectEqual(want, d.params);
    try std.testing.expectEqual(@as(usize, 0), d.pipe);
    try std.testing.expectEqual((rows * hidden + 255) / 256, d.groups);
    try std.testing.expectEqual(@as(usize, 256), d.threads);
}

test "Qwen4 Metal output gate: up to 128 rows is the single launch it always was" {
    var st: Mock.State = .{};
    for ([_]pw.Rounding{ .native, .hf }) |rounding| for ([_]usize{ 1, 2, 127, 128 }) |rows| {
        try gate(&st, rows, rounding);
        try std.testing.expectEqual(@as(usize, 1), st.count);
        try expectUncapped(st.dispatches[0], rows, rounding);
        try std.testing.expectEqual([4]u64{ attn_at, x_at, qn_at, y_at }, st.dispatches[0].at);
    };
}

test "Qwen4 Metal output gate: past 128 rows every element reads and writes what one uncapped launch would" {
    var st: Mock.State = .{};
    for ([_]usize{ 129, 130, 256, 300, 513 }) |rows| {
        try gate(&st, rows, .hf);
        try std.testing.expectEqual((rows + 127) / 128, st.count);
        const all: pw.Params = .{ .rows = @intCast(rows), .hidden = hidden, .streams = 1, .op = .output_gate, .round_mid = .hf, .gate_stride = stride, .gate_dim = 256 };
        const seen = try std.testing.allocator.alloc(u8, rows * hidden);
        defer std.testing.allocator.free(seen);
        @memset(seen, 0);
        var from: usize = 0;
        for (st.dispatches[0..st.count]) |d| {
            const n: usize = @min(128, rows - from);
            try expectUncapped(d, n, .hf);
            try std.testing.expectEqual(qn_at, d.at[2]);
            for (0..n * hidden) |i| {
                const e = from * hidden + i; // this element's index in one uncapped launch
                try std.testing.expectEqual(attn_at + 2 * e, d.at[0] + 2 * i);
                try std.testing.expectEqual(x_at + 2 * branchIndex(all, e), d.at[1] + 2 * branchIndex(d.params, i));
                try std.testing.expectEqual(y_at + 2 * e, d.at[3] + 2 * i);
                seen[e] += 1;
            }
            from += n;
        }
        try std.testing.expectEqual(rows, from);
        for (seen) |k| try std.testing.expectEqual(@as(u8, 1), k);
    }
}
