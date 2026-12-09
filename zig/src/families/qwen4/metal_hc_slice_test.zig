//! Regression test for Qwen4 Metal hcNorm/hcMix 128-row slicing past hc_layout's per-launch cap.
const std = @import("std");
const cfg = @import("config.zig");
const h = @import("hc_layout.zig");
const metal_gpu = @import("metal_gpu.zig");
const metal_hc = @import("metal_hc.zig");

const Mock = struct {
    pub const Dispatch = struct { op: usize, rows: usize, in_off: usize, out_off: usize };
    pub const State = struct {
        dispatches: [16]Dispatch = undefined,
        count: usize = 0,
        pipe: usize = 0,
        in_off: usize = 0,
        out_off: usize = 0,
    };
    pub const objc = struct {
        pub const Id = usize;
        pub const Pool = struct {
            pub fn push() @This() {
                return .{};
            }
            pub fn pop(_: @This()) void {}
        };
        pub fn msg(comptime R: type, target: Id, _: anytype, _: anytype) R {
            return target;
        }
    };
    pub const Size = struct {
        width: usize,
        height: usize,
        depth: usize,
        pub fn of(x: usize, y: usize, z: usize) @This() {
            return .{ .width = x, .height = y, .depth = z };
        }
    };
    pub const ResourceOptions = struct {
        pub const shared: u32 = 0;
        pub const private: u32 = 1;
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
        owner: usize = 1,
        pub fn deviceId(b: @This()) usize {
            return b.owner;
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
            for (metal_hc.Kernels(Mock).names, 0..) |n, i| if (std.mem.eql(u8, n, name)) return .{ .idx = i };
            return error.UnknownKernel;
        }
        pub fn maxThreads(_: @This()) usize {
            return 256;
        }
        pub fn simdWidth(_: @This()) usize {
            return 32;
        }
        pub fn deinit(_: @This()) void {}
    };
    pub const ComputeEncoder = struct {
        st: *State,
        owner: usize = 1,
        pub fn deviceId(e: @This()) usize {
            return e.owner;
        }
        pub fn setPipeline(e: @This(), p: Pipeline) void {
            e.st.pipe = p.idx;
        }
        pub fn setBuffer(e: @This(), _: Buffer, offset: usize, index: usize) void {
            if (index == 0) e.st.in_off = offset;
            if ((e.st.pipe == 0 and index == 2) or (e.st.pipe == 1 and index == 4) or (e.st.pipe == 2 and index == 2))
                e.st.out_off = offset;
        }
        pub fn setBytes(_: @This(), _: []const u8, _: usize) void {}
        pub fn dispatchGroups(e: @This(), g: Size, _: Size) void {
            e.st.dispatches[e.st.count] = .{ .op = e.st.pipe, .rows = g.height, .in_off = e.st.in_off, .out_off = e.st.out_off };
            e.st.count += 1;
        }
        pub fn dispatchThreads(e: @This(), g: Size, _: Size) void {
            e.st.dispatches[e.st.count] = .{ .op = e.st.pipe, .rows = g.height, .in_off = e.st.in_off, .out_off = e.st.out_off };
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

test "Qwen4 Metal hcNorm and hcMix slice batches past 128 rows into 128-row chunks" {
    const Gpu = metal_gpu.Gpu(Mock);
    const Tensor = @import("arena.zig").Arena(Gpu.Storage).Tensor;
    var st: Mock.State = .{};
    var session: Mock.CommandSession = .{ .st = &st };
    var storage: Gpu.Storage = .{ .device = .{}, .queue = .{}, .commands = &session };
    var c: cfg.Config = undefined;
    c.hidden = 256;
    c.streams = 4;
    const rows: usize = 130;
    const wide = c.wide();
    var g: Gpu = .{
        .backend = &storage,
        .c = &c,
        .rounding = .hf,
        .hc = try metal_hc.Kernels(Mock).load(std.testing.allocator, .{}, .{ .hidden = c.hidden, .streams = c.streams }),
    };
    defer g.hc.?.deinit();

    const x_bytes = rows * wide * 2;
    const s_bytes = rows * (wide / 256) * 4;
    const mix_bytes = rows * c.hidden * 2;
    const x: Tensor = .{ .buffer = .{ .addr = 0x1000000, .len = x_bytes }, .offset = 0, .rows = rows, .width = wide, .kind = .bf16 };
    const sums: Tensor = .{ .buffer = .{ .addr = 0x2000000, .len = s_bytes }, .offset = 0, .rows = rows, .width = wide / 256, .kind = .f32 };
    const y: Tensor = .{ .buffer = .{ .addr = 0x3000000, .len = x_bytes }, .offset = 0, .rows = rows, .width = wide, .kind = .bf16 };
    const up: Tensor = .{ .buffer = .{ .addr = 0x4000000, .len = x_bytes }, .offset = 0, .rows = rows, .width = wide, .kind = .bf16 };
    const mixed: Tensor = .{ .buffer = .{ .addr = 0x6000000, .len = mix_bytes }, .offset = 0, .rows = rows, .width = c.hidden, .kind = .bf16 };
    const norm_w = @import("model.zig").Model(Gpu.Storage).Norm{ .buffer = .{ .addr = 0x5000000, .len = wide * 4 }, .centered = false, .prepared = true };

    try g.hcNorm(norm_w, x, sums, y, 1e-6);
    try std.testing.expectEqual(@as(usize, 4), st.count);
    try std.testing.expectEqual(Mock.Dispatch{ .op = 0, .rows = 128, .in_off = 0, .out_off = 0 }, st.dispatches[0]);
    try std.testing.expectEqual(Mock.Dispatch{ .op = 1, .rows = 128, .in_off = 0, .out_off = 0 }, st.dispatches[1]);
    try std.testing.expectEqual(Mock.Dispatch{ .op = 0, .rows = 2, .in_off = 128 * wide * 2, .out_off = 128 * (wide / 256) * 4 }, st.dispatches[2]);
    try std.testing.expectEqual(Mock.Dispatch{ .op = 1, .rows = 2, .in_off = 128 * wide * 2, .out_off = 128 * wide * 2 }, st.dispatches[3]);

    st.count = 0;
    try g.hcMix(up, x, mixed, sums);
    try std.testing.expectEqual(@as(usize, 2), st.count);
    try std.testing.expectEqual(Mock.Dispatch{ .op = 2, .rows = 128, .in_off = 0, .out_off = 0 }, st.dispatches[0]);
    try std.testing.expectEqual(Mock.Dispatch{ .op = 2, .rows = 2, .in_off = 128 * wide * 2, .out_off = 128 * c.hidden * 2 }, st.dispatches[1]);
    _ = h;
}
