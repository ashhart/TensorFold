//! Regression tests for Qwen4 Metal 128-row slicing past the hc_layout and hc_pointwise per-launch caps.
const std = @import("std");
const cfg = @import("config.zig");
const h = @import("hc_layout.zig");
const metal_gpu = @import("metal_gpu.zig");
const metal_hc = @import("metal_hc.zig");
const core = @import("core");

const Mock = struct {
    const pointwise = metal_hc.Kernels(Mock).names.len;
    pub const Dispatch = struct { op: usize, rows: usize, in_off: usize, gate_off: usize = 0, out_off: usize };
    pub const State = struct {
        dispatches: [16]Dispatch = undefined,
        count: usize = 0,
        pipe: usize = 0,
        in_off: usize = 0,
        gate_off: usize = 0,
        out_off: usize = 0,
        rows: usize = 0,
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
    pub const Queue = struct {
        id: usize = 1,
        pub fn deviceId(q: @This()) usize {
            return q.id;
        }
    };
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
            return .{ .idx = if (std.mem.eql(u8, name, "qwen4_hc_pointwise")) pointwise else pointwise + 1 };
        }
        pub fn maxThreads(_: @This()) usize {
            return 1024;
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
            if (e.st.pipe == pointwise and index == 1) e.st.gate_off = offset;
            if ((e.st.pipe == 0 and index == 2) or (e.st.pipe == 1 and index == 4) or (e.st.pipe == 2 and index == 2) or (e.st.pipe == pointwise and index == 3))
                e.st.out_off = offset;
        }
        pub fn setBytes(e: @This(), bytes: []const u8, _: usize) void {
            if (e.st.pipe == pointwise) e.st.rows = @intCast(std.mem.bytesToValue(core.hc_pointwise.Params, bytes[0..@sizeOf(core.hc_pointwise.Params)]).rows);
        }
        pub fn dispatchGroups(e: @This(), g: Size, thr: Size) void {
            if (e.st.pipe < pointwise) return e.dispatchThreads(g, thr);
            if (e.st.pipe > pointwise) return;
            e.st.dispatches[e.st.count] = .{ .op = pointwise, .rows = e.st.rows, .in_off = e.st.in_off, .gate_off = e.st.gate_off, .out_off = e.st.out_off };
            e.st.count += 1;
        }
        pub fn dispatchThreads(e: @This(), g: Size, _: Size) void {
            if (e.st.pipe >= pointwise) return;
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
        pub fn copy(_: *@This(), _: Buffer, _: usize, _: Buffer, _: usize, _: usize) !void {}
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

test "Qwen4 Metal batch bounds: indexed attention slices its output gate past 128 rows into 128-row chunks" {
    const a = std.testing.allocator;
    const t = std.testing;
    const Gpu = metal_gpu.Gpu(Mock);
    const Arena = @import("arena.zig").Arena(Gpu.Storage);
    const Model = @import("model.zig").Model(Gpu.Storage);
    const Range = @import("state_layout.zig").Range;
    const Layout = @import("state_layout.zig").Layout;
    const View = @import("state.zig").State(Gpu.Storage).View;
    var p: cfg.Problem = .{};
    var c = try cfg.parse(a, @embedFile("fixtures/native-dense.json"), &p);
    defer c.deinit();
    c.context = 512;
    const geometry = try @import("native_admission.zig").check(&c, .metal, &p);
    var st: Mock.State = .{};
    var session: Mock.CommandSession = .{ .st = &st };
    var storage: Gpu.Storage = .{ .device = .{}, .queue = .{}, .commands = &session };
    var g: Gpu = .{
        .backend = &storage,
        .c = &c,
        .rounding = .hf,
        .pointwise = try core.hc_pointwise_metal_adapter(core.hc_pointwise, Mock).Kernels.load(storage.device, "", false),
        .attention = try @import("metal_attention.zig").Kernels(Mock).loadMetal4(a, storage.device, geometry, false),
        .rope = .{ .addr = 0x20000000, .len = (3 + c.rotary / 2) * 4 },
    };
    defer g.pointwise.?.deinit();
    defer g.attention.?.deinit();
    const State = struct {
        layout: Layout,
        base_pos: usize = 0,
        pub fn kv(_: *const @This(), r: Range) !View {
            return .{ .buffer = .{ .addr = 0x30000000 + r.offset, .len = r.bytes }, .offset = 0, .len = r.bytes };
        }
    };
    const state: State = .{ .layout = try Layout.of(&c, 512) };
    const norm = struct {
        fn at(addr: u64, len: usize) Model.Norm {
            return .{ .buffer = .{ .addr = addr, .len = len }, .centered = false, .prepared = true };
        }
    }.at;
    const w: Model.Indexed = .{ .q = undefined, .k = undefined, .v = undefined, .index = undefined, .out = undefined, .qn = norm(0x21000000, 1024), .kn = norm(0x22000000, 1024), .iqn = norm(0x23000000, c.index_dim * 4), .ikn = norm(0x24000000, c.index_dim * 4) };
    const x_wide = geometry.projectionWidth();
    const y_wide = c.heads * c.head_dim;
    for ([_]usize{ 128, 130, 256 }) |rows| {
        st.count = 0;
        var scratch: Arena = .{ .backend = &storage, .buffer = .{ .addr = 0x40000000, .len = 64 << 20 }, .capacity = 64 << 20 };
        const x: Arena.Tensor = .{ .buffer = .{ .addr = 0x50000000, .len = rows * x_wide * 2 }, .offset = 0, .rows = rows, .width = x_wide, .kind = .bf16 };
        const y: Arena.Tensor = .{ .buffer = .{ .addr = 0x60000000, .len = rows * y_wide * 2 }, .offset = 0, .rows = rows, .width = y_wide, .kind = .bf16 };
        try g.indexed(&scratch, w, &state, 1, x, y);
        const first = st.dispatches[0];
        try t.expectEqual(Mock.Dispatch{ .op = Mock.pointwise, .rows = 128, .in_off = first.in_off, .out_off = 0 }, first);
        try t.expectEqual(@as(usize, if (rows > 128) 2 else 1), st.count);
        if (rows > 128) try t.expectEqual(Mock.Dispatch{ .op = Mock.pointwise, .rows = rows - 128, .in_off = first.in_off + 128 * y_wide * 2, .gate_off = 128 * x_wide * 2, .out_off = 128 * y_wide * 2 }, st.dispatches[1]);
    }
}
