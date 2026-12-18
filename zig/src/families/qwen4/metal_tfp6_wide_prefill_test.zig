//! Host regression tests for Metal TFP6 wide prefill on Metal 3+ (split last-only GDN and 128-row output_gate).
const std = @import("std");
const t = std.testing;
const cfg = @import("config.zig");
const core = @import("core");
const cuda_gdn = @import("cuda_gdn.zig");
const metal_gdn = @import("metal_gdn.zig");
const metal_gpu = @import("metal_gpu.zig");
const metal_attention = @import("metal_attention.zig");
const metal_ple = @import("metal_ple.zig");

const Mock = struct {
    pub const Dispatch = struct {
        pipe: []const u8,
        gx: usize,
        gy: usize,
        gz: usize,
        tx: usize,
        in0_off: usize,
        in1_off: usize,
        out_off: usize,
        fast_args: ?metal_gdn.FastArgs = null,
        pt_params: ?core.hc_pointwise.Params = null,
    };
    pub const CopyRec = struct { dst_off: usize, src_off: usize, len: usize };
    pub const State = struct {
        dispatches: [64]Dispatch = undefined,
        count: usize = 0,
        copies: [1024]CopyRec = undefined,
        copy_count: usize = 0,
        pipe: []const u8 = "",
        in0_off: usize = 0,
        in1_off: usize = 0,
        out_off: usize = 0,
        fast_args: ?metal_gdn.FastArgs = null,
        pt_params: ?core.hc_pointwise.Params = null,
        fn reset(s: *@This()) void {
            s.count = 0;
            s.copy_count = 0;
            s.pipe = "";
            s.in0_off = 0;
            s.in1_off = 0;
            s.out_off = 0;
            s.fast_args = null;
            s.pt_params = null;
        }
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
    pub const Device = struct {
        id: usize = 1,
        has_tensor_units: bool = false,
        pub fn tensorUnits(d: @This()) bool {
            return d.has_tensor_units;
        }
    };
    pub const Queue = struct {
        id: usize = 1,
        pub fn isMetal4(_: @This()) bool {
            return false;
        }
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
        name: []const u8,
        pub fn init(_: Device, _: Library, name: []const u8, _: bool) !@This() {
            return .{ .name = name };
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
            e.st.pipe = p.name;
            e.st.fast_args = null;
            e.st.pt_params = null;
        }
        pub fn setBuffer(e: @This(), _: Buffer, offset: usize, index: usize) void {
            if (index == 0) e.st.in0_off = offset;
            if (index == 1) e.st.in1_off = offset;
            if (index == 3) e.st.out_off = offset;
        }
        pub fn setBytes(e: @This(), bytes: []const u8, index: usize) void {
            if (bytes.len == @sizeOf(metal_gdn.FastArgs) and (index == 3 or index == 9)) {
                e.st.fast_args = std.mem.bytesToValue(metal_gdn.FastArgs, bytes[0..@sizeOf(metal_gdn.FastArgs)]);
            }
            if (bytes.len == @sizeOf(core.hc_pointwise.Params) and index == 4) {
                e.st.pt_params = std.mem.bytesToValue(core.hc_pointwise.Params, bytes[0..@sizeOf(core.hc_pointwise.Params)]);
            }
        }
        fn record(e: @This(), g: Size, thr: Size) void {
            if (e.st.count < e.st.dispatches.len) {
                e.st.dispatches[e.st.count] = .{
                    .pipe = e.st.pipe,
                    .gx = g.width,
                    .gy = g.height,
                    .gz = g.depth,
                    .tx = thr.width,
                    .in0_off = e.st.in0_off,
                    .in1_off = e.st.in1_off,
                    .out_off = e.st.out_off,
                    .fast_args = e.st.fast_args,
                    .pt_params = e.st.pt_params,
                };
            }
            e.st.count += 1;
        }
        pub fn dispatchGroups(e: @This(), g: Size, thr: Size) void {
            e.record(g, thr);
        }
        pub fn dispatchThreads(e: @This(), g: Size, thr: Size) void {
            e.record(g, thr);
        }
        pub fn barrier(_: @This()) void {}
    };
    pub const CommandSession = struct {
        queue: Queue = .{},
        st: *State,
        pub fn encoder(s: *@This()) !ComputeEncoder {
            return .{ .st = s.st };
        }
        pub fn copy(s: *@This(), _: Buffer, dst_off: usize, _: Buffer, src_off: usize, len: usize) !void {
            if (s.st.copy_count < s.st.copies.len) {
                s.st.copies[s.st.copy_count] = .{ .dst_off = dst_off, .src_off = src_off, .len = len };
            }
            s.st.copy_count += 1;
        }
    };
};

fn gdnViews(p: cuda_gdn.Params, last_only: bool) ![10]metal_gdn.Kernels(Mock).View {
    const s = try cuda_gdn.sizes(p);
    const needs = [_]usize{
        s.projection,
        s.conv_state,
        s.state,
        s.conv_weight,
        s.scalar,
        s.scalar,
        s.norm,
        s.output,
        if (last_only) s.conv_state else try cuda_gdn.extent(p, s.conv_state),
        if (last_only) s.state else s.snapshots,
    };
    var views: [10]metal_gdn.Kernels(Mock).View = undefined;
    var base: u64 = 0x10000000;
    for (&views, needs) |*v, n| {
        const len = std.mem.alignForward(usize, @max(n, 16), 16);
        v.* = .{ .buffer = .{ .addr = base, .len = len }, .len = n };
        base += @as(u64, @intCast(len)) + 0x10000;
    }
    return views;
}

test "Qwen4 Metal TFP6 wide prefill: GDN loads split last-only on Metal 3 and keeps default chain untouched" {
    const Gdn = metal_gdn.Kernels(Mock);
    for ([_]bool{ false, true }) |tu| {
        var st: Mock.State = .{};
        const enc: Mock.ComputeEncoder = .{ .st = &st };
        var k = try Gdn.loadMetal4(.{ .has_tensor_units = tu }, "gdn", 1, 2, .silu, false);
        defer k.deinit();
        try t.expect(k.supportsLastOnly());
        try t.expect(k.fast_step != null and k.fast_norm != null and k.fast_norm_b4 != null);
        try t.expect(k.fast_r1 == null and k.fast_batch_r1 == null and k.fast_batch_step == null and k.chunk_nax == null);
        // Default 16-row pass without last_only keeps qwen4_gdn_chain.
        const p16: cuda_gdn.Params = .{ .rows = 16, .keys = 1, .values = 2, .eps = 1e-6 };
        try k.encode(enc, p16, try gdnViews(p16, false));
        try t.expectEqual(@as(usize, 1), st.count);
        try t.expectEqualStrings("qwen4_gdn_chain", st.dispatches[0].pipe);
        // Single-row last_only also keeps qwen4_gdn_chain.
        st.reset();
        const p1: cuda_gdn.Params = .{ .rows = 1, .keys = 1, .values = 2, .eps = 1e-6 };
        try k.encodeLastOnly(enc, p1, try gdnViews(p1, true), true);
        try t.expectEqual(@as(usize, 1), st.count);
        try t.expectEqualStrings("qwen4_gdn_chain", st.dispatches[0].pipe);
        // Widened 256-row last_only prompt pass runs pure Metal 3 split recurrence + b4 norm-gate.
        st.reset();
        const p256: cuda_gdn.Params = .{ .rows = 256, .keys = 1, .values = 2, .eps = 1e-6 };
        try k.encodeLastOnly(enc, p256, try gdnViews(p256, true), true);
        try t.expectEqual(@as(usize, 2), st.count);
        try t.expectEqualStrings("qwen4_gdn_step_split", st.dispatches[0].pipe);
        try t.expectEqual(@as(usize, 2), st.dispatches[0].gx);
        try t.expectEqual(@as(usize, 4), st.dispatches[0].gy);
        try t.expectEqual(@as(usize, 256), st.dispatches[0].tx);
        try t.expectEqual(@as(u32, 256), st.dispatches[0].fast_args.?.rows);
        try t.expectEqual(@as(u32, 1), st.dispatches[0].fast_args.?.last_only);
        try t.expectEqualStrings("qwen4_gdn_norm_gate_b4", st.dispatches[1].pipe);
        try t.expectEqual(@as(usize, 2), st.dispatches[1].gx);
        try t.expectEqual(@as(usize, 64), st.dispatches[1].gy);
        try t.expectEqual(@as(usize, 128), st.dispatches[1].tx);
        try t.expectEqual(@as(u32, 256), st.dispatches[1].fast_args.?.rows);
    }
}

test "Qwen4 Metal TFP6 wide prefill: Gpu reports last-only without metal4_kernels and slices output_gate at 128" {
    const Gpu = metal_gpu.Gpu(Mock);
    const Arena = @import("arena.zig").Arena(Gpu.Storage);
    const Tensor = Arena.Tensor;
    const Pointwise = core.hc_pointwise_metal_adapter(core.hc_pointwise, Mock);
    const Model = @import("model.zig").Model(Gpu.Storage);
    const Layout = @import("state_layout.zig").Layout;
    var p: cfg.Problem = .{};
    var c = try cfg.parse(t.allocator, @embedFile("fixtures/native-dense.json"), &p);
    defer c.deinit();
    c.context = 512;
    const geom = try @import("native_admission.zig").check(&c, .metal, &p);
    const layout = try Layout.of(&c, 512);
    for ([_]bool{ false, true }) |tu| {
        var st: Mock.State = .{};
        var session: Mock.CommandSession = .{ .st = &st };
        var storage: Gpu.Storage = .{ .device = .{ .has_tensor_units = tu }, .queue = .{}, .commands = &session };
        try t.expect(!storage.metal4_kernels);
        var g: Gpu = .{
            .backend = &storage,
            .c = &c,
            .rounding = .hf,
            .pointwise = try Pointwise.Kernels.load(storage.device, "pt", false),
            .gdn = try metal_gdn.Kernels(Mock).loadMetal4(storage.device, "gdn", c.key_heads, c.value_heads, if (c.gate == .silu) .silu else .sigmoid, false),
            .attention = try metal_attention.Kernels(Mock).loadMetal4(t.allocator, storage.device, geom, false),
            .lexical = try metal_ple.Kernels(Mock).load(t.allocator, storage.device, &c),
            .rope = .{ .addr = 0x20000000, .len = (3 + c.rotary / 2) * 4 },
        };
        defer {
            g.lexical.?.deinit();
            g.attention.?.deinit();
            g.gdn.?.deinit();
            g.pointwise.?.deinit();
        }
        try t.expect(g.bf16 == null);
        try t.expect(g.supportsLastStateOnly());
        const FakeState = struct {
            layout: Layout,
            base_pos: usize = 0,
            pub fn kv(_: *const @This(), r: @import("state_layout.zig").Range) !@import("state.zig").State(Gpu.Storage).View {
                return .{ .buffer = .{ .addr = 0x30000000 + r.offset, .len = r.bytes }, .offset = 0, .len = r.bytes };
            }
            pub fn current(_: *const @This(), r: @import("state_layout.zig").Range) !@import("state.zig").State(Gpu.Storage).View {
                return .{ .buffer = .{ .addr = 0x38000000 + r.offset, .len = r.bytes }, .offset = 0, .len = r.bytes };
            }
            pub fn rowSpan(_: *const @This(), r: @import("state_layout.zig").Range) !@import("state.zig").State(Gpu.Storage).View {
                return .{ .buffer = .{ .addr = 0x39000000 + r.offset, .len = r.bytes }, .offset = 0, .len = r.bytes };
            }
            pub fn row(_: *const @This(), _: usize, r: @import("state_layout.zig").Range) !@import("state.zig").State(Gpu.Storage).View {
                return .{ .buffer = .{ .addr = 0x39000000 + r.offset, .len = r.bytes }, .offset = 0, .len = r.bytes };
            }
        };
        const w_idx: Model.Indexed = .{
            .q = undefined,
            .k = undefined,
            .v = undefined,
            .index = undefined,
            .out = undefined,
            .qn = .{ .buffer = .{ .addr = 0x21000000, .len = 1024 }, .centered = false, .prepared = true },
            .kn = .{ .buffer = .{ .addr = 0x22000000, .len = 1024 }, .centered = false, .prepared = true },
            .iqn = .{ .buffer = .{ .addr = 0x23000000, .len = c.index_dim * 4 }, .centered = false, .prepared = true },
            .ikn = .{ .buffer = .{ .addr = 0x24000000, .len = c.index_dim * 4 }, .centered = false, .prepared = true },
        };
        for ([_]usize{ 256, 130 }) |rows| {
            st.reset();
            var scratch: Arena = .{ .backend = &storage, .buffer = .{ .addr = 0x40000000, .len = 64 << 20 }, .capacity = 64 << 20 };
            const x_w = geom.projectionWidth();
            const y_w = c.heads * c.head_dim;
            const x: Tensor = .{ .buffer = .{ .addr = 0x50000000, .len = rows * x_w * 2 }, .offset = 0, .rows = rows, .width = x_w, .kind = .bf16 };
            const y: Tensor = .{ .buffer = .{ .addr = 0x60000000, .len = rows * y_w * 2 }, .offset = 0, .rows = rows, .width = y_w, .kind = .bf16 };
            const fake_state: FakeState = .{ .layout = layout };
            try g.indexed(&scratch, w_idx, &fake_state, 1, x, y);
            var pt_count: usize = 0;
            var pt_rows: [4]c_int = undefined;
            var pt_x_off: [4]usize = undefined;
            var pt_y_off: [4]usize = undefined;
            for (st.dispatches[0..st.count]) |d| if (std.mem.eql(u8, d.pipe, "qwen4_hc_pointwise")) {
                pt_rows[pt_count] = d.pt_params.?.rows;
                pt_x_off[pt_count] = d.in1_off;
                pt_y_off[pt_count] = d.out_off;
                try t.expectEqual(core.hc_pointwise.Op.output_gate, d.pt_params.?.op);
                pt_count += 1;
            };
            try t.expectEqual(@as(usize, 2), pt_count);
            try t.expectEqual(@as(c_int, 128), pt_rows[0]);
            try t.expectEqual(@as(c_int, @intCast(rows - 128)), pt_rows[1]);
            try t.expectEqual(@as(usize, 0), pt_x_off[0]);
            try t.expectEqual(@as(usize, 128 * x_w * 2), pt_x_off[1]);
            try t.expectEqual(@as(usize, 0), pt_y_off[0]);
            try t.expectEqual(@as(usize, 128 * y_w * 2), pt_y_off[1]);
        }
        // PLE last_only at 256 rows writes only the final tail slice (rows * wide * 2).
        const wide = c.wide();
        const tail_bytes = (c.ple_conv - 1) * c.ngram * wide * 2;
        const w_ple: Model.Ple = .{
            .table = undefined,
            .policy = undefined,
            .key = undefined,
            .value = undefined,
            .key_norm = .{ .buffer = .{ .addr = 0x25000000, .len = wide * 4 }, .centered = false, .prepared = true },
            .query_norm = .{ .buffer = .{ .addr = 0x26000000, .len = wide * 4 }, .centered = false, .prepared = true },
            .conv_norm = .{ .buffer = .{ .addr = 0x27000000, .len = wide * 4 }, .centered = false, .prepared = true },
            .conv = .{ .addr = 0x28000000, .len = wide * c.ple_conv * 4 },
        };
        st.reset();
        g.last_state_only = true;
        var scratch: Arena = .{ .backend = &storage, .buffer = .{ .addr = 0x40000000, .len = 64 << 20 }, .capacity = 64 << 20 };
        const fake_state: FakeState = .{ .layout = layout };
        const proj: Tensor = .{ .buffer = .{ .addr = 0x51000000, .len = 256 * (wide + c.hidden) * 2 }, .offset = 0, .rows = 256, .width = wide + c.hidden, .kind = .bf16 };
        const h_t: Tensor = .{ .buffer = .{ .addr = 0x52000000, .len = 256 * wide * 2 }, .offset = 0, .rows = 256, .width = wide, .kind = .bf16 };
        const gated: Tensor = .{ .buffer = .{ .addr = 0x53000000, .len = 256 * wide * 2 }, .offset = 0, .rows = 256, .width = wide, .kind = .bf16 };
        const normed: Tensor = .{ .buffer = .{ .addr = 0x54000000, .len = 256 * wide * 2 }, .offset = 0, .rows = 256, .width = wide, .kind = .bf16 };
        const cin: Tensor = .{ .buffer = .{ .addr = 0x55000000, .len = tail_bytes + 256 * wide * 2 }, .offset = 0, .rows = (c.ple_conv - 1) * c.ngram + 256, .width = wide, .kind = .bf16 };
        try g.ple(&scratch, w_ple, &fake_state, 0, proj, h_t, gated, normed, cin);
        try t.expectEqual(@as(usize, 3), st.copy_count);
        try t.expectEqual(@as(usize, 256 * wide * 2), st.copies[2].src_off);
        try t.expectEqual(tail_bytes, st.copies[2].len);
        // Delta through metal_gpu at 256 rows dispatches split last-only GDN without metal4_kernels.
        st.reset();
        const gp: cuda_gdn.Params = .{ .rows = 256, .keys = c.key_heads, .values = c.value_heads, .eps = c.eps, .gate = if (c.gate == .silu) .silu else .sigmoid };
        const gs = try cuda_gdn.sizes(gp);
        const w_lin: Model.Linear = .{
            .qkv = undefined,
            .z = undefined,
            .b = undefined,
            .a = undefined,
            .out = undefined,
            .conv = .{ .addr = 0x29000000, .len = gs.conv_weight },
            .conv_bf16 = false,
            .alog = .{ .addr = 0x2a000000, .len = gs.scalar },
            .dt = .{ .addr = 0x2b000000, .len = gs.scalar },
            .norm = .{ .buffer = .{ .addr = 0x2c000000, .len = gs.norm }, .centered = false, .prepared = true },
        };
        const gx: Tensor = .{ .buffer = .{ .addr = 0x56000000, .len = gs.projection }, .offset = 0, .rows = 256, .width = gs.projection / (256 * 2), .kind = .bf16 };
        const gy: Tensor = .{ .buffer = .{ .addr = 0x57000000, .len = gs.output }, .offset = 0, .rows = 256, .width = c.valueWidth(), .kind = .bf16 };
        const gsums: Tensor = .{ .buffer = .{ .addr = 0x58000000, .len = gs.sums }, .offset = 0, .rows = 256, .width = c.valueWidth() / 32, .kind = .f32 };
        try g.delta(w_lin, &fake_state, 0, gx, gy, gsums);
        try t.expectEqual(@as(usize, 2), st.count);
        try t.expectEqualStrings("qwen4_gdn_step_split", st.dispatches[0].pipe);
        try t.expectEqual(@as(u32, 256), st.dispatches[0].fast_args.?.rows);
        try t.expectEqual(@as(u32, 1), st.dispatches[0].fast_args.?.last_only);
        try t.expectEqualStrings("qwen4_gdn_norm_gate_b4", st.dispatches[1].pipe);
    }
}
