//! Host default-off bit-exact dispatch and mode-isolation regressions for Metal 4 NAX INT8 prefill.
const std = @import("std");
const core = @import("core");
const fast_ops = @import("metal_gpu_fast.zig");
const exl3_nax = @import("metal_exl3_nax.zig");

pub const Mock = struct {
    pub const CommandSession = struct {};
    pub const objc = struct {
        pub const Pool = struct {
            pub fn push() @This() {
                return .{};
            }
            pub fn pop(_: @This()) void {}
        };
    };
    pub const ResourceUsage = struct {
        pub const read: u32 = 1;
    };
    pub const ResourceOptions = struct {
        pub const private: u32 = 0;
        pub const shared: u32 = 1;
    };
    pub const CompileOptions = struct {
        pub fn mlx() @This() {
            return .{};
        }
    };
    pub const Size = struct {
        width: usize,
        height: usize,
        depth: usize,
        pub fn of(w: usize, h: usize, d: usize) @This() {
            return .{ .width = w, .height = h, .depth = d };
        }
    };
    pub const State = struct {
        libs_loaded: usize = 0,
        live_pipes: usize = 0,
        live_bufs: usize = 0,
        pipe_count: usize = 0,
        pipe_names: [64][]const u8 = undefined,
        log: std.ArrayList(u8) = .empty,
        pub fn note(st: *State, a: std.mem.Allocator, tag: []const u8, id: u64) void {
            st.log.print(a, "{s}:{x};", .{ tag, id }) catch unreachable;
        }
        pub fn hasPipe(st: *const State, prefix: []const u8) bool {
            for (st.pipe_names[0..st.pipe_count]) |n| if (std.mem.startsWith(u8, n, prefix)) return true;
            return false;
        }
    };
    pub const Device = struct {
        a: std.mem.Allocator,
        id: usize = 1,
        st: *State,
        has_tensor_units: bool = true,
        has_metal4: bool = true,
        pub fn tensorUnits(d: @This()) bool {
            return d.has_tensor_units;
        }
        pub fn hasMetal4(d: @This()) bool {
            return d.has_metal4;
        }
        pub fn buffer(d: @This(), _: usize, _: u32) !Buffer {
            d.st.live_bufs += 1;
            return .{ .st = d.st, .addr = 0x1000 + d.st.live_bufs * 64 };
        }
    };
    pub const Queue = struct {
        m4: bool = true,
        pub fn isMetal4(q: @This()) bool {
            return q.m4;
        }
    };
    pub const Buffer = struct {
        pub fn deviceId(_: @This()) usize {
            return 1;
        }
        st: *State,
        addr: u64,
        pub fn gpuAddress(b: @This()) u64 {
            return b.addr;
        }
        pub fn contents(_: @This()) []u8 {
            return &.{};
        }
        pub fn slice(_: @This(), comptime T: type, len: usize) []T {
            return @as([*]T, @ptrFromInt(@alignOf(T)))[0..len];
        }
        pub fn length(_: @This()) usize {
            return 0;
        }
        pub fn deinit(b: @This()) void {
            b.st.live_bufs -= 1;
        }
    };
    pub const Library = struct {
        pub fn fromSource(d: Device, _: []const u8, _: CompileOptions) !@This() {
            d.st.libs_loaded += 1;
            return .{};
        }
        pub fn fromSourceNoLog(d: Device, _: []const u8, _: CompileOptions) !@This() {
            d.st.libs_loaded += 1;
            return .{};
        }
        pub fn deinit(_: @This()) void {}
    };
    pub const Pipeline = struct {
        st: *State,
        id: u64 = 0,
        name: []const u8 = "",
        pub fn init(d: Device, _: Library, name: []const u8, _: bool) !@This() {
            d.st.live_pipes += 1;
            return .{ .st = d.st, .id = 0x9000 + d.st.live_pipes, .name = name };
        }
        pub fn initOptional(d: Device, _: Library, name: []const u8, _: bool) !@This() {
            d.st.live_pipes += 1;
            return .{ .st = d.st, .id = 0x9000 + d.st.live_pipes, .name = name };
        }
        pub fn simdWidth(_: @This()) usize {
            return 32;
        }
        pub fn maxThreads(_: @This()) usize {
            return 256;
        }
        pub fn deinit(p: @This()) void {
            if (p.id >= 0x9000) p.st.live_pipes -= 1;
        }
    };
    pub const ComputeEncoder = struct {
        a: std.mem.Allocator,
        st: *State,
        pub fn deviceId(_: @This()) usize {
            return 1;
        }
        pub fn useResource(e: @This(), b: Buffer, _: u32) void {
            e.st.note(e.a, "use", b.addr);
        }
        pub fn setPipeline(e: @This(), p: Pipeline) void {
            e.st.note(e.a, "pipe", p.id);
            if (p.name.len > 0 and e.st.pipe_count < e.st.pipe_names.len) {
                e.st.pipe_names[e.st.pipe_count] = p.name;
                e.st.pipe_count += 1;
            }
        }
        pub fn setBuffer(e: @This(), b: Buffer, off: usize, idx: usize) void {
            e.st.note(e.a, "buf", (b.addr << 16) ^ (@as(u64, off) << 4) ^ idx);
        }
        pub fn setBytes(e: @This(), data: []const u8, idx: usize) void {
            e.st.note(e.a, "arg", std.hash.Wyhash.hash(idx, data));
        }
        pub fn dispatchGroups(e: @This(), g: Size, t: Size) void {
            e.st.note(e.a, "disp", (g.width << 20) ^ (g.height << 10) ^ g.depth ^ t.width);
        }
        pub fn barrier(e: @This()) void {
            e.st.note(e.a, "bar", 1);
        }
    };
};

const FakeBf16 = struct {
    a: std.mem.Allocator,
    st: *Mock.State,
    pub fn hcNormFused(s: *const @This(), _: Mock.ComputeEncoder, rows: usize, hidden: usize, streams: usize, _: f32, h: Mock.Buffer, h_off: usize, nw: Mock.Buffer, y: Mock.Buffer, y_off: usize) void {
        s.st.note(s.a, "bf16_norm", rows ^ hidden ^ streams ^ h.addr ^ h_off ^ nw.addr ^ y.addr ^ y_off);
    }
    pub fn encodeHcDownInject(s: *const @This(), _: Mock.ComputeEncoder, dp: core.weight_only.Params, ip: core.weight_only.Params, x: Mock.Buffer, x_off: usize, dw: Mock.Buffer, iw: Mock.Buffer, low: Mock.Buffer, low_off: usize, _: usize, inj: Mock.Buffer, inj_off: usize, _: usize, streams: u32) void {
        s.st.note(s.a, "bf16_down_inj", @as(u64, @intCast(dp.rows)) ^ @as(u64, @intCast(ip.n)) ^ x.addr ^ x_off ^ dw.addr ^ iw.addr ^ low.addr ^ low_off ^ inj.addr ^ inj_off ^ streams);
    }
    pub fn encode(s: *const @This(), _: Mock.ComputeEncoder, dp: core.weight_only.Params, x: Mock.Buffer, x_off: usize, w: Mock.Buffer, y: Mock.Buffer, y_off: usize, _: usize, _: usize, _: bool) void {
        s.st.note(s.a, "bf16_encode", @as(u64, @intCast(dp.rows)) ^ x.addr ^ x_off ^ w.addr ^ y.addr ^ y_off);
    }
    pub fn encodeAct(s: *const @This(), _: Mock.ComputeEncoder, dp: core.weight_only.Params, x: Mock.Buffer, x_off: usize, dw: Mock.Buffer, low: Mock.Buffer, low_off: usize, _: usize, _: usize, _: u32, streams: u32, _: bool) void {
        s.st.note(s.a, "bf16_down_act", @as(u64, @intCast(dp.rows)) ^ x.addr ^ x_off ^ dw.addr ^ low.addr ^ low_off ^ streams);
    }
    pub fn hcUpMix(s: *const @This(), _: Mock.ComputeEncoder, rows: usize, hidden: usize, low_w: usize, streams: usize, low: Mock.Buffer, low_off: usize, uw: Mock.Buffer, n: Mock.Buffer, n_off: usize, mix: Mock.Buffer, mix_off: usize) void {
        s.st.note(s.a, "bf16_up_mix", rows ^ hidden ^ low_w ^ streams ^ low.addr ^ low_off ^ uw.addr ^ n.addr ^ n_off ^ mix.addr ^ mix_off);
    }
    pub fn hcWritebackNorm(s: *const @This(), _: Mock.ComputeEncoder, rows: usize, hidden: usize, streams: usize, rm: u32, _: f32, h: Mock.Buffer, h_off: usize, br: Mock.Buffer, br_off: usize, inj: Mock.Buffer, inj_off: usize, nw: Mock.Buffer, pn: Mock.Buffer) void {
        s.st.note(s.a, "bf16_wb_norm", rows ^ hidden ^ streams ^ rm ^ h.addr ^ h_off ^ br.addr ^ br_off ^ inj.addr ^ inj_off ^ nw.addr ^ pn.addr);
    }
    pub fn embedBroadcast(_: *const @This(), _: Mock.ComputeEncoder, _: Mock.Buffer, _: usize, _: Mock.Buffer, _: usize, _: usize, _: usize, _: usize) void {}
};

const FakeExl3 = struct {
    a: std.mem.Allocator,
    st: *Mock.State,
    pub fn project(s: *@This(), _: Mock.ComputeEncoder, w: anytype, x: anytype, y: anytype) !void {
        s.st.note(s.a, "exl3_default", w.weight.addr ^ x.buffer.addr ^ x.offset ^ y.buffer.addr ^ y.offset ^ x.rows);
    }
};

pub const FakeGpu = struct {
    pub const Metal = Mock;
    // Instantiate the production HC dispatch; this BF16 fixture has no MLX4 pipeline.
    pub const ProjectionKernels = core.weight_only_metal_adapter(core.weight_only, Mock);
    pub const projection_rows: usize = 8192;
    const Backend = struct { device: Mock.Device, queue: Mock.Queue, metal4_kernels: bool = true };
    const Cfg = struct {
        hidden: usize = 2048,
        streams: usize = 4,
        eps: f32 = 1e-6,
        experts: usize = 256,
        top_k: usize = 8,
        intermediate: usize = 512,
        quant: struct {
            mode: enum { bf16, exl3 } = .bf16,
            default: struct { format: core.weight_only.Format = .bf16 } = .{},
        } = .{},

        pub fn wide(c: @This()) usize {
            return c.hidden * c.streams;
        }
    };
    backend: Backend,
    c: Cfg = .{},
    rounding: core.hc_pointwise.Rounding = .hf,
    bf16: ?FakeBf16,
    projection: ?struct { scalar: ProjectionKernels.Kernels } = null,
    exl3: ?FakeExl3,
    int8_prefill: fast_ops.Int8Prefill(Mock) = .{},
    pre_normed: ?Mock.Buffer,
    pre_normed_rows: usize = 128,
    enc: Mock.ComputeEncoder,
    pub fn encoder(g: *@This()) !Mock.ComputeEncoder {
        return g.enc;
    }
};

pub const Tensor = struct {
    buffer: Mock.Buffer,
    offset: usize = 0,
    rows: usize,
    width: usize,

    pub fn bytes(t: @This()) !usize {
        return t.rows * t.width * 2;
    }
};
pub const Norm = struct { prepared: bool = true, buffer: Mock.Buffer };
pub const Mat = struct {
    weight: Mock.Buffer,
    scales: Mock.Buffer,
    biases: Mock.Buffer,
    params: core.weight_only.Params,
    exl3_halves: u16 = 0,
    exl3_codebook: enum { inst3, mcg, mul1 } = .mul1,
};
pub const Hc = struct { norm: Norm, down: Mat, up: Mat, inject: ?Mat };

fn runAll(g: *FakeGpu, st: *Mock.State) !void {
    const b = struct {
        fn mk(s: *Mock.State, addr: u64) Mock.Buffer {
            return .{ .st = s, .addr = addr };
        }
    }.mk;
    const bf16_p = core.weight_only.Params{ .rows = 64, .n = 256, .k = 8192, .group = 64, .format = .bf16, .scale_kind = .bf16 };
    const up_p = core.weight_only.Params{ .rows = 64, .n = 8192, .k = 256, .group = 64, .format = .bf16, .scale_kind = .bf16 };
    const inj_p = core.weight_only.Params{ .rows = 64, .n = 4, .k = 8192, .group = 64, .format = .bf16, .scale_kind = .bf16 };
    const hc = Hc{
        .norm = .{ .buffer = b(st, 0x100) },
        .down = .{ .weight = b(st, 0x110), .scales = b(st, 0x111), .biases = b(st, 0x112), .params = bf16_p },
        .up = .{ .weight = b(st, 0x120), .scales = b(st, 0x121), .biases = b(st, 0x122), .params = up_p },
        .inject = .{ .weight = b(st, 0x130), .scales = b(st, 0x131), .biases = b(st, 0x132), .params = inj_p },
    };
    const h = Tensor{ .buffer = b(st, 0x200), .rows = 64, .width = 8192 };
    const normed = Tensor{ .buffer = b(st, 0x210), .rows = 64, .width = 8192 };
    const low = Tensor{ .buffer = b(st, 0x220), .rows = 64, .width = 256 };
    const mixed = Tensor{ .buffer = b(st, 0x230), .rows = 64, .width = 2048 };
    const inj = Tensor{ .buffer = b(st, 0x240), .rows = 64, .width = 4 };
    const br = Tensor{ .buffer = b(st, 0x250), .rows = 64, .width = 2048 };
    try std.testing.expect(try fast_ops.hcFused(g, hc, h, normed, low, mixed, @as(?Tensor, inj), 1e-6));
    try std.testing.expect(try fast_ops.hcWritebackNorm(g, h, br, inj, hc.norm, 1e-6));
    try std.testing.expect(try fast_ops.hcFusedPreNormed(g, hc, 64, low, mixed, @as(?Tensor, inj)));
    const exw = Mat{
        .weight = b(st, 0x300),
        .scales = b(st, 0x310),
        .biases = b(st, 0x320),
        .params = .{ .rows = 64, .n = 256, .k = 2048, .group = 64, .format = .bf16, .scale_kind = .bf16 },
        .exl3_halves = 8,
        .exl3_codebook = .mul1,
    };
    const dx = Tensor{ .buffer = b(st, 0x330), .rows = 64, .width = 2048 };
    const dy = Tensor{ .buffer = b(st, 0x340), .rows = 64, .width = 256 };
    try fast_ops.projectExl3(g, exw, dx, dy);
}

test "Qwen4 INT8 prefill default-off: zero shaders loaded and bit-exact dispatch sequence vs baseline" {
    const a = std.testing.allocator;
    var base_st: Mock.State = .{};
    defer base_st.log.deinit(a);
    var base_gpu = FakeGpu{
        .backend = .{ .device = .{ .a = a, .st = &base_st }, .queue = .{} },
        .bf16 = .{ .a = a, .st = &base_st },
        .exl3 = .{ .a = a, .st = &base_st },
        .pre_normed = .{ .st = &base_st, .addr = 0x900 },
        .enc = .{ .a = a, .st = &base_st },
    };
    try runAll(&base_gpu, &base_st);

    var off_st: Mock.State = .{};
    defer off_st.log.deinit(a);
    var off_gpu = FakeGpu{
        .backend = .{ .device = .{ .a = a, .st = &off_st }, .queue = .{} },
        .bf16 = .{ .a = a, .st = &off_st },
        .exl3 = .{ .a = a, .st = &off_st },
        .pre_normed = .{ .st = &off_st, .addr = 0x900 },
        .enc = .{ .a = a, .st = &off_st },
    };
    fast_ops.enableInt8Prefill(&off_gpu, a, false, true, false, false);
    try std.testing.expect(off_gpu.int8_prefill.hc == null);
    try std.testing.expect(off_gpu.int8_prefill.exl3 == null);
    try std.testing.expectEqual(@as(usize, 0), off_st.libs_loaded);
    try std.testing.expectEqual(@as(usize, 0), off_st.live_pipes);
    try runAll(&off_gpu, &off_st);
    try std.testing.expectEqualStrings(base_st.log.items, off_st.log.items);
    try std.testing.expectEqual(@as(usize, 0), off_st.libs_loaded);
    off_gpu.int8_prefill.deinit();

    // MoE EXL3 default-off: canGuFused stays true and all 4 routed stages stay on exact default NAX pipelines.
    const Moe = exl3_nax.Experts(Mock);
    var moe_base_st: Mock.State = .{};
    defer moe_base_st.log.deinit(a);
    var moe_off_st: Mock.State = .{};
    defer moe_off_st.log.deinit(a);
    const makeMoe = struct {
        fn build(alloc: std.mem.Allocator, s: *Mock.State) !Moe {
            const p = struct {
                fn mk(st: *Mock.State, id: u64) Mock.Pipeline {
                    return .{ .st = st, .id = id };
                }
            }.mk;
            const buf = struct {
                fn mk(st: *Mock.State, addr: u64) Mock.Buffer {
                    return .{ .st = st, .addr = addr };
                }
            }.mk;
            var layers: std.ArrayList(Moe.Layer) = .empty;
            try layers.append(alloc, .{ .slab = buf(s, 0x400), .gate = buf(s, 0x410), .up = buf(s, 0x420), .down = buf(s, 0x430), .nax_cb = 2 });
            return .{
                .a = alloc,
                .route = p(s, 1),
                .rot_gu_in = p(s, 2),
                .route_rot_gu_r1 = p(s, 3),
                .gu_matmul = p(s, 4),
                .swiglu_rot_in = p(s, 5),
                .down_matmul = p(s, 6),
                .rot_out_combine = p(s, 7),
                .nax = .{
                    .bucket = p(s, 10),
                    .route_bucket = p(s, 11),
                    .gu = .{ .{ p(s, 20), p(s, 21), p(s, 22), p(s, 23), p(s, 24) }, .{ p(s, 25), p(s, 26), p(s, 27), p(s, 28), p(s, 29) }, .{ p(s, 30), p(s, 31), p(s, 32), p(s, 33), p(s, 34) }, .{ p(s, 35), p(s, 36), p(s, 37), p(s, 38), p(s, 39) } },
                    .down = .{ .{ p(s, 40), p(s, 41), p(s, 42), p(s, 43), p(s, 44) }, .{ p(s, 45), p(s, 46), p(s, 47), p(s, 48), p(s, 49) }, .{ p(s, 50), p(s, 51), p(s, 52), p(s, 53), p(s, 54) }, .{ p(s, 55), p(s, 56), p(s, 57), p(s, 58), p(s, 59) } },
                    .gu_fused = .{ .{ p(s, 60), p(s, 61) }, .{ p(s, 62), p(s, 63) }, .{ p(s, 64), p(s, 65) }, .{ p(s, 66), p(s, 67) } },
                },
                .scratch = buf(s, 0x500),
                .r1_cnt = buf(s, 0x510),
                .max_rows = 64,
                .layers = layers,
            };
        }
    }.build;
    var moe_base = try makeMoe(a, &moe_base_st);
    defer moe_base.layers.deinit(a);
    var moe_off = try makeMoe(a, &moe_off_st);
    defer moe_off.layers.deinit(a);
    const PlainGpu = struct { c: FakeGpu.Cfg = .{} };
    var plain_gpu: PlainGpu = .{};
    const mx_b = Tensor{ .buffer = .{ .st = &moe_base_st, .addr = 0x600 }, .rows = 64, .width = 2048 };
    const mp_b = Tensor{ .buffer = .{ .st = &moe_base_st, .addr = 0x610 }, .rows = 64, .width = 8 };
    const mx_o = Tensor{ .buffer = .{ .st = &moe_off_st, .addr = 0x600 }, .rows = 64, .width = 2048 };
    const mp_o = Tensor{ .buffer = .{ .st = &moe_off_st, .addr = 0x610 }, .rows = 64, .width = 8 };
    try std.testing.expect(moe_base.canGuFused(&plain_gpu, 0, 64));
    try std.testing.expect(moe_off.canGuFused(&off_gpu, 0, 64));
    const enc_b: Mock.ComputeEncoder = .{ .a = a, .st = &moe_base_st };
    const enc_o: Mock.ComputeEncoder = .{ .a = a, .st = &moe_off_st };
    moe_base.encodeRotGuIn(enc_b, &plain_gpu, 0, mx_b, mp_b, true);
    moe_base.encodeGu(enc_b, &plain_gpu, 0, mx_b, mp_b, true);
    moe_base.encodeSwigluRot(enc_b, &plain_gpu, 0, 64, mp_b, true);
    moe_base.encodeDown(enc_b, &plain_gpu, 0, 64, mp_b, true);
    moe_off.encodeRotGuIn(enc_o, &off_gpu, 0, mx_o, mp_o, true);
    moe_off.encodeGu(enc_o, &off_gpu, 0, mx_o, mp_o, true);
    moe_off.encodeSwigluRot(enc_o, &off_gpu, 0, 64, mp_o, true);
    moe_off.encodeDown(enc_o, &off_gpu, 0, 64, mp_o, true);
    try std.testing.expectEqualStrings(moe_base_st.log.items, moe_off_st.log.items);
    try std.testing.expectEqual(@as(usize, 0), moe_off_st.libs_loaded);
}

test "Qwen4 INT8 prefill mode isolation: enabling one switch keeps the other two modes on default" {
    const a = std.testing.allocator;
    // HC only: exl3 stays null.
    {
        var st: Mock.State = .{};
        defer st.log.deinit(a);
        var g = FakeGpu{
            .backend = .{ .device = .{ .a = a, .st = &st }, .queue = .{} },
            .bf16 = .{ .a = a, .st = &st },
            .exl3 = .{ .a = a, .st = &st },
            .pre_normed = .{ .st = &st, .addr = 0x900 },
            .enc = .{ .a = a, .st = &st },
        };
        fast_ops.enableInt8Prefill(&g, a, true, true, false, false);
        defer g.int8_prefill.deinit();
        try std.testing.expect(g.int8_prefill.hc != null);
        try std.testing.expect(g.int8_prefill.exl3 == null);
    }
    // Dense only: hc stays null and MoE stays disabled.
    {
        var st: Mock.State = .{};
        defer st.log.deinit(a);
        var g = FakeGpu{
            .backend = .{ .device = .{ .a = a, .st = &st }, .queue = .{} },
            .bf16 = .{ .a = a, .st = &st },
            .exl3 = .{ .a = a, .st = &st },
            .pre_normed = .{ .st = &st, .addr = 0x900 },
            .enc = .{ .a = a, .st = &st },
        };
        fast_ops.enableInt8Prefill(&g, a, false, true, true, false);
        defer g.int8_prefill.deinit();
        try std.testing.expect(g.int8_prefill.hc == null);
        try std.testing.expect(g.int8_prefill.exl3 != null);
        try std.testing.expect(!g.int8_prefill.exl3.?.canMoe(64, 2048, 512, 2));
    }
    // MoE only: hc stays null and dense stays disabled.
    {
        var st: Mock.State = .{};
        defer st.log.deinit(a);
        var g = FakeGpu{
            .backend = .{ .device = .{ .a = a, .st = &st }, .queue = .{} },
            .bf16 = .{ .a = a, .st = &st },
            .exl3 = .{ .a = a, .st = &st },
            .pre_normed = .{ .st = &st, .addr = 0x900 },
            .enc = .{ .a = a, .st = &st },
        };
        fast_ops.enableInt8Prefill(&g, a, false, true, false, true);
        defer g.int8_prefill.deinit();
        try std.testing.expect(g.int8_prefill.hc == null);
        try std.testing.expect(g.int8_prefill.exl3 != null);
        try std.testing.expect(g.int8_prefill.exl3.?.canMoe(64, 2048, 512, 2));
        const b = Mock.Buffer{ .st = &st, .addr = 0x700 };
        try std.testing.expect(!g.int8_prefill.exl3.?.encodeDense(g.enc, b, b, b, b, 0, b, 0, 64, 2048, 256, 8, true));
    }
}

test "Qwen4 Metal fast projectPair refuses EXL3 matrices so trellis buffers never hit BF16 GEMV" {
    const a = std.testing.allocator;
    var st: Mock.State = .{};
    defer st.log.deinit(a);
    var g = FakeGpu{
        .backend = .{ .device = .{ .a = a, .st = &st }, .queue = .{} },
        .bf16 = .{ .a = a, .st = &st },
        .exl3 = .{ .a = a, .st = &st },
        .pre_normed = .{ .st = &st, .addr = 0x900 },
        .enc = .{ .a = a, .st = &st },
    };
    const b = Mock.Buffer{ .st = &st, .addr = 0x500 };
    const exw = Mat{
        .weight = b,
        .scales = b,
        .biases = b,
        .params = .{ .rows = 1, .n = 512, .k = 2048, .group = 64, .format = .bf16, .scale_kind = .bf16 },
        .exl3_halves = 8,
        .exl3_codebook = .mul1,
    };
    const x = Tensor{ .buffer = b, .rows = 1, .width = 2048 };
    const y0 = Tensor{ .buffer = b, .rows = 1, .width = 512 };
    const y1 = Tensor{ .buffer = b, .rows = 1, .width = 512 };
    try std.testing.expect(!try fast_ops.projectPair(&g, exw, exw, x, y0, y1));
    try std.testing.expectEqual(@as(usize, 0), st.log.items.len);
}
