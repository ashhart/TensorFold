//! Host regressions for Qwen4 Metal 4 MLX4 gating, row-invariance, and bounds validation.
const std = @import("std");
const t = std.testing;
const core = @import("core");
const wo = core.weight_only;
const fast_ops = @import("metal_gpu_fast.zig");

const Log = struct {
    dispatches: usize = 0,
    last_pipe: []const u8 = "",
};

const MockMetal = struct {
    pub const ResourceOptions = enum { private };
    pub const Device = struct {
        id: usize = 1,
        units: bool = true,
        pub fn buffer(d: Device, size: usize, _: ResourceOptions) !Buffer {
            return .{ .dev = d.id, .size = size };
        }
        pub fn tensorUnits(d: Device) bool {
            return d.units;
        }
    };
    pub const Queue = struct {
        pub fn isMetal4(_: Queue) bool {
            return true;
        }
    };
    pub const Buffer = struct {
        dev: usize = 1,
        addr: u64 = 0x1000,
        size: usize,
        pub fn deinit(_: Buffer) void {}
        pub fn deviceId(b: Buffer) usize {
            return b.dev;
        }
        pub fn gpuAddress(b: Buffer) u64 {
            return b.addr;
        }
        pub fn length(b: Buffer) usize {
            return b.size;
        }
    };
    pub const CompileOptions = struct {
        pub fn mlx() CompileOptions {
            return .{};
        }
    };
    pub const Library = struct {
        pub fn fromSource(_: Device, _: []const u8, _: CompileOptions) !Library {
            return .{};
        }
        pub fn deinit(_: Library) void {}
    };
    pub const Size = struct {
        width: usize,
        height: usize,
        depth: usize,
        pub fn of(w: usize, h: usize, d: usize) Size {
            return .{ .width = w, .height = h, .depth = d };
        }
    };
    pub const Pipeline = struct {
        name: []const u8,
        pub fn init(_: Device, _: Library, name: []const u8, _: bool) !Pipeline {
            return .{ .name = name };
        }
        pub fn initWithLog(_: Device, _: Library, name: []const u8, _: bool, _: []u8, _: *usize) !Pipeline {
            return .{ .name = name };
        }
        pub fn maxThreads(_: Pipeline) usize {
            return 256;
        }
        pub fn simdWidth(_: Pipeline) usize {
            return 32;
        }
        pub fn deinit(_: Pipeline) void {}
    };
    pub const ComputeEncoder = struct {
        dev: usize = 1,
        log: *Log,
        pub fn deviceId(e: ComputeEncoder) usize {
            return e.dev;
        }
        pub fn setPipeline(e: ComputeEncoder, p: Pipeline) void {
            e.log.last_pipe = p.name;
        }
        pub fn setBuffer(_: ComputeEncoder, _: Buffer, _: usize, _: usize) void {}
        pub fn setBytes(_: ComputeEncoder, _: []const u8, _: usize) void {}
        pub fn dispatchGroups(e: ComputeEncoder, _: Size, _: Size) void {
            e.log.dispatches += 1;
        }
        pub fn barrier(_: ComputeEncoder) void {}
    };
};

const Proj = core.weight_only_metal_adapter(wo, MockMetal);

fn view(addr: u64, size: usize) Proj.View {
    return .{ .buffer = .{ .addr = addr, .size = size }, .len = size };
}

fn viewAt(addr: u64, size: usize, offset: usize, len: usize) Proj.View {
    return .{ .buffer = .{ .addr = addr, .size = size }, .offset = offset, .len = len };
}

test "Qwen4 Metal 4 kernels: mlx4 default load keeps NAX16 off and encodeActOpt refuses OOB and invalid shapes" {
    var def_k = try Proj.Kernels.load(.{ .units = true }, "", false);
    defer def_k.deinit();
    try t.expect(def_k.hasFastMlx4());
    try t.expect(def_k.mlx4_nax16 == null);
    try t.expect(def_k.mlx4_nax16_act == null);

    var nax_k = try Proj.Kernels.loadWithOptions(.{ .units = true }, "", false, .{ .mlx4_nax = true });
    defer nax_k.deinit();
    try t.expect(nax_k.mlx4_nax16 != null);
    try t.expect(nax_k.mlx4_nax16_act != null);

    var log: Log = .{};
    const enc: MockMetal.ComputeEncoder = .{ .log = &log };
    const p: wo.Params = .{ .rows = 4, .n = 768, .k = 128, .format = .mlx4, .group = 64, .scale_kind = .bf16 };
    const x = view(0x100000, 4 * 128 * 2);
    const w = view(0x200000, 768 * 128 / 2);
    const s = view(0x300000, 768 * 2 * 2);
    const b = view(0x400000, 768 * 2 * 2);
    const out = view(0x500000, 4 * 768 * 2);

    // out_stride == 0 with out_col > 0 must be refused (prevents OOB GPU writes past out).
    try t.expectError(error.WeightOnlyShape, def_k.encodeActOpt(enc, p, x, w, s, b, out, 0, 16, 0, 1, false, true));
    try t.expectEqual(@as(usize, 0), log.dispatches);

    // Negative n must return WeightOnlyShape rather than panicking on @intCast.
    var neg_n = p;
    neg_n.n = -1;
    try t.expectError(error.WeightOnlyShape, def_k.encodeActOpt(enc, neg_n, x, w, s, b, out, 16, 0, 0, 1, false, true));
    try t.expectEqual(@as(usize, 0), log.dispatches);

    // act_mode != 0 with streams == 0 must be refused (prevents GPU divide-by-zero).
    try t.expectError(error.WeightOnlyShape, def_k.encodeActOpt(enc, p, x, w, s, b, out, 0, 0, 1, 0, false, true));
    try t.expectError(error.WeightOnlyShape, def_k.encodeActOpt(enc, p, x, w, s, b, out, 0, 0, 3, 1, false, true));
    try t.expectEqual(@as(usize, 0), log.dispatches);

    // Fallback path when !canFastMlx4 must also refuse nonzero out_col.
    const unaligned_x = viewAt(0x100000, 4 * 128 * 2 + 8, 2, 4 * 128 * 2);
    try t.expectError(error.WeightOnlyShape, def_k.encodeActOpt(enc, p, unaligned_x, w, s, b, out, 0, 8, 0, 1, false, true));
    try t.expectEqual(@as(usize, 0), log.dispatches);

    // Explicit allow_nax with NAX16 loaded stays consistent for rows=1, rows=2 (chunk tail), and rows=32.
    for ([_]c_int{ 1, 2, 32 }) |r| {
        var rp = p;
        rp.rows = r;
        const ru: usize = @intCast(r);
        try nax_k.encodeActOpt(enc, rp, view(0x100000, ru * 128 * 2), w, s, b, view(0x500000, ru * 768 * 2), 0, 0, 0, 1, true, true);
        try t.expectEqualStrings("tf_weight_only_mlx4_g64_nax16", log.last_pipe);
    }
}

test "Qwen4 Metal 4 kernels: mlx4 encodeMlx4HcUpMix and encodeMlx4GuSwiglu validate geometry and buffer sizes" {
    var k = try Proj.Kernels.load(.{ .units = true }, "", false);
    defer k.deinit();
    var log: Log = .{};
    const enc: MockMetal.ComputeEncoder = .{ .log = &log };

    const p: wo.Params = .{ .rows = 2, .n = 256, .k = 64, .format = .mlx4, .group = 64, .scale_kind = .bf16 };
    const low = view(0x100000, 2 * 64 * 2);
    const w = view(0x200000, 256 * 64 / 2);
    const s = view(0x300000, 256 * 1 * 2);
    const b = view(0x400000, 256 * 1 * 2);
    const normed = view(0x500000, 2 * 256 * 2);
    const mixed = view(0x600000, 2 * 64 * 2);

    try t.expectError(error.WeightOnlyShape, k.encodeMlx4HcUpMix(enc, p, low, w, s, b, normed, mixed, 64, 0, true));
    try t.expectError(error.WeightOnlyShape, k.encodeMlx4HcUpMix(enc, p, low, w, s, b, normed, mixed, 0, 4, true));
    try t.expectError(error.WeightOnlyShape, k.encodeMlx4HcUpMix(enc, p, low, w, s, b, normed, mixed, 32, 4, true));
    try t.expectError(error.WeightOnlyBuffer, k.encodeMlx4HcUpMix(enc, p, low, w, s, b, view(0x500000, 16), mixed, 64, 4, true));
    try t.expectError(error.WeightOnlyBuffer, k.encodeMlx4HcUpMix(enc, p, low, w, s, b, normed, view(0x600000, 16), 64, 4, true));
    try t.expectEqual(@as(usize, 0), log.dispatches);

    try k.encodeMlx4HcUpMix(enc, p, low, w, s, b, normed, mixed, 64, 4, true);
    try t.expectEqual(@as(usize, 1), log.dispatches);
    try t.expectEqualStrings("tf_weight_only_mlx4_g64_hc_up_mix_fast", log.last_pipe);

    const act = view(0x700000, 2 * 256 * 2);
    try t.expectError(error.WeightOnlyBuffer, k.encodeMlx4GuSwiglu(enc, p, low, w, s, b, w, s, b, view(0x700000, 16), true));
    try t.expectError(error.WeightOnlyBuffer, k.encodeMlx4GuSwiglu(enc, p, low, w, s, b, view(0x280000, 16), s, b, act, true));
    var bad_p = p;
    bad_p.rows = 0;
    try t.expectError(error.WeightOnlyShape, k.encodeMlx4GuSwiglu(enc, bad_p, low, w, s, b, w, s, b, act, true));
    try t.expectEqual(@as(usize, 1), log.dispatches);

    try k.encodeMlx4GuSwiglu(enc, p, low, w, s, b, w, s, b, act, true);
    try t.expectEqual(@as(usize, 2), log.dispatches);
    try t.expectEqualStrings("tf_weight_only_mlx4_g64_gu_swiglu_wide", log.last_pipe);
}

test "Qwen4 Metal 4 kernels: mlx4 fast dispatch honors metal4_kernels gate, solo/concurrent parity, and scale_kind" {
    const Tensor = struct {
        buffer: MockMetal.Buffer,
        offset: usize = 0,
        rows: usize,
        width: usize,
        pub fn bytes(self: @This()) !usize {
            return self.rows * self.width * 2;
        }
    };
    const Matrix = struct {
        params: wo.Params,
        exl3_halves: u8 = 0,
        weight: MockMetal.Buffer,
        scales: MockMetal.Buffer,
        biases: MockMetal.Buffer,
    };
    const FakeGpu = struct {
        pub const Metal = MockMetal;
        pub const ProjectionKernels = Proj;
        pub const projection_rows: usize = 8192;
        const Backend = struct { metal4_kernels: bool, device: MockMetal.Device };
        const Quant = struct {
            mode: enum { bf16, exl3 } = .exl3,
            default: struct { format: wo.Format = .mlx4 } = .{},
        };
        const Cfg = struct { quant: Quant = .{} };
        const ProjWrap = struct { scalar: Proj.Kernels };
        backend: Backend,
        c: Cfg = .{},
        projection: ?ProjWrap,
        bf16: ?@import("metal_bf16.zig").Kernels(MockMetal) = null,
        last_state_only: bool = true,
        log: *Log,
        pub fn encoder(self: *@This()) !MockMetal.ComputeEncoder {
            return .{ .log = self.log };
        }
    };

    var nax_k = try Proj.Kernels.loadWithOptions(.{ .units = true }, "", false, .{ .mlx4_nax = true });
    defer nax_k.deinit();
    var log: Log = .{};
    var g: FakeGpu = .{
        .backend = .{ .metal4_kernels = false, .device = .{ .units = true } },
        .projection = .{ .scalar = nax_k },
        .log = &log,
    };
    const w_m: Matrix = .{
        .params = .{ .rows = 1, .n = 768, .k = 128, .format = .mlx4, .group = 64, .scale_kind = .bf16 },
        .weight = .{ .addr = 0x200000, .size = 768 * 128 / 2 },
        .scales = .{ .addr = 0x300000, .size = 768 * 2 * 2 },
        .biases = .{ .addr = 0x400000, .size = 768 * 2 * 2 },
    };
    const x32: Tensor = .{ .buffer = .{ .addr = 0x100000, .size = 32 * 128 * 2 }, .rows = 32, .width = 128 };
    const y32: Tensor = .{ .buffer = .{ .addr = 0x500000, .size = 32 * 768 * 2 }, .rows = 32, .width = 768 };

    // Default metal4_kernels == false must never enter MLX4 fast dispatch.
    try t.expect(!(try fast_ops.tryFastMlx4(&g, w_m, x32, y32)));
    try t.expectEqual(@as(usize, 0), log.dispatches);

    // With metal4_kernels == true, solo (last_state_only=true) and concurrent (false) pick the same fast kernel.
    g.backend.metal4_kernels = true;
    g.last_state_only = true;
    try t.expect(try fast_ops.tryFastMlx4(&g, w_m, x32, y32));
    try t.expectEqualStrings("tf_weight_only_mlx4_g64_fast", log.last_pipe);
    g.last_state_only = false;
    try t.expect(try fast_ops.tryFastMlx4(&g, w_m, x32, y32));
    try t.expectEqualStrings("tf_weight_only_mlx4_g64_fast", log.last_pipe);

    // sharedGuSwiglu must refuse mismatched scale_kind and accept matched scale_kind.
    var up_bad = w_m;
    up_bad.params.scale_kind = .f16;
    const before = log.dispatches;
    try t.expect(!(try fast_ops.sharedGuSwiglu(&g, w_m, up_bad, x32, y32)));
    try t.expectEqual(before, log.dispatches);
    try t.expect(try fast_ops.sharedGuSwiglu(&g, w_m, w_m, x32, y32));
    try t.expectEqual(before + 1, log.dispatches);
    try t.expectEqualStrings("tf_weight_only_mlx4_g64_gu_swiglu_wide", log.last_pipe);
}
