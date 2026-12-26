//! Host production-gate and startup-to-dispatch regressions for opt-in Metal 4 NAX INT8 prefill.
const std = @import("std");
const core = @import("core");
const fast_ops = @import("metal_gpu_fast.zig");
const exl3_mod = @import("metal_exl3.zig");
const storage_mod = @import("metal_storage.zig");
const cfg = @import("config.zig");
const Reader = @import("reader.zig").Reader;
const fx = @import("metal_int8_prefill_default_test.zig");
const Mock = fx.Mock;

const StubEx = struct {
    pub const Pipelines = struct {
        pub fn load(_: Mock.Device) !@This() {
            return .{};
        }
        pub fn deinit(_: *@This()) void {}
    };
    pub const View = struct { buffer: Mock.Buffer, offset: usize = 0 };
    pub const ExpertDescriptor = extern struct { pad: u64 = 0 };
    pub fn scratchBytes(_: usize, _: usize, _: usize) !usize {
        return 64;
    }
    pub fn descriptor(_: anytype) !ExpertDescriptor {
        return .{};
    }
    pub fn encode(_: anytype, _: anytype, _: anytype, _: anytype, _: anytype, _: anytype, _: anytype) !void {}
};

fn prodGpu(a: std.mem.Allocator, st: *Mock.State, tu: bool, m4: bool) fx.FakeGpu {
    return .{
        .backend = .{ .device = .{ .a = a, .st = st, .has_tensor_units = tu, .has_metal4 = m4 }, .queue = .{ .m4 = false }, .metal4_kernels = false },
        .bf16 = null,
        .exl3 = .{ .a = a, .st = st },
        .pre_normed = null,
        .enc = .{ .a = a, .st = st },
    };
}

fn prodCfg() cfg.Config {
    var c: cfg.Config = undefined;
    c.hidden = 2048;
    c.vocab = 256;
    c.layers = 0;
    c.intermediate = 512;
    c.experts = 256;
    c.top_k = 8;
    c.streams = 4;
    c.lowrank = 256;
    return c;
}

fn loadProdExl3(a: std.mem.Allocator, st: *Mock.State, int8: fast_ops.Int8Prefill(Mock), tu: bool, m4: bool) !exl3_mod.Weights(Mock, StubEx) {
    const B = struct {
        device: Mock.Device,
        queue: Mock.Queue = .{ .m4 = false },
        metal4_kernels: bool = false,
        pub fn allocate(b: *@This(), _: usize) !Mock.Buffer {
            return b.device.buffer(0, 1);
        }
        pub fn upload(b: *@This(), _: []const u8) !Mock.Buffer {
            return b.device.buffer(0, 1);
        }
        pub fn release(_: *@This(), buf: Mock.Buffer) void {
            buf.deinit();
        }
    };
    var backend: B = .{ .device = .{ .a = a, .st = st, .has_tensor_units = tu, .has_metal4 = m4 } };
    const c = prodCfg();
    const G = struct { c: *const cfg.Config, backend: *B, int8_prefill: fast_ops.Int8Prefill(Mock) };
    var g: G = .{ .c = &c, .backend = &backend, .int8_prefill = int8 };
    var reader: Reader = undefined;
    reader.namespace = .causal;
    var prob: cfg.Problem = .{};
    return exl3_mod.Weights(Mock, StubEx).load(a, &reader, &g, 64, &prob);
}

fn deinitProdExl3(w: *exl3_mod.Weights(Mock, StubEx)) void {
    const B = struct {
        pub fn release(_: *@This(), buf: Mock.Buffer) void {
            buf.deinit();
        }
    };
    var b: B = .{};
    w.deinit(&b);
}

fn sampleHc(b: Mock.Buffer) fx.Hc {
    const dp = core.weight_only.Params{ .rows = 64, .n = 256, .k = 8192, .group = 64, .format = .bf16, .scale_kind = .bf16 };
    const up = core.weight_only.Params{ .rows = 64, .n = 8192, .k = 256, .group = 64, .format = .bf16, .scale_kind = .bf16 };
    const ip = core.weight_only.Params{ .rows = 64, .n = 4, .k = 8192, .group = 64, .format = .bf16, .scale_kind = .bf16 };
    return .{
        .norm = .{ .buffer = b },
        .down = .{ .weight = b, .scales = b, .biases = b, .params = dp },
        .up = .{ .weight = b, .scales = b, .biases = b, .params = up },
        .inject = .{ .weight = b, .scales = b, .biases = b, .params = ip },
    };
}

fn sampleExw(b: Mock.Buffer) fx.Mat {
    return .{
        .weight = b,
        .scales = b,
        .biases = b,
        .params = .{ .rows = 64, .n = 256, .k = 2048, .group = 64, .format = .bf16, .scale_kind = .bf16 },
        .exl3_halves = 8,
    };
}

test "Qwen4 INT8 prefill production gate: metal4_kernels=false dispatches opt-ins only on capable devices" {
    const a = std.testing.allocator;
    const default_storage: storage_mod.Backend(Mock) = .{ .device = undefined, .queue = .{} };
    try std.testing.expect(!default_storage.metal4_kernels);
    const Env = struct {
        hc: bool = false,
        cache: bool = true,
        dense: bool = false,
        moe: bool = false,
        pub fn read(e: @This(), comptime T: type, name: [:0]const u8, default: T) !T {
            if (T != bool) return default;
            if (std.mem.eql(u8, name, "TF_QWEN4_HC_INT8")) return e.hc;
            if (std.mem.eql(u8, name, "TF_QWEN4_HC_CACHE")) return e.cache;
            if (std.mem.eql(u8, name, "TF_QWEN4_INT8_DENSE")) return e.dense;
            if (std.mem.eql(u8, name, "TF_QWEN4_INT8_MOE")) return e.moe;
            return default;
        }
    };
    // 1. Default off on capable production backend: nothing loaded, HC returns false, EXL3 stays Metal 3.
    {
        var st: Mock.State = .{};
        defer st.log.deinit(a);
        const b: Mock.Buffer = .{ .st = &st, .addr = 0x100 };
        const hc = sampleHc(b);
        var g = prodGpu(a, &st, true, true);
        const f = try fast_ops.readInt8Flags(Env{});
        try std.testing.expect(!f.any() and f.hc_cache);
        fast_ops.enableInt8Prefill(&g, a, f.hc, f.hc_cache, f.dense, f.moe);
        try std.testing.expect(g.int8_prefill.hc == null and g.int8_prefill.exl3 == null and !g.int8_prefill.wantsMoe());
        try std.testing.expectEqual(@as(usize, 0), st.libs_loaded);
        const t = fx.Tensor{ .buffer = b, .rows = 64, .width = 256 };
        try std.testing.expect(!try fast_ops.hcFused(&g, hc, t, t, t, t, @as(?fx.Tensor, t), 1e-6));
        try std.testing.expect(!try fast_ops.hcWritebackNorm(&g, t, t, t, hc.norm, 1e-6));
        try std.testing.expect(!try fast_ops.hcFusedPreNormed(&g, hc, 64, t, t, @as(?fx.Tensor, t)));
        try fast_ops.projectExl3(&g, sampleExw(b), fx.Tensor{ .buffer = b, .rows = 64, .width = 2048 }, t);
        try std.testing.expect(std.mem.indexOf(u8, st.log.items, "exl3_default:") != null);
        var w = try loadProdExl3(a, &st, g.int8_prefill, true, true);
        try std.testing.expect(w.nax_moe == null and w.route != null and w.mix != null);
        deinitProdExl3(&w);
        try std.testing.expectEqual(@as(usize, 0), st.live_pipes + st.live_bufs);
    }
    // 2. HC opt-in with metal4_kernels=false: dispatches >=64 rows, declines 32 rows, keeps EXL3/MoE/BF16 off.
    {
        var st: Mock.State = .{};
        defer st.log.deinit(a);
        const b: Mock.Buffer = .{ .st = &st, .addr = 0x100 };
        const hc = sampleHc(b);
        var g = prodGpu(a, &st, true, true);
        fast_ops.enableInt8Prefill(&g, a, true, true, false, false);
        try std.testing.expect(g.int8_prefill.hc != null and g.int8_prefill.exl3 == null and !g.int8_prefill.wantsMoe());
        const t64 = fx.Tensor{ .buffer = b, .rows = 64, .width = 256 };
        const t32 = fx.Tensor{ .buffer = b, .rows = 32, .width = 256 };
        try std.testing.expect(try fast_ops.hcFused(&g, hc, t64, t64, t64, t64, @as(?fx.Tensor, t64), 1e-6));
        try std.testing.expect(try fast_ops.hcWritebackNorm(&g, t64, t64, t64, hc.norm, 1e-6));
        try std.testing.expect(try fast_ops.hcFusedPreNormed(&g, hc, 64, t64, t64, @as(?fx.Tensor, t64)));
        try std.testing.expect(st.hasPipe("q4n_hpre_rinv_i8") and st.hasPipe("q4n_hdown_i8"));
        try std.testing.expect(!try fast_ops.hcFused(&g, hc, t32, t32, t32, t32, @as(?fx.Tensor, t32), 1e-6));
        try std.testing.expect(!try fast_ops.embedBroadcast(&g, t64, t64, 2048, 4));
        try std.testing.expect(!try fast_ops.projectPair(&g, hc.down, hc.down, t64, t64, t64));
        try fast_ops.projectExl3(&g, sampleExw(b), fx.Tensor{ .buffer = b, .rows = 64, .width = 2048 }, t64);
        try std.testing.expect(std.mem.indexOf(u8, st.log.items, "exl3_default:") != null);
        var w = try loadProdExl3(a, &st, g.int8_prefill, true, true);
        try std.testing.expect(w.nax_moe == null);
        deinitProdExl3(&w);
        g.int8_prefill.deinit();
        try std.testing.expectEqual(@as(usize, 0), st.live_pipes + st.live_bufs);
    }
    // 3. Dense opt-in with metal4_kernels=false: dispatches 64 rows, falls back at 16, keeps HC & MoE off.
    {
        var st: Mock.State = .{};
        defer st.log.deinit(a);
        const b: Mock.Buffer = .{ .st = &st, .addr = 0x100 };
        var g = prodGpu(a, &st, true, true);
        fast_ops.enableInt8Prefill(&g, a, false, true, true, false);
        try std.testing.expect(g.int8_prefill.hc == null and g.int8_prefill.exl3 != null and !g.int8_prefill.wantsMoe());
        const t64 = fx.Tensor{ .buffer = b, .rows = 64, .width = 256 };
        const hc = sampleHc(b);
        try std.testing.expect(!try fast_ops.hcFused(&g, hc, t64, t64, t64, t64, @as(?fx.Tensor, t64), 1e-6));
        try fast_ops.projectExl3(&g, sampleExw(b), fx.Tensor{ .buffer = b, .rows = 64, .width = 2048 }, t64);
        try std.testing.expect(st.hasPipe("q4i_mm64") and std.mem.indexOf(u8, st.log.items, "exl3_default:") == null);
        try fast_ops.projectExl3(&g, sampleExw(b), fx.Tensor{ .buffer = b, .rows = 16, .width = 2048 }, fx.Tensor{ .buffer = b, .rows = 16, .width = 256 });
        try std.testing.expect(std.mem.indexOf(u8, st.log.items, "exl3_default:") != null);
        var w = try loadProdExl3(a, &st, g.int8_prefill, true, true);
        try std.testing.expect(w.nax_moe == null);
        deinitProdExl3(&w);
        g.int8_prefill.deinit();
        try std.testing.expectEqual(@as(usize, 0), st.live_pipes + st.live_bufs);
    }
    // 4. MoE opt-in with metal4_kernels=false: selects NaxMoe + NaxPipes and dispatches q4im_* stages.
    {
        var st: Mock.State = .{};
        defer st.log.deinit(a);
        const b: Mock.Buffer = .{ .st = &st, .addr = 0x100 };
        var g = prodGpu(a, &st, true, true);
        fast_ops.enableInt8Prefill(&g, a, false, true, false, true);
        try std.testing.expect(g.int8_prefill.hc == null and g.int8_prefill.wantsMoe());
        try fast_ops.projectExl3(&g, sampleExw(b), fx.Tensor{ .buffer = b, .rows = 64, .width = 2048 }, fx.Tensor{ .buffer = b, .rows = 64, .width = 256 });
        try std.testing.expect(std.mem.indexOf(u8, st.log.items, "exl3_default:") != null);
        var w = try loadProdExl3(a, &st, g.int8_prefill, true, true);
        try std.testing.expect(w.nax_moe != null and w.nax_moe.?.nax != null);
        const nax = &w.nax_moe.?;
        try nax.layers.append(a, .{ .slab = try g.backend.device.buffer(0, 1), .gate = try g.backend.device.buffer(0, 1), .up = try g.backend.device.buffer(0, 1), .down = try g.backend.device.buffer(0, 1), .nax_cb = 2 });
        const c = prodCfg();
        const MoeGpu = struct { c: *const cfg.Config, int8_prefill: fast_ops.Int8Prefill(Mock) };
        var mg: MoeGpu = .{ .c = &c, .int8_prefill = g.int8_prefill };
        try std.testing.expect(!nax.canGuFused(&mg, 0, 64));
        const mx = fx.Tensor{ .buffer = b, .rows = 64, .width = 2048 };
        const mp = fx.Tensor{ .buffer = b, .rows = 64, .width = 8 };
        nax.encodeRouteAndPreMatmul(g.enc, &mg, 0, mx, fx.Tensor{ .buffer = b, .rows = 64, .width = 256 }, mp, mp);
        nax.encodeMatmulsAndCombine(g.enc, &mg, 0, mx, fx.Tensor{ .buffer = b, .rows = 64, .width = 1 }, mx, mp, mp, mx);
        try std.testing.expect(st.hasPipe("q4im_rot_gu_i8") and st.hasPipe("q4im_gu_i8_mul1") and st.hasPipe("q4im_swiglu_i8") and st.hasPipe("q4im_down_i8_mul1"));
        st.pipe_count = 0;
        const mx1 = fx.Tensor{ .buffer = b, .rows = 1, .width = 2048 };
        const mp1 = fx.Tensor{ .buffer = b, .rows = 1, .width = 8 };
        nax.encodeRouteAndPreMatmul(g.enc, &mg, 0, mx1, fx.Tensor{ .buffer = b, .rows = 1, .width = 256 }, mp1, mp1);
        nax.encodeMatmulsAndCombine(g.enc, &mg, 0, mx1, fx.Tensor{ .buffer = b, .rows = 1, .width = 1 }, mx1, mp1, mp1, mx1);
        try std.testing.expect(!st.hasPipe("q4im_"));
        g.int8_prefill = mg.int8_prefill;
        deinitProdExl3(&w);
        g.int8_prefill.deinit();
        try std.testing.expectEqual(@as(usize, 0), st.live_pipes + st.live_bufs);
    }
    // 5. Incapable devices (missing tensor units or Metal 4): all opt-ins stay unloaded and Exl3 stays Metal 3.
    for ([_][2]bool{ .{ false, true }, .{ true, false } }) |cap| {
        var st: Mock.State = .{};
        defer st.log.deinit(a);
        const b: Mock.Buffer = .{ .st = &st, .addr = 0x100 };
        var g = prodGpu(a, &st, cap[0], cap[1]);
        fast_ops.enableInt8Prefill(&g, a, true, true, true, true);
        try std.testing.expect(g.int8_prefill.hc == null and g.int8_prefill.exl3 == null and !g.int8_prefill.wantsMoe());
        try std.testing.expectEqual(@as(usize, 0), st.libs_loaded);
        try fast_ops.projectExl3(&g, sampleExw(b), fx.Tensor{ .buffer = b, .rows = 64, .width = 2048 }, fx.Tensor{ .buffer = b, .rows = 64, .width = 256 });
        try std.testing.expect(std.mem.indexOf(u8, st.log.items, "exl3_default:") != null);
        var w = try loadProdExl3(a, &st, g.int8_prefill, cap[0], cap[1]);
        try std.testing.expect(w.nax_moe == null);
        deinitProdExl3(&w);
        try std.testing.expectEqual(@as(usize, 0), st.live_pipes + st.live_bufs);
    }
}
