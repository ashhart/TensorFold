//! Metal 4 M5 default-off bit-exact regressions for Qwen4 HC, dense EXL3, and MoE EXL3 prefill + leak controls.
const std = @import("std");
const mtl = @import("metal");
const tf = @import("tensorfold");
const ct = @import("contract");
const family = @import("qwen4").family;
const rig = @import("rig.zig");
const common = @import("metal_qwen4_nax_exl3_i8.zig");
const moe_default = @import("metal_qwen4_nax_i8_default_moe.zig");

const g = ct.gates;
const spec = ct.spec;
const Ex = tf.exl3_projection;
const fast_ops = family.metal_gpu_fast;
const Bf16 = family.metal_bf16.Kernels(mtl);
const HcI8 = family.metal_hc32_prefill.Kernels(mtl);
const Exl3I8 = family.metal_int8_prefill.Kernels(mtl);

const hc_shapes = [_]spec.Shape{
    .{ .rows = 64, .n = 2048, .k = 8192 },
    .{ .rows = 65, .n = 2048, .k = 8192 },
};
const dense_shapes = [_]spec.Shape{
    .{ .rows = 32, .n = 256, .k = 1024 },
    .{ .rows = 65, .n = 256, .k = 1024 },
};

fn depthZero(_: spec.Shape) usize {
    return 0;
}

const M4Queue = struct {
    pub fn isMetal4(_: @This()) bool {
        return true;
    }
};
const M4Backend = struct { device: mtl.Device, queue: M4Queue = .{}, metal4_kernels: bool = true };
const Tensor = struct { buffer: mtl.Buffer, offset: usize = 0, rows: usize, width: usize };

fn uploadShared(device: mtl.Device, data: []const u8) !mtl.Buffer {
    const buf = try device.buffer(data.len, mtl.ResourceOptions.shared);
    @memcpy(buf.contents()[0..data.len], data);
    return buf;
}

const HcDefaultCase = struct {
    a: std.mem.Allocator,
    rig: rig.Rig,
    bf16: Bf16,
    hc_i8: ?HcI8,
    leak: bool,
    shape: spec.Shape = hc_shapes[0],
    nw_b: ?mtl.Buffer = null,
    dw_b: ?mtl.Buffer = null,
    uw_b: ?mtl.Buffer = null,
    iw_b: ?mtl.Buffer = null,
    h_r: rig.Ref = undefined,
    normed_r: rig.Ref = undefined,
    low_r: rig.Ref = undefined,
    mixed_r: rig.Ref = undefined,
    inj_r: rig.Ref = undefined,
    want_r: rig.Ref = undefined,

    fn clearWeights(c: *HcDefaultCase) void {
        inline for (.{ "iw_b", "uw_b", "dw_b", "nw_b" }) |f| {
            if (@field(c, f)) |b| b.deinit();
            @field(c, f) = null;
        }
    }

    fn deinit(c: *HcDefaultCase) void {
        c.clearWeights();
        c.rig.deinit();
        if (c.hc_i8) |*k| k.deinit();
        c.bf16.deinit();
    }

    pub fn prepare(c: *HcDefaultCase, s: spec.Shape, fill: g.Fill, seed: u64) !bool {
        if (s.rows == 0 or s.n != 2048 or s.k != 8192) return false;
        c.clearWeights();
        c.rig.reset();
        c.shape = s;
        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();
        const rows, const hidden, const wide, const low, const streams = .{ s.rows, 2048, 8192, 256, 4 };
        const h_host = try c.a.alloc(u16, rows * wide);
        defer c.a.free(h_host);
        const nw = try c.a.alloc(f32, wide);
        defer c.a.free(nw);
        const dw = try c.a.alloc(u16, low * wide);
        defer c.a.free(dw);
        const uw = try c.a.alloc(u16, wide * low);
        defer c.a.free(uw);
        const iw = try c.a.alloc(u16, streams * wide);
        defer c.a.free(iw);
        for (h_host) |*v| v.* = spec.toBf16((rng.float(f32) * 2.0 - 1.0) * 1.5);
        for (nw) |*v| v.* = 0.7 + rng.float(f32) * 0.6;
        for (dw) |*v| v.* = spec.toBf16((rng.float(f32) * 2.0 - 1.0) * 0.15);
        for (uw) |*v| v.* = spec.toBf16((rng.float(f32) * 2.0 - 1.0) * 0.15);
        for (iw) |*v| v.* = spec.toBf16((rng.float(f32) * 2.0 - 1.0) * 0.15);
        if (fill == .nonfinite) {
            h_host[0] = spec.toBf16(std.math.nan(f32));
            if (rows > 1) h_host[wide + 17] = spec.toBf16(std.math.inf(f32));
        }
        c.nw_b = try uploadShared(c.rig.device, std.mem.sliceAsBytes(nw));
        c.dw_b = try uploadShared(c.rig.device, std.mem.sliceAsBytes(dw));
        c.uw_b = try uploadShared(c.rig.device, std.mem.sliceAsBytes(uw));
        c.iw_b = try uploadShared(c.rig.device, std.mem.sliceAsBytes(iw));
        c.h_r = try c.rig.input(std.mem.sliceAsBytes(h_host));
        c.normed_r = try c.rig.scratch(rows * wide * 2);
        c.low_r = try c.rig.scratch(rows * low * 2);
        c.mixed_r = try c.rig.output(rows * hidden * 2);
        c.inj_r = try c.rig.output(rows * streams * 2);
        c.want_r = try c.rig.scratch((rows * hidden + rows * streams) * 2);
        return true;
    }

    fn runBaseline(c: *HcDefaultCase) !void {
        const rows, const hidden, const wide, const low, const streams = .{ c.shape.rows, 2048, 8192, 256, 4 };
        const mix_b = rows * hidden * 2;
        const pass = c.rig.begin();
        const e = pass.e;
        const dp: tf.weight_only.Params = .{ .rows = @intCast(rows), .n = low, .k = wide, .group = 64, .format = .bf16, .scale_kind = .bf16 };
        const ip: tf.weight_only.Params = .{ .rows = @intCast(rows), .n = streams, .k = wide, .group = 64, .format = .bf16, .scale_kind = .bf16 };
        c.bf16.hcNormFused(e, rows, hidden, streams, 1e-6, c.h_r.buf, c.h_r.off, c.nw_b.?, c.normed_r.buf, c.normed_r.off);
        c.bf16.encodeHcDownInject(e, dp, ip, c.normed_r.buf, c.normed_r.off, c.dw_b.?, c.iw_b.?, c.low_r.buf, c.low_r.off, low, c.want_r.buf, c.want_r.off + mix_b, streams, streams);
        c.bf16.hcUpMix(e, rows, hidden, low, streams, c.low_r.buf, c.low_r.off, c.uw_b.?, c.normed_r.buf, c.normed_r.off, c.want_r.buf, c.want_r.off);
        try c.rig.finish(pass);
    }

    pub fn run(c: *HcDefaultCase) !void {
        const rows, const hidden, const wide, const low, const streams = .{ c.shape.rows, 2048, 8192, 256, 4 };
        const pass = c.rig.begin();
        const Gpu = struct {
            pub const Metal = mtl;
            pub const projection_rows: usize = 8192;
            const Cfg = struct { hidden: usize = 2048, streams: usize = 4, eps: f32 = 1e-6 };
            backend: M4Backend,
            c: Cfg = .{},
            bf16: ?Bf16,
            int8_prefill: fast_ops.Int8Prefill(mtl) = .{},
            enc: mtl.ComputeEncoder,
            pub fn encoder(s: *@This()) !mtl.ComputeEncoder {
                return s.enc;
            }
        };
        const Mat = struct { weight: mtl.Buffer, params: tf.weight_only.Params, exl3_halves: u16 = 0 };
        const Norm = struct { prepared: bool = true, buffer: mtl.Buffer };
        const Hc = struct { norm: Norm, down: Mat, up: Mat, inject: ?Mat };
        var gpu: Gpu = .{
            .backend = .{ .device = c.rig.device },
            .bf16 = c.bf16,
            .int8_prefill = .{ .hc = if (c.leak) c.hc_i8 else null },
            .enc = pass.e,
        };
        const hc = Hc{
            .norm = .{ .buffer = c.nw_b.? },
            .down = .{ .weight = c.dw_b.?, .params = .{ .rows = @intCast(rows), .n = low, .k = wide, .group = 64, .format = .bf16, .scale_kind = .bf16 } },
            .up = .{ .weight = c.uw_b.?, .params = .{ .rows = @intCast(rows), .n = wide, .k = low, .group = 64, .format = .bf16, .scale_kind = .bf16 } },
            .inject = .{ .weight = c.iw_b.?, .params = .{ .rows = @intCast(rows), .n = streams, .k = wide, .group = 64, .format = .bf16, .scale_kind = .bf16 } },
        };
        const ok = try fast_ops.hcFused(
            &gpu,
            hc,
            Tensor{ .buffer = c.h_r.buf, .offset = c.h_r.off, .rows = rows, .width = wide },
            Tensor{ .buffer = c.normed_r.buf, .offset = c.normed_r.off, .rows = rows, .width = wide },
            Tensor{ .buffer = c.low_r.buf, .offset = c.low_r.off, .rows = rows, .width = low },
            Tensor{ .buffer = c.mixed_r.buf, .offset = c.mixed_r.off, .rows = rows, .width = hidden },
            @as(?Tensor, Tensor{ .buffer = c.inj_r.buf, .offset = c.inj_r.off, .rows = rows, .width = streams }),
            1e-6,
        );
        if (!ok) return error.HcDefaultDispatchFailed;
        if (c.leak) c.hc_i8 = gpu.int8_prefill.hc;
        try c.rig.finish(pass);
    }

    pub fn count(c: *HcDefaultCase) usize {
        return (c.shape.rows * 2048 + c.shape.rows * 4) * 2;
    }

    pub fn replaced(c: *HcDefaultCase) ![]const u8 {
        try c.runBaseline();
        return c.rig.bytes(c.want_r, c.count());
    }

    pub fn check(c: *HcDefaultCase, _: g.Gate) !?[]const u8 {
        return if (std.mem.eql(u8, try c.replaced(), try c.rig.outputBytes())) null else "default-off HC output bytes differ from exact BF16 baseline";
    }

    pub fn reference(c: *HcDefaultCase, want: []f64, mag: []f64) !void {
        for (want, mag, try c.replaced()) |*w, *m, byte| {
            w.* = @floatFromInt(byte);
            m.* = @floatFromInt(byte);
        }
    }

    fn kernel(c: *HcDefaultCase, name: []const u8) g.Kernel {
        const vt = &struct {
            const v = g.hooks(HcDefaultCase);
        }.v;
        return .{
            .spec = .{
                .name = name,
                .accum = .none,
                .depth = depthZero,
                .out = .raw,
                .replaces = "exact default Metal 4 BF16 HC prefill",
                .nan = .{ .stated = "default-off HC preserves exact baseline bytes including NaN/Inf" },
                .served = &hc_shapes,
            },
            .ctx = c,
            .vt = vt,
            .control = if (c.leak) .shapes else null,
        };
    }
};

const DenseDefaultCase = struct {
    a: std.mem.Allocator,
    rig: rig.Rig,
    pipes: Ex.Pipelines,
    ex_i8: ?Exl3I8,
    leak: bool,
    shape: spec.Shape = dense_shapes[0],
    tr_b: ?mtl.Buffer = null,
    su_b: ?mtl.Buffer = null,
    sv_b: ?mtl.Buffer = null,
    ex_scr: ?mtl.Buffer = null,
    x_r: rig.Ref = undefined,
    y_r: rig.Ref = undefined,
    want_r: rig.Ref = undefined,

    fn clearWeights(c: *DenseDefaultCase) void {
        inline for (.{ "ex_scr", "sv_b", "su_b", "tr_b" }) |f| {
            if (@field(c, f)) |b| b.deinit();
            @field(c, f) = null;
        }
    }

    fn deinit(c: *DenseDefaultCase) void {
        c.clearWeights();
        c.rig.deinit();
        if (c.ex_i8) |*k| k.deinit();
        c.pipes.deinit();
    }

    pub fn prepare(c: *DenseDefaultCase, s: spec.Shape, fill: g.Fill, seed: u64) !bool {
        if (s.rows == 0 or s.k < 1024 or s.k % 1024 != 0 or s.n < 128 or s.n % 128 != 0) return false;
        c.clearWeights();
        c.rig.reset();
        c.shape = s;
        const rows, const k, const n = .{ s.rows, s.k, s.n };
        const tile_b: usize = 8 * 16;
        const trellis = try c.a.alloc(u8, (k / 16) * (n / 16) * tile_b);
        defer c.a.free(trellis);
        for (0..k / 16) |kt| for (0..n / 16) |nt| common.fillTile(trellis[(kt * (n / 16) + nt) * tile_b ..][0..tile_b], 8, kt * 19 + nt * 31);
        const su = try c.a.alloc(f16, k);
        defer c.a.free(su);
        const sv = try c.a.alloc(f16, n);
        defer c.a.free(sv);
        for (su, 0..) |*v, i| v.* = if ((i & 1) == 0) @floatCast(@as(f32, 1.0)) else @floatCast(@as(f32, -1.0));
        for (sv, 0..) |*v, i| v.* = if ((i & 3) == 0) @floatCast(@as(f32, -1.0)) else @floatCast(@as(f32, 1.0));
        const x_host = try c.a.alloc(u16, rows * k);
        defer c.a.free(x_host);
        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();
        for (x_host) |*v| v.* = spec.toBf16((rng.float(f32) * 2.0 - 1.0) * 0.8);
        if (fill == .nonfinite) {
            x_host[0] = spec.toBf16(std.math.nan(f32));
            if (rows > 1) x_host[k + 7] = spec.toBf16(std.math.inf(f32));
        }
        c.tr_b = try uploadShared(c.rig.device, trellis);
        c.su_b = try uploadShared(c.rig.device, std.mem.sliceAsBytes(su));
        c.sv_b = try uploadShared(c.rig.device, std.mem.sliceAsBytes(sv));
        const sc_bytes = try Ex.scratchBytes(k, n, rows);
        c.ex_scr = try c.rig.device.buffer(sc_bytes, mtl.ResourceOptions.private);
        c.x_r = try c.rig.input(std.mem.sliceAsBytes(x_host));
        c.y_r = try c.rig.output(rows * n * 2);
        c.want_r = try c.rig.scratch(rows * n * 2);
        return true;
    }

    fn encodeBaseline(c: *DenseDefaultCase, enc: mtl.ComputeEncoder, out_ref: rig.Ref) !void {
        const rows, const k, const n = .{ c.shape.rows, c.shape.k, c.shape.n };
        try Ex.encode(&c.pipes, enc, .{
            .trellis = .{ .buffer = c.tr_b.? },
            .suh = .{ .buffer = c.su_b.? },
            .svh = .{ .buffer = c.sv_b.? },
            .k = k,
            .n = n,
            .width = .{ .halves = 8 },
            .codebook = .mul1,
        }, .{ .buffer = c.x_r.buf, .offset = c.x_r.off }, .{ .buffer = out_ref.buf, .offset = out_ref.off }, .{ .buffer = c.ex_scr.? }, .{ .count = rows, .x_stride = k, .y_stride = n });
    }

    pub fn run(c: *DenseDefaultCase) !void {
        const rows, const k, const n = .{ c.shape.rows, c.shape.k, c.shape.n };
        const pass = c.rig.begin();
        const ExWrap = struct {
            case: *DenseDefaultCase,
            pub fn project(w: *@This(), enc: mtl.ComputeEncoder, _: anytype, _: anytype, y: anytype) !void {
                try w.case.encodeBaseline(enc, .{ .buf = y.buffer, .off = y.offset });
            }
        };
        const Gpu = struct {
            pub const Metal = mtl;
            exl3: ?ExWrap,
            int8_prefill: fast_ops.Int8Prefill(mtl) = .{},
            enc: mtl.ComputeEncoder,
            pub fn encoder(s: *@This()) !mtl.ComputeEncoder {
                return s.enc;
            }
        };
        const Mat = struct {
            weight: mtl.Buffer,
            scales: mtl.Buffer,
            biases: mtl.Buffer,
            params: tf.weight_only.Params,
            exl3_halves: u16,
            exl3_codebook: enum { inst3, mcg, mul1 },
        };
        var gpu: Gpu = .{
            .exl3 = .{ .case = c },
            .int8_prefill = .{ .exl3 = if (c.leak) c.ex_i8 else null },
            .enc = pass.e,
        };
        const mat = Mat{
            .weight = c.tr_b.?,
            .scales = c.su_b.?,
            .biases = c.sv_b.?,
            .params = .{ .rows = @intCast(rows), .n = @intCast(n), .k = @intCast(k), .group = 64, .format = .bf16, .scale_kind = .bf16 },
            .exl3_halves = 8,
            .exl3_codebook = .mul1,
        };
        try fast_ops.projectExl3(
            &gpu,
            mat,
            Tensor{ .buffer = c.x_r.buf, .offset = c.x_r.off, .rows = rows, .width = k },
            Tensor{ .buffer = c.y_r.buf, .offset = c.y_r.off, .rows = rows, .width = n },
        );
        if (c.leak) c.ex_i8 = gpu.int8_prefill.exl3;
        try c.rig.finish(pass);
    }

    pub fn count(c: *DenseDefaultCase) usize {
        return c.shape.rows * c.shape.n * 2;
    }

    pub fn replaced(c: *DenseDefaultCase) ![]const u8 {
        const pass = c.rig.begin();
        try c.encodeBaseline(pass.e, c.want_r);
        try c.rig.finish(pass);
        return c.rig.bytes(c.want_r, c.count());
    }

    pub fn check(c: *DenseDefaultCase, _: g.Gate) !?[]const u8 {
        return if (std.mem.eql(u8, try c.replaced(), try c.rig.outputBytes())) null else "default-off dense EXL3 output bytes differ from exact baseline";
    }

    pub fn reference(c: *DenseDefaultCase, want: []f64, mag: []f64) !void {
        for (want, mag, try c.replaced()) |*w, *m, byte| {
            w.* = @floatFromInt(byte);
            m.* = @floatFromInt(byte);
        }
    }

    fn kernel(c: *DenseDefaultCase, name: []const u8) g.Kernel {
        const vt = &struct {
            const v = g.hooks(DenseDefaultCase);
        }.v;
        return .{
            .spec = .{
                .name = name,
                .accum = .none,
                .depth = depthZero,
                .out = .raw,
                .replaces = "exact default Metal EXL3 dense projection",
                .nan = .{ .stated = "default-off dense EXL3 preserves exact baseline bytes including NaN/Inf" },
                .served = &dense_shapes,
            },
            .ctx = c,
            .vt = vt,
            .control = if (c.leak) .shapes else null,
        };
    }
};

pub const Suite = struct {
    a: std.mem.Allocator,
    hc: [2]HcDefaultCase = undefined,
    hc_n: usize = 0,
    dense: [2]DenseDefaultCase = undefined,
    dense_n: usize = 0,
    moe: [2]moe_default.MoeDefaultCase = undefined,
    moe_n: usize = 0,

    pub fn create(a: std.mem.Allocator, device: mtl.Device, queue: mtl.Queue, out: *std.ArrayList(g.Kernel), only: ?[]const u8) !*Suite {
        const s = try a.create(Suite);
        s.* = .{ .a = a };
        errdefer s.destroy();
        if (!device.tensorUnits()) return s;
        const Entry = struct { label: []const u8, leak: bool };
        for ([_]Entry{
            .{ .label = "metal Qwen4 nax int8_prefill default-off hc bit-exact", .leak = false },
            .{ .label = "metal Qwen4 nax int8_prefill default-off hc bad_leak", .leak = true },
        }) |item| {
            if (only) |needle| if (std.mem.indexOf(u8, item.label, needle) == null) continue;
            const c = &s.hc[s.hc_n];
            c.* = .{
                .a = a,
                .rig = .{ .a = a, .device = device, .queue = queue },
                .bf16 = try Bf16.load(device, true),
                .hc_i8 = if (item.leak) HcI8.load(a, device, true, false) orelse return error.HcInt8Unavailable else null,
                .leak = item.leak,
            };
            s.hc_n += 1;
            try out.append(a, c.kernel(item.label));
        }
        for ([_]Entry{
            .{ .label = "metal Qwen4 nax int8_prefill default-off exl3_dense bit-exact", .leak = false },
            .{ .label = "metal Qwen4 nax int8_prefill default-off exl3_dense bad_leak", .leak = true },
        }) |item| {
            if (only) |needle| if (std.mem.indexOf(u8, item.label, needle) == null) continue;
            const c = &s.dense[s.dense_n];
            c.* = .{
                .a = a,
                .rig = .{ .a = a, .device = device, .queue = queue },
                .pipes = try Ex.Pipelines.load(device),
                .ex_i8 = if (item.leak) Exl3I8.load(a, device, true, true, false) orelse return error.Exl3Int8Unavailable else null,
                .leak = item.leak,
            };
            s.dense_n += 1;
            try out.append(a, c.kernel(item.label));
        }
        for ([_]Entry{
            .{ .label = "metal Qwen4 nax int8_prefill default-off exl3_moe bit-exact", .leak = false },
            .{ .label = "metal Qwen4 nax int8_prefill default-off exl3_moe bad_leak", .leak = true },
        }) |item| {
            if (only) |needle| if (std.mem.indexOf(u8, item.label, needle) == null) continue;
            const c = &s.moe[s.moe_n];
            c.* = try moe_default.MoeDefaultCase.init(a, device, queue, item.leak);
            s.moe_n += 1;
            try out.append(a, c.kernel(item.label));
        }
        return s;
    }

    pub fn destroy(s: *Suite) void {
        for (s.moe[0..s.moe_n]) |*c| c.deinit();
        for (s.dense[0..s.dense_n]) |*c| c.deinit();
        for (s.hc[0..s.hc_n]) |*c| c.deinit();
        s.a.destroy(s);
    }
};
