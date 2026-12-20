//! Five-gate Metal contract suite for core/exl3_nax_int8 (mul1/mcg 2.0..8.0 bpw, 4sg/8sg, tails, 2-pass K, controls).
const std = @import("std");
const mtl = @import("metal");
const tf = @import("tensorfold");
const sources = @import("kernel_sources");
const contract = @import("contract");
const rig_ = @import("rig.zig");

const c = contract.spec;
const g = contract.gates;
const ex = tf.exl3_projection;
const nax = tf.exl3_nax;
const i8p = tf.exl3_nax_int8;
const fmt = ex.format;

const base = "core exl3 nax int8 ";

const std_shapes = [_]c.Shape{
    .{ .rows = 33, .n = 256, .k = 256 },
    .{ .rows = 65, .n = 256, .k = 384 },
};

const wide_shapes = [_]c.Shape{
    .{ .rows = 65, .n = 256, .k = 256 },
    // 17 M-tiles x 8 N-tiles = 136 tiles > 128 exercises mm64_4sg, swizzle gi=0..2, and rows%64==1 tail.
    .{ .rows = 1025, .n = 1024, .k = 128 },
};

const two_pass_shapes = [_]c.Shape{
    // K = 8320 > 8192 exercises the 2-pass rot_quant path for arbitrary K % 128 == 0.
    .{ .rows = 65, .n = 256, .k = 8320 },
};

fn depthZero(_: c.Shape) usize {
    return 0;
}

fn view(r: rig_.Ref, extra: usize) ex.View {
    return .{ .buffer = r.buf, .offset = r.off + extra };
}

const Ctl = enum { none, bad_nan, bad_mul1, bad_mcg, bad_o1 };

const Spec = struct {
    name: []const u8,
    kind: i8p.FastKind,
    served: []const c.Shape = &std_shapes,
    signs: bool = false,
    with_bias: bool = false,
    f32_out: bool = false,
    min_w8: bool = false,
    extra_stride: usize = 0,
    ctl: Ctl = .none,
};

const specs = [_]Spec{
    .{ .name = base ++ "mul1_4", .kind = .mul1_4 },
    .{ .name = base ++ "mul1_5", .kind = .mul1_5 },
    .{ .name = base ++ "mul1_6", .kind = .mul1_6 },
    .{ .name = base ++ "mcg_7", .kind = .mcg_7 },
    .{ .name = base ++ "mul1_8 wide4sg", .kind = .mul1_8, .served = &wide_shapes },
    .{ .name = base ++ "mcg_8", .kind = .mcg_8 },
    .{ .name = base ++ "mul1_10 chunked f32 bias signs", .kind = .mul1_10, .signs = true, .with_bias = true, .f32_out = true, .min_w8 = true, .extra_stride = 2 },
    .{ .name = base ++ "mcg_10 two-pass K", .kind = .mcg_10, .served = &two_pass_shapes },
    .{ .name = base ++ "mul1_12", .kind = .mul1_12 },
    .{ .name = base ++ "mul1_14", .kind = .mul1_14 },
    .{ .name = base ++ "mul1_16", .kind = .mul1_16 },
    .{ .name = base ++ "mcg_16", .kind = .mcg_16 },
    .{ .name = base ++ "control: dropped non-finite row guard", .kind = .mul1_8, .ctl = .bad_nan },
    .{ .name = base ++ "control: bad mul1 multiplier", .kind = .mul1_8, .ctl = .bad_mul1 },
    .{ .name = base ++ "control: bad mcg multiplier", .kind = .mcg_8, .ctl = .bad_mcg },
    .{ .name = base ++ "control: bad odd-half O1", .kind = .mul1_5, .ctl = .bad_o1 },
};

const Probe = struct {
    a: std.mem.Allocator,
    rig: rig_.Rig,
    sp: Spec,
    nax_pipes: *const nax.Pipelines,
    i8_pipes: *const i8p.Pipelines,
    owned_i8: ?i8p.Pipelines = null,
    shape: c.Shape = undefined,
    fill: g.Fill = .random,
    words: []i16 = &.{},
    x_host: []u16 = &.{},
    suh_f16: []f16 = &.{},
    svh_f16: []f16 = &.{},
    bias_f16: []f16 = &.{},
    wq: []f16 = &.{},
    m: ex.Matrix = undefined,
    x: rig_.Ref = undefined,
    y: rig_.Ref = undefined,
    scratch: rig_.Ref = undefined,
    repacked: rig_.Ref = undefined,
    y_stride: usize = 0,

    fn init(
        a: std.mem.Allocator,
        device: mtl.Device,
        queue: mtl.Queue,
        shared_nax: *const nax.Pipelines,
        shared_i8: *const i8p.Pipelines,
        sp: Spec,
    ) !Probe {
        var owned: ?i8p.Pipelines = null;
        if (sp.ctl != .none) {
            const pair: [2][]const u8 = switch (sp.ctl) {
                .bad_nan => .{ "if (row_bad) {", "if (false) {" },
                .bad_mul1 => .{ "0x83DCD12Du", "0x83DCD12Eu" },
                .bad_mcg => .{ "0xCBAC1FEDu", "0xCBAC1FEEu" },
                .bad_o1 => .{ "O1 = (H + 1u) >> 1", "O1 = H >> 1" },
                .none => unreachable,
            };
            if (std.mem.indexOf(u8, sources.core_exl3_nax_int8, pair[0]) == null) return error.ControlNotPlanted;
            const src = try std.mem.replaceOwned(u8, a, sources.core_exl3_nax_int8, pair[0], pair[1]);
            defer a.free(src);
            owned = try i8p.Pipelines.loadSource(device, src);
        }
        return .{
            .a = a,
            .rig = .{ .a = a, .device = device, .queue = queue },
            .sp = sp,
            .nax_pipes = shared_nax,
            .i8_pipes = shared_i8,
            .owned_i8 = owned,
        };
    }

    fn deinit(p: *Probe) void {
        p.drop();
        if (p.owned_i8) |*oi| oi.deinit();
        p.rig.deinit();
    }

    fn drop(p: *Probe) void {
        p.a.free(p.words);
        p.a.free(p.x_host);
        p.a.free(p.suh_f16);
        p.a.free(p.svh_f16);
        p.a.free(p.bias_f16);
        p.a.free(p.wq);
        p.words = &.{};
        p.x_host = &.{};
        p.suh_f16 = &.{};
        p.svh_f16 = &.{};
        p.bias_f16 = &.{};
        p.wq = &.{};
        p.rig.reset();
    }

    pub fn prepare(p: *Probe, shape: c.Shape, fill: g.Fill, seed: u64) !bool {
        if (shape.rows == 0 or shape.k % 128 != 0 or shape.n % 128 != 0) return false;
        p.drop();
        p.shape = shape;
        p.fill = fill;
        p.y_stride = shape.n + p.sp.extra_stride;
        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();
        const width = fmt.Width{ .halves = p.sp.kind.halves() };
        p.words = try p.a.alloc(i16, (shape.k / 16) * (shape.n / 16) * width.tileWords());
        p.x_host = try p.a.alloc(u16, shape.rows * shape.k);
        p.suh_f16 = try p.a.alloc(f16, shape.k);
        p.svh_f16 = try p.a.alloc(f16, shape.n);
        if (p.sp.with_bias) p.bias_f16 = try p.a.alloc(f16, shape.n);

        var su_packed: []i16 = &.{};
        defer p.a.free(su_packed);
        var sv_packed: []i16 = &.{};
        defer p.a.free(sv_packed);
        if (p.sp.signs) {
            su_packed = try p.a.alloc(i16, shape.k / 16);
            sv_packed = try p.a.alloc(i16, shape.n / 16);
        }

        if (fill == .stress) {
            @memset(p.words, 0);
            @memset(p.x_host, 0);
            for (0..shape.rows) |r| for (0..shape.k / 128) |b| {
                p.x_host[r * shape.k + b * 128] = c.toBf16(46336);
            };
            if (p.sp.signs) {
                @memset(su_packed, 0);
                @memset(sv_packed, 0);
                @memset(p.suh_f16, 1.0);
                @memset(p.svh_f16, 1.0);
            } else {
                @memset(p.suh_f16, 1.0);
                @memset(p.svh_f16, 1.0);
            }
            if (p.sp.with_bias) @memset(p.bias_f16, 0.0);
        } else {
            for (p.words) |*w| w.* = rng.int(i16);
            for (p.x_host) |*v| v.* = c.toBf16((rng.float(f32) * 2.0 - 1.0) * 0.8);
            if (p.sp.signs) {
                for (su_packed) |*s| s.* = rng.int(i16);
                for (sv_packed) |*s| s.* = rng.int(i16);
                fmt.unpackSigns(su_packed, p.suh_f16);
                fmt.unpackSigns(sv_packed, p.svh_f16);
            } else {
                for (p.suh_f16) |*s| s.* = @floatCast(rng.float(f32) * 1.6 - 0.8);
                for (p.svh_f16) |*s| s.* = @floatCast(rng.float(f32) * 1.6 - 0.8);
            }
            if (p.sp.with_bias) for (p.bias_f16) |*b| {
                b.* = @floatCast(rng.float(f32) * 0.5 - 0.25);
            };
            if (fill == .nonfinite and shape.rows > 2) {
                p.x_host[3] = 0x7fc0; // row 0: NaN
                p.x_host[shape.k + 5] = 0x7f80; // row 1: +Inf
                p.x_host[2 * shape.k + 9] = 0xff80; // row 2: -Inf
            }
        }

        p.x = try p.rig.input(std.mem.sliceAsBytes(p.x_host));
        const tr = try p.rig.input(std.mem.sliceAsBytes(p.words));
        const su = try p.rig.input(if (p.sp.signs) std.mem.sliceAsBytes(su_packed) else std.mem.sliceAsBytes(p.suh_f16));
        const sv = try p.rig.input(if (p.sp.signs) std.mem.sliceAsBytes(sv_packed) else std.mem.sliceAsBytes(p.svh_f16));
        const bias_ref: ?ex.View = if (p.sp.with_bias) view(try p.rig.input(std.mem.sliceAsBytes(p.bias_f16)), 0) else null;
        p.m = .{
            .trellis = view(tr, 0),
            .suh = view(su, 0),
            .svh = view(sv, 0),
            .bias = bias_ref,
            .k = shape.k,
            .n = shape.n,
            .width = width,
            .codebook = p.sp.kind.codebook(),
            .suh_format = if (p.sp.signs) .packed_signs else .f16,
            .svh_format = if (p.sp.signs) .packed_signs else .f16,
        };
        const elem_bytes: usize = if (p.sp.f32_out) 4 else 2;
        p.y = try p.rig.output(shape.rows * p.y_stride * elem_bytes);
        const sbytes = if (p.sp.min_w8)
            try i8p.minScratchBytes(shape.k, shape.rows)
        else
            try i8p.scratchBytes(shape.k, shape.n, shape.rows);
        p.scratch = try p.rig.scratch(sbytes);
        p.repacked = try p.rig.scratch(try nax.repackedBytes(shape.k, shape.n, width));
        return true;
    }

    pub fn run(p: *Probe) !void {
        const ip = if (p.owned_i8) |*oi| oi else p.i8_pipes;
        const pass = p.rig.begin();
        try p.nax_pipes.encodeRepack(pass.e, p.m, p.repacked.buf, p.repacked.off);
        pass.e.barrier();
        const r = ex.Rows{
            .count = p.shape.rows,
            .x_stride = p.shape.k,
            .y_stride = p.y_stride,
            .output = if (p.sp.f32_out) .f32 else .bf16,
        };
        try ip.encode(pass.e, p.m, p.sp.kind, p.repacked.buf, p.repacked.off, view(p.x, 0), view(p.y, 0), view(p.scratch, 0), r);
        try p.rig.finish(pass);
    }

    pub fn count(p: *Probe) usize {
        return p.shape.rows * p.y_stride;
    }

    pub fn reference(_: *Probe, _: []f64, _: []f64) !void {}

    fn readOut(p: *Probe, y_bytes: []const u8, row: usize, col: usize) f64 {
        const idx = row * p.y_stride + col;
        if (p.sp.f32_out) {
            return @floatCast(@as(f32, @bitCast(std.mem.readInt(u32, y_bytes[idx * 4 ..][0..4], .little))));
        }
        return c.fromBf16(std.mem.readInt(u16, y_bytes[idx * 2 ..][0..2], .little));
    }

    pub fn check(p: *Probe, gate: g.Gate) !?[]const u8 {
        const s = p.shape;
        const elem_bytes: usize = if (p.sp.f32_out) 4 else 2;
        const y_bytes = p.rig.bytes(p.y, s.rows * p.y_stride * elem_bytes);
        if (gate == .nonfinite) {
            for (0..@min(s.rows, 3)) |r| for (0..s.n) |j| {
                if (std.math.isFinite(p.readOut(y_bytes, r, j)))
                    return "nonfinite X did not propagate to INT8 EXL3 output";
            };
            if (s.rows > 3) {
                for ([_]usize{ 3, s.rows - 1 }) |r| for (0..s.n) |j| {
                    if (!std.math.isFinite(p.readOut(y_bytes, r, j)))
                        return "clean row became nonfinite in INT8 EXL3 output";
                };
            }
            return null;
        }
        if (p.fill == .stress) {
            for ([_]usize{ 0, s.rows / 2, s.rows - 1 }) |r| for (0..s.n) |j| {
                if (!std.math.isFinite(p.readOut(y_bytes, r, j)))
                    return "INT8 EXL3 overflowed under stress input";
            };
            return null;
        }
        if (p.wq.len == 0) {
            p.wq = try p.a.alloc(f16, s.k * s.n);
            fmt.unpack(p.m.width, p.sp.kind.codebook(), p.words, s.k / 16, s.n / 16, p.wq);
        }
        const x_rot = try p.a.alloc(f64, s.k);
        defer p.a.free(x_rot);
        const y_mid = try p.a.alloc(f64, s.n);
        defer p.a.free(y_mid);

        const sample_rows = [_]usize{ 0, s.rows / 2, s.rows - 1 };
        var err_sq: f64 = 0;
        var ref_sq: f64 = 0;
        var dot: f64 = 0;
        var got_sq: f64 = 0;
        for (sample_rows) |r| {
            for (0..s.k) |kk| x_rot[kk] = c.fromBf16(p.x_host[r * s.k + kk]) * @as(f64, @floatCast(p.suh_f16[kk]));
            fmt.rotate(x_rot, 1, s.k, 1);
            for (0..s.n) |j| {
                var sum: f64 = 0;
                for (0..s.k) |kk| sum += x_rot[kk] * @as(f64, @floatCast(p.wq[kk * s.n + j]));
                y_mid[j] = sum;
            }
            fmt.rotate(y_mid, 1, s.n, 1);
            for (0..s.n) |j| {
                var want = y_mid[j] * @as(f64, @floatCast(p.svh_f16[j]));
                if (p.sp.with_bias) want += @as(f64, @floatCast(p.bias_f16[j]));
                const got = p.readOut(y_bytes, r, j);
                if (!std.math.isFinite(got)) return "INT8 EXL3 produced nonfinite output on finite input";
                const d = got - want;
                err_sq += d * d;
                ref_sq += want * want;
                got_sq += got * got;
                dot += got * want;
            }
        }
        const rel = @sqrt(err_sq / @max(ref_sq, 1e-12));
        const cos = dot / @max(@sqrt(ref_sq * got_sq), 1e-12);
        if (!(rel < 0.025)) return "core exl3_nax_int8 relative L2 exceeded 2.5% INT8 bound";
        if (!(cos > 0.999)) return "core exl3_nax_int8 cosine similarity fell below 0.999";
        return null;
    }

    pub fn kernel(p: *Probe) g.Kernel {
        return .{
            .spec = .{
                .name = p.sp.name,
                .accum = .none,
                .depth = depthZero,
                .out = .raw,
                .served = p.sp.served,
            },
            .ctx = p,
            .vt = &vt,
            .control = switch (p.sp.ctl) {
                .none => null,
                .bad_nan => .nonfinite,
                .bad_mul1, .bad_mcg, .bad_o1 => .shapes,
            },
        };
    }

    const vt = g.hooks(Probe);
};

/// Verifies shared-suh composable stages (`encodeQuantIn` -> 2 `encodeMatmul`) equal `encode` bit-for-bit.
const SharedStagesProbe = struct {
    a: std.mem.Allocator,
    rig: rig_.Rig,
    nax_pipes: *const nax.Pipelines,
    i8_pipes: *const i8p.Pipelines,
    shape: c.Shape = undefined,
    mats: [2]ex.Matrix = undefined,
    kinds: [2]i8p.FastKind = .{ .mul1_10, .mcg_8 },
    repacked: [2]rig_.Ref = undefined,
    x: rig_.Ref = undefined,
    quant: rig_.Ref = undefined,
    w8: rig_.Ref = undefined,
    seq_scratch: rig_.Ref = undefined,
    y_got: rig_.Ref = undefined,
    y_ref: rig_.Ref = undefined,

    fn deinit(p: *SharedStagesProbe) void {
        p.rig.deinit();
    }

    pub fn prepare(p: *SharedStagesProbe, shape: c.Shape, fill: g.Fill, seed: u64) !bool {
        if (shape.rows == 0 or shape.k % 128 != 0 or shape.n % 128 != 0) return false;
        p.rig.reset();
        p.shape = shape;
        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();
        const x = try p.a.alloc(u16, shape.rows * shape.k);
        defer p.a.free(x);
        for (x) |*v| v.* = c.toBf16((rng.float(f32) * 2.0 - 1.0) * 0.8);
        if (fill == .nonfinite and shape.rows > 2) {
            x[shape.k + 3] = 0x7fc0;
            x[2 * shape.k + 5] = 0x7f80;
        }
        p.x = try p.rig.input(std.mem.sliceAsBytes(x));
        const su = try p.a.alloc(u16, shape.k);
        defer p.a.free(su);
        for (su) |*s| s.* = @bitCast(@as(f16, @floatCast(rng.float(f32) * 1.6 - 0.8)));
        const su_r = try p.rig.input(std.mem.sliceAsBytes(su));

        for (p.kinds, 0..) |kind, i| {
            const width = fmt.Width{ .halves = kind.halves() };
            const words = try p.a.alloc(i16, (shape.k / 16) * (shape.n / 16) * width.tileWords());
            defer p.a.free(words);
            for (words) |*w| w.* = rng.int(i16);
            const sv = try p.a.alloc(u16, shape.n);
            defer p.a.free(sv);
            for (sv) |*s| s.* = @bitCast(@as(f16, @floatCast(rng.float(f32) * 1.6 - 0.8)));
            p.mats[i] = .{
                .trellis = view(try p.rig.input(std.mem.sliceAsBytes(words)), 0),
                .suh = view(su_r, 0),
                .svh = view(try p.rig.input(std.mem.sliceAsBytes(sv)), 0),
                .k = shape.k,
                .n = shape.n,
                .width = width,
                .codebook = kind.codebook(),
            };
            p.repacked[i] = try p.rig.scratch(try nax.repackedBytes(shape.k, shape.n, width));
        }
        p.quant = try p.rig.scratch(try i8p.quantBytes(shape.k, shape.rows));
        p.w8 = try p.rig.scratch(try i8p.recommendedW8Bytes(shape.k, shape.n));
        p.seq_scratch = try p.rig.scratch(try i8p.scratchBytes(shape.k, shape.n, shape.rows));
        const total = 2 * shape.rows * shape.n * 2;
        p.y_got = try p.rig.output(total);
        p.y_ref = try p.rig.scratch(total);
        return true;
    }

    pub fn run(p: *SharedStagesProbe) !void {
        const s = p.shape;
        const rows_cfg = ex.Rows{ .count = s.rows, .x_stride = s.k, .y_stride = s.n, .output = .bf16 };
        const plane_b = s.rows * s.n * 2;
        const w8_cap = try i8p.recommendedW8Bytes(s.k, s.n);
        const pass = p.rig.begin();
        for (0..2) |i| try p.nax_pipes.encodeRepack(pass.e, p.mats[i], p.repacked[i].buf, p.repacked[i].off);
        pass.e.barrier();
        // Stage 1: single shared encodeQuantIn feeding both mul1 and mcg projections!
        try p.i8_pipes.encodeQuantIn(pass.e, p.mats[0], view(p.x, 0), view(p.quant, 0), rows_cfg);
        pass.e.barrier();
        for (0..2) |i| {
            if (i > 0) pass.e.barrier();
            try p.i8_pipes.encodeMatmul(pass.e, p.mats[i], p.kinds[i], p.repacked[i].buf, p.repacked[i].off, view(p.quant, 0), view(p.w8, 0), w8_cap, view(p.y_got, i * plane_b), rows_cfg);
        }
        pass.e.barrier();
        try p.rig.finish(pass);
    }

    pub fn replaced(p: *SharedStagesProbe) ![]const u8 {
        const s = p.shape;
        const rows_cfg = ex.Rows{ .count = s.rows, .x_stride = s.k, .y_stride = s.n, .output = .bf16 };
        const plane_b = s.rows * s.n * 2;
        const pass = p.rig.begin();
        for (0..2) |i| try p.nax_pipes.encodeRepack(pass.e, p.mats[i], p.repacked[i].buf, p.repacked[i].off);
        pass.e.barrier();
        for (0..2) |i| {
            try p.i8_pipes.encode(pass.e, p.mats[i], p.kinds[i], p.repacked[i].buf, p.repacked[i].off, view(p.x, 0), view(p.y_ref, i * plane_b), view(p.seq_scratch, 0), rows_cfg);
        }
        try p.rig.finish(pass);
        return p.rig.bytes(p.y_ref, 2 * plane_b);
    }

    pub fn count(p: *SharedStagesProbe) usize {
        return 2 * p.shape.rows * p.shape.n;
    }

    pub fn reference(p: *SharedStagesProbe, want: []f64, mag: []f64) !void {
        const ref_bytes = try p.replaced();
        for (0..p.count()) |i| {
            want[i] = c.read(.bf16, ref_bytes, i);
            mag[i] = @abs(want[i]) + 1.0;
        }
    }

    pub fn kernel(p: *SharedStagesProbe) g.Kernel {
        return .{
            .spec = .{
                .name = base ++ "shared-suh stages (mul1+mcg)",
                .accum = .none,
                .depth = depthZero,
                .out = .bf16,
                .replaces = "sequential exl3_nax_int8.encode",
                .served = &std_shapes,
            },
            .ctx = p,
            .vt = &vt,
        };
    }

    const vt = g.hooks(SharedStagesProbe);
};

pub const Suite = struct {
    a: std.mem.Allocator,
    nax_pipes: ?nax.Pipelines = null,
    i8_pipes: ?i8p.Pipelines = null,
    probes: std.ArrayList(*Probe) = .empty,
    stages: ?*SharedStagesProbe = null,

    pub fn create(a: std.mem.Allocator, device: mtl.Device, queue: mtl.Queue, kernels: *std.ArrayList(g.Kernel), only: ?[]const u8) !*Suite {
        const s = try a.create(Suite);
        s.* = .{ .a = a };
        errdefer s.destroy();
        if (!device.tensorUnits()) return s;

        var any = only == null or std.mem.indexOf(u8, base ++ "shared-suh stages (mul1+mcg)", only.?) != null;
        if (!any) for (specs) |sp| {
            if (std.mem.indexOf(u8, sp.name, only.?) != null) {
                any = true;
                break;
            }
        };
        if (!any) return s;

        s.nax_pipes = try nax.Pipelines.load(device);
        s.i8_pipes = try i8p.Pipelines.load(device);

        for (specs) |sp| {
            if (only) |needle| if (std.mem.indexOf(u8, sp.name, needle) == null) continue;
            const p = try a.create(Probe);
            errdefer a.destroy(p);
            p.* = try Probe.init(a, device, queue, &s.nax_pipes.?, &s.i8_pipes.?, sp);
            errdefer p.deinit();
            try contract.register(a, &s.probes, kernels, p, p.kernel());
        }
        if (only == null or std.mem.indexOf(u8, base ++ "shared-suh stages (mul1+mcg)", only.?) != null) {
            const sp = try a.create(SharedStagesProbe);
            sp.* = .{ .a = a, .rig = .{ .a = a, .device = device, .queue = queue }, .nax_pipes = &s.nax_pipes.?, .i8_pipes = &s.i8_pipes.? };
            s.stages = sp;
            try kernels.append(a, sp.kernel());
        }
        return s;
    }

    pub fn destroy(s: *Suite) void {
        if (s.stages) |sp| {
            sp.deinit();
            s.a.destroy(sp);
        }
        for (s.probes.items) |p| {
            p.deinit();
            s.a.destroy(p);
        }
        s.probes.deinit(s.a);
        if (s.i8_pipes) |*ip| ip.deinit();
        if (s.nax_pipes) |*np| np.deinit();
        s.a.destroy(s);
    }
};
