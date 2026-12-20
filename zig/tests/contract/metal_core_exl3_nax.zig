//! Five-gate Metal contract suite for core/exl3_nax (all 18 mul1/mcg widths, composable stages, controls) + dequant.
const std = @import("std");
const mtl = @import("metal");
const tf = @import("tensorfold");
const sources = @import("kernel_sources");
const contract = @import("contract");
const rig_ = @import("rig.zig");
const dequant_suite = @import("metal_core_exl3_dequant.zig");
const int8_suite = @import("metal_core_exl3_nax_int8.zig");

const c = contract.spec;
const g = contract.gates;
const ex = tf.exl3_projection;
const nax = tf.exl3_nax;
const fmt = ex.format;

const base = "core exl3 nax ";
const sums_why = "fp32 NAX tensor accumulation of fp16 terms: fp16 sums overflow under stress while fp32 stays within bound";

const full_served = [_]c.Shape{
    .{ .rows = 5, .n = 128, .k = 256 },
    .{ .rows = 9, .n = 128, .k = 256 },
    .{ .rows = 17, .n = 128, .k = 256 },
    .{ .rows = 33, .n = 128, .k = 256 },
    .{ .rows = 65, .n = 128, .k = 384 },
    .{ .rows = 121, .n = 128, .k = 256 },
};

const seq_pf_served = [_]c.Shape{
    .{ .rows = 65, .n = 128, .k = 384 },
    .{ .rows = 129, .n = 128, .k = 256 },
};

const quick_served = [_]c.Shape{
    .{ .rows = 5, .n = 128, .k = 256 },
    .{ .rows = 17, .n = 128, .k = 256 },
    .{ .rows = 65, .n = 128, .k = 256 },
};

const stage_served = [_]c.Shape{
    .{ .rows = 5, .n = 128, .k = 256 },
    .{ .rows = 17, .n = 128, .k = 256 },
    .{ .rows = 65, .n = 128, .k = 256 },
};

fn depth(s: c.Shape) usize {
    return s.k + 16;
}

fn view(r: rig_.Ref, extra: usize) ex.View {
    return .{ .buffer = r.buf, .offset = r.off + extra };
}

const Ctl = enum { none, bad_mul1, bad_mcg, bad_o1, bad_w3 };

const WidthProbe = struct {
    a: std.mem.Allocator,
    rig: rig_.Rig,
    name: []const u8,
    kind: nax.FastKind,
    full: bool,
    prefill: nax.PrefillMode = .split_k4,
    ctl: Ctl = .none,
    base_pipes: *const ex.Pipelines,
    nax_pipes: *const nax.Pipelines,
    owned_nax: ?nax.Pipelines = null,
    shape: c.Shape = undefined,
    words: []i16 = &.{},
    svh: []u16 = &.{},
    rot_x: []f16 = &.{},
    wq: []f16 = &.{},
    m: ex.Matrix = undefined,
    x: rig_.Ref = undefined,
    y: rig_.Ref = undefined,
    scratch: rig_.Ref = undefined,
    repacked: rig_.Ref = undefined,

    fn init(
        a: std.mem.Allocator,
        device: mtl.Device,
        queue: mtl.Queue,
        base_pipes: *const ex.Pipelines,
        shared_nax: *const nax.Pipelines,
        name: []const u8,
        kind: nax.FastKind,
        full: bool,
        ctl: Ctl,
    ) !WidthProbe {
        var owned: ?nax.Pipelines = null;
        if (ctl != .none) {
            const pair: [2][]const u8 = switch (ctl) {
                .bad_mul1 => .{ "0x83DCD12Du", "0x83DCD12Eu" },
                .bad_mcg => .{ "0xCBAC1FEDu", "0xCBAC1FEEu" },
                .bad_o1 => .{ "O1 = (H + 1u) >> 1;", "O1 = H >> 1;" },
                .bad_w3 => .{ "HALVES > 12u", "HALVES > 16u" },
                .none => unreachable,
            };
            if (std.mem.indexOf(u8, sources.core_exl3_nax, pair[0]) == null) return error.ControlNotPlanted;
            const src = try std.mem.replaceOwned(u8, a, sources.core_exl3_nax, pair[0], pair[1]);
            defer a.free(src);
            owned = try nax.Pipelines.loadSource(device, src);
        }
        return .{
            .a = a,
            .rig = .{ .a = a, .device = device, .queue = queue },
            .name = name,
            .kind = kind,
            .full = full,
            .ctl = ctl,
            .base_pipes = base_pipes,
            .nax_pipes = shared_nax,
            .owned_nax = owned,
        };
    }

    fn deinit(p: *WidthProbe) void {
        p.drop();
        if (p.owned_nax) |*on| on.deinit();
        p.rig.deinit();
    }

    fn drop(p: *WidthProbe) void {
        p.a.free(p.words);
        p.a.free(p.svh);
        p.a.free(p.rot_x);
        p.a.free(p.wq);
        p.words = &.{};
        p.svh = &.{};
        p.rot_x = &.{};
        p.wq = &.{};
        p.rig.reset();
    }

    pub fn prepare(p: *WidthProbe, shape: c.Shape, fill: g.Fill, seed: u64) !bool {
        if (shape.rows == 0 or shape.k % 128 != 0 or shape.n % 128 != 0) return false;
        p.drop();
        p.shape = shape;
        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();
        const width = fmt.Width{ .halves = p.kind.halves() };
        p.words = try p.a.alloc(i16, (shape.k / 16) * (shape.n / 16) * width.tileWords());
        const suh = try p.a.alloc(u16, shape.k);
        defer p.a.free(suh);
        p.svh = try p.a.alloc(u16, shape.n);
        const x = try p.a.alloc(u16, shape.rows * shape.k);
        defer p.a.free(x);
        if (fill == .stress) {
            @memset(p.words, 0);
            @memset(suh, 0x3c00);
            @memset(p.svh, 0x3c00);
            @memset(x, 0);
            for (0..shape.rows) |r| for (0..shape.k / 128) |b| {
                x[r * shape.k + b * 128] = c.toBf16(46336);
            };
        } else {
            for (p.words) |*w| w.* = rng.int(i16);
            for (suh) |*s| s.* = @bitCast(@as(f16, @floatCast(rng.float(f32) * 2.0 - 1.0)));
            for (p.svh) |*s| s.* = @bitCast(@as(f16, @floatCast(rng.float(f32) * 2.0 - 1.0)));
            for (x) |*v| v.* = c.toBf16(rng.float(f32) * 2.0 - 1.0);
            if (fill == .nonfinite and shape.rows > 2) {
                x[shape.k + 3] = 0x7fc0;
                x[2 * shape.k + 5] = 0x7f80;
                x[2 * shape.k + 9] = 0xff80;
            }
        }
        p.rot_x = try p.a.alloc(f16, shape.rows * shape.k);
        for (0..shape.rows) |r| for (0..shape.k / 128) |b| {
            var blk: [128]f32 = undefined;
            for (&blk, 0..) |*dst, j| {
                const idx = b * 128 + j;
                const xv: f32 = @bitCast(@as(u32, x[r * shape.k + idx]) << 16);
                const sv: f32 = @as(f16, @bitCast(suh[idx]));
                dst.* = xv * sv;
            }
            ex.decoder.hadamard(&blk);
            for (blk, 0..) |v, j| p.rot_x[r * shape.k + b * 128 + j] = @floatCast(v);
        };
        p.x = try p.rig.input(std.mem.sliceAsBytes(x));
        const t = try p.rig.input(std.mem.sliceAsBytes(p.words));
        const su = try p.rig.input(std.mem.sliceAsBytes(suh));
        const sv = try p.rig.input(std.mem.sliceAsBytes(p.svh));
        p.m = .{
            .trellis = view(t, 0),
            .suh = view(su, 0),
            .svh = view(sv, 0),
            .k = shape.k,
            .n = shape.n,
            .width = width,
            .codebook = p.kind.codebook(),
        };
        p.y = try p.rig.output(shape.rows * shape.n * 2);
        p.scratch = try p.rig.scratch(try ex.scratchBytes(shape.k, shape.n, shape.rows));
        p.repacked = try p.rig.scratch(try nax.repackedBytes(shape.k, shape.n, width));
        return true;
    }

    pub fn run(p: *WidthProbe) !void {
        const np = if (p.owned_nax) |*on| on else p.nax_pipes;
        const pass = p.rig.begin();
        try np.encodeRepack(pass.e, p.m, p.repacked.buf, p.repacked.off);
        pass.e.barrier();
        const r = ex.Rows{ .count = p.shape.rows, .x_stride = p.shape.k, .y_stride = p.shape.n, .output = .bf16 };
        if (p.prefill == .split_k4) {
            try np.encode(p.base_pipes, pass.e, p.m, p.kind, p.repacked.buf, p.repacked.off, view(p.x, 0), view(p.y, 0), view(p.scratch, 0), r);
        } else {
            const rot = view(p.scratch, 0);
            const sums = view(p.scratch, try ex.rotatedBytes(p.m.k, r.count));
            try nax.encodeRotateIn(p.base_pipes, pass.e, p.m, view(p.x, 0), rot, r);
            pass.e.barrier();
            try np.encodeMatmulPrefill(pass.e, p.m, p.kind, p.repacked.buf, p.repacked.off, rot, sums, r.count, p.prefill);
            pass.e.barrier();
            try nax.encodeRotateOut(p.base_pipes, pass.e, p.m, sums, view(p.y, 0), r);
            pass.e.barrier();
        }
        try p.rig.finish(pass);
    }

    pub fn count(p: *WidthProbe) usize {
        return p.shape.rows * p.shape.n;
    }

    fn outputs(p: *WidthProbe, want: []f64, mag: ?[]f64, acc: ?c.Accum, order: g.Order) !void {
        const s = p.shape;
        const xs = p.rot_x;
        if (p.wq.len == 0) {
            p.wq = try p.a.alloc(f16, s.k * s.n);
            fmt.unpack(p.m.width, p.kind.codebook(), p.words, s.k / 16, s.n / 16, p.wq);
        }
        const terms = try p.a.alloc(f64, s.k);
        defer p.a.free(terms);
        const abs = try p.a.alloc(f64, s.rows * s.n);
        defer p.a.free(abs);
        for (0..s.rows) |r| for (0..s.n) |j| {
            var total: f64 = 0;
            for (terms, 0..) |*e, q| {
                e.* = @as(f64, xs[r * s.k + q]) * @as(f64, p.wq[q * s.n + j]);
                total += @abs(e.*);
            }
            var sum: f64 = 0;
            if (acc) |ac| {
                sum = contract.rows.sumIn(ac, order, terms);
            } else {
                for (terms) |e| sum += e;
            }
            want[r * s.n + j] = sum;
            abs[r * s.n + j] = total;
        };
        fmt.rotate(want, s.rows, s.n, 1);
        for (0..s.rows) |r| for (0..s.n) |j| {
            const sc: f64 = @as(f16, @bitCast(p.svh[j]));
            want[r * s.n + j] *= sc;
            if (mag) |mg| {
                var block: f64 = 0;
                const b0 = j - j % 128;
                for (b0..b0 + 128) |col| block += abs[r * s.n + col];
                mg[r * s.n + j] = block / std.math.sqrt(128.0) * @abs(sc);
            }
        };
    }

    pub fn reference(p: *WidthProbe, want: []f64, mag: []f64) !void {
        return p.outputs(want, mag, null, .sequential);
    }

    pub fn simulate(p: *WidthProbe, acc: c.Accum, order: g.Order, out: []f64) !void {
        return p.outputs(out, null, acc, order);
    }

    pub fn kernel(p: *WidthProbe) g.Kernel {
        return .{
            .spec = .{
                .name = p.name,
                .accum = .f32,
                .depth = depth,
                .ops = 4,
                .out = .bf16,
                .served = if (p.prefill == .seq_128x64) &seq_pf_served else if (p.full) &full_served else &quick_served,
                .sums = .{ .f16 = 4, .bf16 = 0, .exact = false, .why = sums_why },
            },
            .ctx = p,
            .vt = &vt,
            .control = if (p.ctl != .none) .shapes else null,
        };
    }

    const vt = g.hooks(WidthProbe);
};

/// Verifies composable concurrent stages (independent-suh + shared-suh) equal sequential exl3_nax.encode bit-for-bit.
const StagesProbe = struct {
    a: std.mem.Allocator,
    rig: rig_.Rig,
    base_pipes: *const ex.Pipelines,
    nax_pipes: *const nax.Pipelines,
    shape: c.Shape = undefined,
    mats: [3]ex.Matrix = undefined,
    kinds: [3]nax.FastKind = .{ .mul1_5, .mcg_7, .mul1_14 },
    repacked: [3]rig_.Ref = undefined,
    x: rig_.Ref = undefined,
    y_got: rig_.Ref = undefined,
    y_ref: rig_.Ref = undefined,
    rot0: rig_.Ref = undefined,
    rot1: rig_.Ref = undefined,
    sums: [3]rig_.Ref = undefined,
    seq_scratch: rig_.Ref = undefined,

    fn deinit(p: *StagesProbe) void {
        p.rig.deinit();
    }

    pub fn prepare(p: *StagesProbe, shape: c.Shape, fill: g.Fill, seed: u64) !bool {
        if (shape.rows == 0 or shape.k % 128 != 0 or shape.n % 128 != 0) return false;
        p.rig.reset();
        p.shape = shape;
        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();
        const x = try p.a.alloc(u16, shape.rows * shape.k);
        defer p.a.free(x);
        for (x) |*v| v.* = c.toBf16(rng.float(f32) * 2.0 - 1.0);
        if (fill == .nonfinite and shape.rows > 2) {
            x[shape.k + 3] = 0x7fc0;
            x[2 * shape.k + 5] = 0x7f80;
        }
        p.x = try p.rig.input(std.mem.sliceAsBytes(x));

        const su0 = try p.a.alloc(u16, shape.k);
        defer p.a.free(su0);
        const su1 = try p.a.alloc(u16, shape.k);
        defer p.a.free(su1);
        for (su0) |*s| s.* = @bitCast(@as(f16, @floatCast(rng.float(f32) * 2.0 - 1.0)));
        for (su1) |*s| s.* = @bitCast(@as(f16, @floatCast(rng.float(f32) * 2.0 - 1.0)));
        const su0_r = try p.rig.input(std.mem.sliceAsBytes(su0));
        const su1_r = try p.rig.input(std.mem.sliceAsBytes(su1));

        for (p.kinds, 0..) |kind, i| {
            const width = fmt.Width{ .halves = kind.halves() };
            const words = try p.a.alloc(i16, (shape.k / 16) * (shape.n / 16) * width.tileWords());
            defer p.a.free(words);
            for (words) |*w| w.* = rng.int(i16);
            const sv = try p.a.alloc(u16, shape.n);
            defer p.a.free(sv);
            for (sv) |*s| s.* = @bitCast(@as(f16, @floatCast(rng.float(f32) * 2.0 - 1.0)));
            const tr = try p.rig.input(std.mem.sliceAsBytes(words));
            const svr = try p.rig.input(std.mem.sliceAsBytes(sv));
            p.mats[i] = .{
                .trellis = view(tr, 0),
                .suh = view(if (i == 1) su1_r else su0_r, 0), // mat 0 & mat 2 share su0; mat 1 has independent su1
                .svh = view(svr, 0),
                .k = shape.k,
                .n = shape.n,
                .width = width,
                .codebook = kind.codebook(),
            };
            p.repacked[i] = try p.rig.scratch(try nax.repackedBytes(shape.k, shape.n, width));
            p.sums[i] = try p.rig.scratch(try nax.sumsBytes(shape.n, shape.rows));
        }
        const rot_b = try ex.rotatedBytes(shape.k, shape.rows);
        p.rot0 = try p.rig.scratch(rot_b);
        p.rot1 = try p.rig.scratch(rot_b);
        p.seq_scratch = try p.rig.scratch(try ex.scratchBytes(shape.k, shape.n, shape.rows));
        const total_out = 3 * shape.rows * shape.n * 2;
        p.y_got = try p.rig.output(total_out);
        p.y_ref = try p.rig.scratch(total_out);
        return true;
    }

    pub fn run(p: *StagesProbe) !void {
        const s = p.shape;
        const rows_cfg = ex.Rows{ .count = s.rows, .x_stride = s.k, .y_stride = s.n, .output = .bf16 };
        const plane_b = s.rows * s.n * 2;
        const pass = p.rig.begin();
        for (0..3) |i| try p.nax_pipes.encodeRepack(pass.e, p.mats[i], p.repacked[i].buf, p.repacked[i].off);
        pass.e.barrier();
        // Stage 1: only 2 rotate_in calls (mat 0 & mat 2 share rot0; mat 1 uses rot1) -> 1 barrier.
        try nax.encodeRotateIn(p.base_pipes, pass.e, p.mats[0], view(p.x, 0), view(p.rot0, 0), rows_cfg);
        try nax.encodeRotateIn(p.base_pipes, pass.e, p.mats[1], view(p.x, 0), view(p.rot1, 0), rows_cfg);
        pass.e.barrier();
        // Stage 2: 3 concurrent NAX matmuls -> 1 barrier.
        try p.nax_pipes.encodeMatmul(pass.e, p.mats[0], p.kinds[0], p.repacked[0].buf, p.repacked[0].off, view(p.rot0, 0), view(p.sums[0], 0), s.rows);
        try p.nax_pipes.encodeMatmul(pass.e, p.mats[1], p.kinds[1], p.repacked[1].buf, p.repacked[1].off, view(p.rot1, 0), view(p.sums[1], 0), s.rows);
        try p.nax_pipes.encodeMatmul(pass.e, p.mats[2], p.kinds[2], p.repacked[2].buf, p.repacked[2].off, view(p.rot0, 0), view(p.sums[2], 0), s.rows);
        pass.e.barrier();
        // Stage 3: 3 concurrent rotate_outs -> 1 barrier.
        for (0..3) |i| try nax.encodeRotateOut(p.base_pipes, pass.e, p.mats[i], view(p.sums[i], 0), view(p.y_got, i * plane_b), rows_cfg);
        pass.e.barrier();
        try p.rig.finish(pass);
    }

    pub fn replaced(p: *StagesProbe) ![]const u8 {
        const s = p.shape;
        const rows_cfg = ex.Rows{ .count = s.rows, .x_stride = s.k, .y_stride = s.n, .output = .bf16 };
        const plane_b = s.rows * s.n * 2;
        const pass = p.rig.begin();
        for (0..3) |i| try p.nax_pipes.encodeRepack(pass.e, p.mats[i], p.repacked[i].buf, p.repacked[i].off);
        pass.e.barrier();
        for (0..3) |i| {
            try p.nax_pipes.encode(p.base_pipes, pass.e, p.mats[i], p.kinds[i], p.repacked[i].buf, p.repacked[i].off, view(p.x, 0), view(p.y_ref, i * plane_b), view(p.seq_scratch, 0), rows_cfg);
        }
        try p.rig.finish(pass);
        return p.rig.bytes(p.y_ref, 3 * plane_b);
    }

    pub fn count(p: *StagesProbe) usize {
        return 3 * p.shape.rows * p.shape.n;
    }

    pub fn reference(p: *StagesProbe, want: []f64, mag: []f64) !void {
        const ref_bytes = try p.replaced();
        for (0..p.count()) |i| {
            want[i] = c.read(.bf16, ref_bytes, i);
            mag[i] = @abs(want[i]) + 1.0;
        }
    }

    pub fn kernel(p: *StagesProbe) g.Kernel {
        return .{
            .spec = .{
                .name = base ++ "composable stages",
                .accum = .none,
                .depth = depth,
                .out = .bf16,
                .replaces = "sequential exl3_nax.encode",
                .served = &stage_served,
            },
            .ctx = p,
            .vt = &vt,
        };
    }

    const vt = g.hooks(StagesProbe);
};

pub const Suite = struct {
    a: std.mem.Allocator,
    base_pipes: ?ex.Pipelines = null,
    nax_pipes: ?nax.Pipelines = null,
    widths: std.ArrayList(*WidthProbe) = .empty,
    stages: ?*StagesProbe = null,
    dequant: *dequant_suite.Suite,
    int8: *int8_suite.Suite,

    const controls = [_]struct { name: []const u8, kind: nax.FastKind, ctl: Ctl }{
        .{ .name = base ++ "control: bad mul1 multiplier", .kind = .mul1_5, .ctl = .bad_mul1 },
        .{ .name = base ++ "control: bad mcg multiplier", .kind = .mcg_7, .ctl = .bad_mcg },
        .{ .name = base ++ "control: bad odd-half O1", .kind = .mul1_5, .ctl = .bad_o1 },
        .{ .name = base ++ "control: bad high-width w3", .kind = .mul1_14, .ctl = .bad_w3 },
    };

    fn isFull(k: nax.FastKind) bool {
        return switch (k) {
            .mul1_4, .mcg_4, .mul1_5, .mcg_5, .mcg_7, .mul1_14, .mcg_14 => true,
            else => false,
        };
    }

    pub fn create(a: std.mem.Allocator, device: mtl.Device, queue: mtl.Queue, kernels: *std.ArrayList(g.Kernel), only: ?[]const u8) !*Suite {
        const s = try a.create(Suite);
        const dq = try dequant_suite.Suite.create(a, device, queue, kernels, only);
        errdefer dq.destroy();
        const i8s = try int8_suite.Suite.create(a, device, queue, kernels, only);
        errdefer i8s.destroy();
        s.* = .{ .a = a, .dequant = dq, .int8 = i8s };
        errdefer s.destroy();
        if (!device.tensorUnits()) return s;

        const seq_kinds = [_]nax.FastKind{ .mul1_4, .mul1_5, .mcg_7, .mul1_8, .mul1_12, .mul1_14, .mcg_16 };
        var any_nax = only == null or std.mem.indexOf(u8, base ++ "composable stages", only.?) != null;
        if (!any_nax) for (std.enums.values(nax.FastKind)) |k| {
            var buf: [64]u8 = undefined;
            const nm = std.fmt.bufPrint(&buf, "{s}{s}", .{ base, k.suffix() }) catch continue;
            if (std.mem.indexOf(u8, nm, only.?) != null) {
                any_nax = true;
                break;
            }
        };
        if (!any_nax) inline for (seq_kinds) |k| {
            if (std.mem.indexOf(u8, base ++ "prefill_seq " ++ @tagName(k), only.?) != null) any_nax = true;
        };
        if (!any_nax) for (controls) |ctl| {
            if (std.mem.indexOf(u8, ctl.name, only.?) != null) {
                any_nax = true;
                break;
            }
        };
        if (!any_nax) return s;

        s.base_pipes = try ex.Pipelines.load(device);
        s.nax_pipes = try nax.Pipelines.load(device);

        inline for (std.enums.values(nax.FastKind)) |k| {
            const label = base ++ @tagName(k);
            if (only == null or std.mem.indexOf(u8, label, only.?) != null) {
                const p = try a.create(WidthProbe);
                errdefer a.destroy(p);
                p.* = try WidthProbe.init(a, device, queue, &s.base_pipes.?, &s.nax_pipes.?, label, k, isFull(k), .none);
                errdefer p.deinit();
                try contract.register(a, &s.widths, kernels, p, p.kernel());
            }
        }
        inline for (seq_kinds) |k| {
            const label = base ++ "prefill_seq " ++ @tagName(k);
            if (only == null or std.mem.indexOf(u8, label, only.?) != null) {
                const p = try a.create(WidthProbe);
                errdefer a.destroy(p);
                p.* = try WidthProbe.init(a, device, queue, &s.base_pipes.?, &s.nax_pipes.?, label, k, false, .none);
                p.prefill = .seq_128x64;
                errdefer p.deinit();
                try contract.register(a, &s.widths, kernels, p, p.kernel());
            }
        }
        if (only == null or std.mem.indexOf(u8, base ++ "composable stages", only.?) != null) {
            const sp = try a.create(StagesProbe);
            sp.* = .{ .a = a, .rig = .{ .a = a, .device = device, .queue = queue }, .base_pipes = &s.base_pipes.?, .nax_pipes = &s.nax_pipes.? };
            s.stages = sp;
            try kernels.append(a, sp.kernel());
        }
        for (controls) |ctl| {
            if (only) |text| if (std.mem.indexOf(u8, ctl.name, text) == null) continue;
            const p = try a.create(WidthProbe);
            errdefer a.destroy(p);
            p.* = try WidthProbe.init(a, device, queue, &s.base_pipes.?, &s.nax_pipes.?, ctl.name, ctl.kind, false, ctl.ctl);
            errdefer p.deinit();
            try contract.register(a, &s.widths, kernels, p, p.kernel());
        }
        return s;
    }

    pub fn destroy(s: *Suite) void {
        if (s.stages) |sp| {
            sp.deinit();
            s.a.destroy(sp);
        }
        for (s.widths.items) |p| {
            p.deinit();
            s.a.destroy(p);
        }
        s.widths.deinit(s.a);
        if (s.nax_pipes) |*np| np.deinit();
        if (s.base_pipes) |*bp| bp.deinit();
        s.int8.destroy();
        s.dequant.destroy();
        s.a.destroy(s);
    }
};
