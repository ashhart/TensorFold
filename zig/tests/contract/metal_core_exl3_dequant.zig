//! Five-gate Metal contract suite for core/exl3_dequant (tf_exl3_dequant_rows_bf16) and planted controls.
const std = @import("std");
const mtl = @import("metal");
const tf = @import("tensorfold");
const sources = @import("kernel_sources");
const contract = @import("contract");
const rig_ = @import("rig.zig");

const c = contract.spec;
const g = contract.gates;
const ex = tf.exl3_projection;
const dq = tf.exl3_dequant;
const fmt = ex.format;

const base = "core exl3 dequant ";
const sums_why = "two 128-pt Hadamard stages in fp32: fp16 intermediate/sums overflow under large suh while fp32 stays exact";
const signs_why = "packed +/-1 signs bound Hadamard terms below fp16 overflow; fp32 accumulation is proved on f16-scale variants";
const signs_nan = "integer trellis and packed +/-1 sign inputs are always finite; NaN/Inf propagation is proved on f16-scale variants";

pub const Control = enum { none, drop_svh, half_buf };

pub const Variant = struct {
    name: []const u8,
    halves: u16,
    book: fmt.Codebook,
    signs: bool = false,
    row_start: usize = 0,
    row_count: usize = 128,
    n: usize = 128,
    k: usize = 256,
    ctl: Control = .none,
};

const variants = [_]Variant{
    .{ .name = base ++ "mul1 2.5-bit slice", .halves = 5, .book = .mul1, .row_start = 64, .row_count = 144, .n = 256, .k = 256 },
    .{ .name = base ++ "mul1 6-bit tail", .halves = 12, .book = .mul1, .row_start = 0, .row_count = 192, .n = 256, .k = 256 },
    .{ .name = base ++ "mcg 3.5-bit", .halves = 7, .book = .mcg, .row_start = 0, .row_count = 128, .n = 128, .k = 256 },
    .{ .name = base ++ "mcg 8-bit signs", .halves = 16, .book = .mcg, .signs = true, .row_start = 32, .row_count = 96, .n = 128, .k = 128 },
    .{ .name = base ++ "inst3 3-bit", .halves = 6, .book = .inst3, .row_start = 0, .row_count = 128, .n = 128, .k = 256 },
    .{ .name = base ++ "inst3 1-bit signs", .halves = 2, .book = .inst3, .signs = true, .row_start = 16, .row_count = 112, .n = 128, .k = 128 },
    .{ .name = base ++ "control: dropped svh scale", .halves = 5, .book = .mul1, .row_start = 64, .row_count = 144, .n = 256, .k = 256, .ctl = .drop_svh },
    .{ .name = base ++ "control: fp16 intermediate Hadamard", .halves = 5, .book = .mul1, .row_start = 0, .row_count = 128, .n = 128, .k = 128, .ctl = .half_buf },
};

fn depth(_: c.Shape) usize {
    return 256;
}

fn view(r: rig_.Ref) ex.View {
    return .{ .buffer = r.buf, .offset = r.off };
}

pub const Probe = struct {
    a: std.mem.Allocator,
    rig: rig_.Rig,
    v: Variant,
    pipes: *const dq.Pipelines,
    owned_pipes: ?dq.Pipelines = null,
    served_buf: [2]c.Shape = undefined,
    shape: c.Shape = undefined,
    row_start: usize = 0,
    row_count: usize = 0,
    words: []i16 = &.{},
    suh_f16: []f16 = &.{},
    svh_f16: []f16 = &.{},
    m: ex.Matrix = undefined,
    out: rig_.Ref = undefined,

    fn init(a: std.mem.Allocator, device: mtl.Device, queue: mtl.Queue, shared: *const dq.Pipelines, v: Variant) !Probe {
        var owned: ?dq.Pipelines = null;
        if (v.ctl != .none) {
            const needle: []const u8 = switch (v.ctl) {
                .drop_svh => "* sv_val",
                .half_buf => "threadgroup float buf[32][129];",
                .none => unreachable,
            };
            const repl: []const u8 = switch (v.ctl) {
                .drop_svh => "* 1.0f",
                .half_buf => "threadgroup half buf[32][129];",
                .none => unreachable,
            };
            if (std.mem.indexOf(u8, sources.core_exl3_dequant, needle) == null) return error.ControlNotPlanted;
            const src = try std.mem.replaceOwned(u8, a, sources.core_exl3_dequant, needle, repl);
            defer a.free(src);
            owned = try dq.Pipelines.loadSource(device, src);
        }
        var p = Probe{
            .a = a,
            .rig = .{ .a = a, .device = device, .queue = queue },
            .v = v,
            .pipes = shared,
            .owned_pipes = owned,
        };
        p.served_buf = .{
            .{ .rows = v.row_count, .n = v.n, .k = v.k },
            .{ .rows = v.row_count, .n = v.n, .k = if (v.k >= 256) 128 else 256 },
        };
        return p;
    }

    fn deinit(p: *Probe) void {
        p.drop();
        if (p.owned_pipes) |*op| op.deinit();
        p.rig.deinit();
    }

    fn drop(p: *Probe) void {
        p.a.free(p.words);
        p.a.free(p.suh_f16);
        p.a.free(p.svh_f16);
        p.words = &.{};
        p.suh_f16 = &.{};
        p.svh_f16 = &.{};
        p.rig.reset();
    }

    pub fn prepare(p: *Probe, shape: c.Shape, fill: g.Fill, seed: u64) !bool {
        if (shape.k == 0 or shape.k % 128 != 0 or shape.n == 0 or shape.n % 128 != 0) return false;
        p.drop();
        p.shape = shape;
        p.row_start = if (p.v.row_start < shape.n) p.v.row_start else 0;
        p.row_count = @min(p.v.row_count, shape.n - p.row_start);
        if (p.row_count == 0) return false;

        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();
        const width = fmt.Width{ .halves = p.v.halves };
        p.words = try p.a.alloc(i16, (shape.k / 16) * (shape.n / 16) * width.tileWords());
        p.suh_f16 = try p.a.alloc(f16, shape.k);
        p.svh_f16 = try p.a.alloc(f16, shape.n);

        const su_ref = if (p.v.signs) blk: {
            const packed_su = try p.a.alloc(i16, shape.k / 16);
            defer p.a.free(packed_su);
            for (packed_su) |*w| w.* = rng.int(i16);
            fmt.unpackSigns(packed_su, p.suh_f16);
            break :blk try p.rig.input(std.mem.sliceAsBytes(packed_su));
        } else blk: {
            if (fill == .stress) {
                @memset(p.suh_f16, @as(f16, 4096.0));
            } else {
                for (p.suh_f16) |*s| s.* = @floatCast(rng.float(f32) * 2.0 - 1.0);
                if (fill == .nonfinite) {
                    p.suh_f16[3] = std.math.nan(f16);
                    p.suh_f16[5] = std.math.inf(f16);
                    p.suh_f16[9] = -std.math.inf(f16);
                }
            }
            break :blk try p.rig.input(std.mem.sliceAsBytes(p.suh_f16));
        };

        const sv_ref = if (p.v.signs) blk: {
            const packed_sv = try p.a.alloc(i16, shape.n / 16);
            defer p.a.free(packed_sv);
            for (packed_sv) |*w| w.* = rng.int(i16);
            fmt.unpackSigns(packed_sv, p.svh_f16);
            break :blk try p.rig.input(std.mem.sliceAsBytes(packed_sv));
        } else blk: {
            if (fill == .stress) {
                @memset(p.svh_f16, @as(f16, 0.03125));
            } else {
                for (p.svh_f16) |*s| s.* = @floatCast(rng.float(f32) * 2.0 - 1.0);
                if (fill == .nonfinite and p.row_count >= 4) {
                    p.svh_f16[p.row_start + 1] = std.math.nan(f16);
                    p.svh_f16[p.row_start + 2] = std.math.inf(f16);
                    p.svh_f16[p.row_start + 3] = -std.math.inf(f16);
                }
            }
            break :blk try p.rig.input(std.mem.sliceAsBytes(p.svh_f16));
        };

        if (fill == .stress) {
            @memset(p.words, 0);
        } else {
            for (p.words) |*w| w.* = rng.int(i16);
        }

        const t_ref = try p.rig.input(std.mem.sliceAsBytes(p.words));
        p.m = .{
            .trellis = view(t_ref),
            .suh = view(su_ref),
            .svh = view(sv_ref),
            .k = shape.k,
            .n = shape.n,
            .width = width,
            .codebook = p.v.book,
            .suh_format = if (p.v.signs) .packed_signs else .f16,
            .svh_format = if (p.v.signs) .packed_signs else .f16,
        };
        p.out = try p.rig.output(p.row_count * shape.k * 2);
        return true;
    }

    pub fn run(p: *Probe) !void {
        const pipes = if (p.owned_pipes) |*op| op else p.pipes;
        const pass = p.rig.begin();
        try pipes.encodeRowsBf16(pass.e, p.m, view(p.out), p.row_start, p.row_count, p.shape.k);
        try p.rig.finish(pass);
    }

    pub fn count(p: *Probe) usize {
        return p.row_count * p.shape.k;
    }

    pub fn reference(p: *Probe, want: []f64, mag: []f64) !void {
        const k = p.shape.k;
        const n = p.shape.n;
        const dq_mat = try p.a.alloc(f64, k * n);
        defer p.a.free(dq_mat);
        const scratch = try p.a.alloc(f64, 2 * k * n);
        defer p.a.free(scratch);
        fmt.dequantize(p.m.width, p.v.book, p.words, k / 16, n / 16, p.suh_f16, p.svh_f16, dq_mat, scratch);

        const wq = try p.a.alloc(f16, k * n);
        defer p.a.free(wq);
        fmt.unpack(p.m.width, p.v.book, p.words, k / 16, n / 16, wq);

        const inv = 1.0 / 128.0;
        for (0..p.row_count) |ri| {
            const gn = p.row_start + ri;
            const nb = gn / 128;
            const sv_abs = @abs(@as(f64, p.svh_f16[gn]));
            for (0..k / 128) |kb| {
                var block_sum: f64 = 0;
                for (kb * 128..(kb + 1) * 128) |kk| {
                    for (nb * 128..(nb + 1) * 128) |nn| {
                        block_sum += @abs(@as(f64, wq[kk * n + nn]));
                    }
                }
                for (kb * 128..(kb + 1) * 128) |kk| {
                    want[ri * k + kk] = dq_mat[kk * n + gn];
                    mag[ri * k + kk] = block_sum * inv * @abs(@as(f64, p.suh_f16[kk])) * sv_abs;
                }
            }
        }
    }

    pub fn simulate(p: *Probe, acc: c.Accum, order: g.Order, out: []f64) !void {
        const k = p.shape.k;
        const n = p.shape.n;
        const wq = try p.a.alloc(f16, k * n);
        defer p.a.free(wq);
        fmt.unpack(p.m.width, p.v.book, p.words, k / 16, n / 16, wq);
        const mid = try p.a.alloc(f64, k * n);
        defer p.a.free(mid);
        const inv = 1.0 / std.math.sqrt(@as(f64, 128.0));
        var terms: [128]f64 = undefined;

        for (0..n) |col| for (0..k / 128) |kb| {
            for (0..128) |i| {
                for (0..128) |j| {
                    const sgn: f64 = if ((@popCount(i & j) & 1) == 1) -1.0 else 1.0;
                    terms[j] = sgn * @as(f64, wq[(kb * 128 + j) * n + col]);
                }
                const s = contract.rows.sumIn(acc, order, &terms);
                const scaled = s * inv * @as(f64, p.suh_f16[kb * 128 + i]);
                mid[(kb * 128 + i) * n + col] = switch (acc) {
                    .f16 => @as(f16, @floatCast(scaled)),
                    .bf16 => c.fromBf16(c.toBf16(@floatCast(scaled))),
                    else => scaled,
                };
            }
        };

        for (0..p.row_count) |ri| {
            const gn = p.row_start + ri;
            const nb = gn / 128;
            const local_n = gn % 128;
            const sv_v: f64 = p.svh_f16[gn];
            for (0..k) |kk| {
                for (0..128) |j| {
                    const sgn: f64 = if ((@popCount(local_n & j) & 1) == 1) -1.0 else 1.0;
                    terms[j] = sgn * mid[kk * n + nb * 128 + j];
                }
                out[ri * k + kk] = contract.rows.sumIn(acc, order, &terms) * inv * sv_v;
            }
        }
    }

    pub fn check(p: *Probe, at: g.Gate) !?[]const u8 {
        if (!p.v.signs) return null;
        const got = try p.rig.outputBytes();
        if (at == .nonfinite) {
            for (0..p.count()) |i| {
                if (c.classOf(c.read(.bf16, got, i)) != .finite) return "packed-signs dequant produced non-finite output";
            }
            return null;
        }
        if (at == .shapes) {
            const n = p.count();
            const want = try p.a.alloc(f64, n);
            defer p.a.free(want);
            const mag = try p.a.alloc(f64, n);
            defer p.a.free(mag);
            try p.reference(want, mag);
            const sp = p.kernel().spec;
            for (want, mag, 0..) |w, m, i| {
                const v = c.read(.bf16, got, i);
                const limit = c.bound(sp, p.shape, w, m);
                if (v != w and !(@abs(v - w) <= limit)) return "packed-signs dequant exceeded float64 bound";
            }
        }
        return null;
    }

    pub fn kernel(p: *Probe) g.Kernel {
        const sums_cfg: c.Sums = if (p.v.signs)
            .{ .f16 = 0, .bf16 = 0, .exact = false, .why = signs_why }
        else
            .{ .f16 = 4, .bf16 = 0, .exact = false, .why = sums_why };
        return .{
            .spec = .{
                .name = p.v.name,
                .accum = .f32,
                .depth = depth,
                .ops = 6,
                .out = .bf16,
                .nan = if (p.v.signs) .{ .stated = signs_nan } else .propagate,
                .served = &p.served_buf,
                .sums = sums_cfg,
            },
            .ctx = p,
            .vt = if (p.v.signs) &vt_signs else &vt_plain,
            .control = switch (p.v.ctl) {
                .none => null,
                .drop_svh => .shapes,
                .half_buf => .sums,
            },
        };
    }

    const vt = g.hooks(Probe);
    const vt_signs = vt;
    const vt_plain = blk: {
        var v = vt;
        v.check = null;
        break :blk v;
    };
};

pub const Suite = struct {
    a: std.mem.Allocator,
    shared: ?dq.Pipelines = null,
    probes: std.ArrayList(*Probe) = .empty,

    pub fn create(a: std.mem.Allocator, device: mtl.Device, queue: mtl.Queue, kernels: *std.ArrayList(g.Kernel), only: ?[]const u8) !*Suite {
        const s = try a.create(Suite);
        s.* = .{ .a = a };
        errdefer s.destroy();
        var needed = false;
        for (variants) |v| {
            if (only == null or std.mem.indexOf(u8, v.name, only.?) != null) {
                needed = true;
                break;
            }
        }
        if (!needed) return s;
        s.shared = try dq.Pipelines.load(device);
        for (variants) |v| {
            if (only) |text| if (std.mem.indexOf(u8, v.name, text) == null) continue;
            const p = try a.create(Probe);
            errdefer a.destroy(p);
            p.* = try Probe.init(a, device, queue, &s.shared.?, v);
            errdefer p.deinit();
            try contract.register(a, &s.probes, kernels, p, p.kernel());
        }
        return s;
    }

    pub fn destroy(s: *Suite) void {
        for (s.probes.items) |p| {
            p.deinit();
            s.a.destroy(p);
        }
        s.probes.deinit(s.a);
        if (s.shared) |*sh| sh.deinit();
        s.a.destroy(s);
    }
};
