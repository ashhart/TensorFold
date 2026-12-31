//! NemoChonk FITQ 2.0 dense and gate probes: exact bridge decode and FP16 NAX prefill.
const std = @import("std");
const contract = @import("contract");
const g = contract.gates;
const c = contract.spec;
const nc = @import("nc_fitq2");
const common = @import("metal_nemochonk_fitq2_common.zig");
const ref = @import("metal_nemochonk_fitq2_ref.zig");

const kf = nc.kf;
const kex = nc.kex;
const k16 = nc.k16;

pub const Kind = enum { exact, prefill, gate };

pub const Variant = struct {
    name: []const u8,
    kind: Kind,
    code: u32 = 12,
    rot_in: u32 = 128,
    rot_out: u32 = 128,
};

pub const base = "nemochonk fitq2 ";

pub const variants = [_]Variant{
    .{ .name = base ++ "exact dense fq5 raw", .kind = .exact, .code = 12, .rot_in = 0, .rot_out = 0 },
    .{ .name = base ++ "exact dense fq5 rotated", .kind = .exact, .code = 12, .rot_in = 128, .rot_out = 128 },
    .{ .name = base ++ "exact dense fq6 raw", .kind = .exact, .code = 14, .rot_in = 0, .rot_out = 0 },
    .{ .name = base ++ "exact dense fq6 rotated", .kind = .exact, .code = 14, .rot_in = 128, .rot_out = 128 },
    .{ .name = base ++ "prefill dense fq5 raw", .kind = .prefill, .code = 12, .rot_in = 0, .rot_out = 0 },
    .{ .name = base ++ "prefill dense fq5 rotated", .kind = .prefill, .code = 12, .rot_in = 128, .rot_out = 128 },
    .{ .name = base ++ "prefill dense fq6 raw", .kind = .prefill, .code = 14, .rot_in = 0, .rot_out = 0 },
    .{ .name = base ++ "prefill dense fq6 rotated", .kind = .prefill, .code = 14, .rot_in = 128, .rot_out = 128 },
    .{ .name = base ++ "prefill gate", .kind = .gate },
};

const served_exact = [_]c.Shape{
    .{ .rows = 4, .n = 128, .k = 256 },
    .{ .rows = 1, .n = 128, .k = 256 },
};
const served_prefill = [_]c.Shape{
    .{ .rows = 64, .n = 128, .k = 256 },
    .{ .rows = 128, .n = 128, .k = 256 },
};

fn depthOf(sh: c.Shape) usize {
    return @max(@max(sh.k, sh.n), 128);
}

pub fn fillX(a: std.mem.Allocator, rows: usize, k: usize, fill: g.Fill, seed: u32) ![]u16 {
    const x = try a.alloc(u16, rows * k);
    var st = seed;
    for (x) |*v| {
        const r = ref.randNext(&st);
        const f = @as(f32, @floatFromInt(@as(i32, @intCast(r % 2001)) - 1000)) / 500.0;
        v.* = ref.bf16OfF32(f);
    }
    if (fill == .stress) {
        for (0..rows) |r| for (0..k) |cc| {
            x[r * k + cc] = ref.bf16OfF32(if ((cc & 1) == 0) 65504.0 else -65504.0);
        };
    } else if (fill == .nonfinite) {
        for (0..rows) |r| {
            if ((r & 1) != 0) continue;
            x[r * k + 0] = ref.bf16OfF32(std.math.nan(f32));
            x[r * k + 1] = ref.bf16OfF32(std.math.inf(f32));
            x[r * k + 2] = ref.bf16OfF32(-std.math.inf(f32));
            x[r * k + 3] = 0x8000;
            x[r * k + 4] = 0x0000;
            x[r * k + 5] = 0x0001;
            x[r * k + 6] = ref.bf16OfF32(1e-40);
        }
    }
    return x;
}

fn fillGateW(a: std.mem.Allocator, n: usize, k: usize, seed: u32) ![]u16 {
    const w = try a.alloc(u16, n * k);
    var st = seed;
    for (w) |*v| {
        const r = ref.randNext(&st);
        const f = @as(f32, @floatFromInt(@as(i32, @intCast(r % 2001)) - 1000)) / 1000.0;
        v.* = ref.bf16OfF32(f);
    }
    return w;
}

pub const DenseProbe = struct {
    a: std.mem.Allocator,
    shared: *common.Shared,
    rig: @import("rig.zig").Rig,
    v: Variant,
    n: u32 = 128,
    k: u32 = 256,
    rows: u32 = 0,
    x: @import("rig.zig").Ref = undefined,
    out: @import("rig.zig").Ref = undefined,
    gw: @import("rig.zig").Ref = undefined,
    ws: @import("rig.zig").Ref = undefined,
    wsr: @import("rig.zig").Ref = undefined,
    wsi: @import("rig.zig").Ref = undefined,
    wso: @import("rig.zig").Ref = undefined,
    fx: ref.PackedDense = undefined,
    h_x: []u16 = &.{},
    h_w: []u16 = &.{},
    h_w_orig: []f32 = &.{},
    w: kf.DenseW = undefined,
    es: kex.ExactScratch = undefined,
    have_fx: bool = false,

    fn clear(p: *DenseProbe) void {
        if (p.have_fx) {
            p.fx.deinit(p.a);
            p.have_fx = false;
        }
        if (p.h_x.len > 0) p.a.free(p.h_x);
        if (p.h_w.len > 0) p.a.free(p.h_w);
        if (p.h_w_orig.len > 0) p.a.free(p.h_w_orig);
        p.h_x = &.{};
        p.h_w = &.{};
        p.h_w_orig = &.{};
        p.rig.reset();
    }

    pub fn deinit(p: *DenseProbe) void {
        p.clear();
        p.rig.deinit();
    }

    pub fn prepare(p: *DenseProbe, shape: c.Shape, fill: g.Fill, seed: u64) !bool {
        p.clear();
        switch (p.v.kind) {
            .exact => p.rows = if (shape.rows >= 4) 4 else 1,
            .prefill, .gate => p.rows = if (shape.rows >= 128) 128 else 64,
        }
        const seed32: u32 = @truncate(seed);
        if (p.v.kind == .gate) {
            p.h_w = try fillGateW(p.a, p.n, p.k, seed32 ^ 0x9e3779b9);
            p.gw = try p.rig.input(std.mem.sliceAsBytes(p.h_w));
        } else {
            p.fx = try ref.makePackedDense(p.a, p.n, p.k, p.v.code, p.v.rot_in, p.v.rot_out, seed32 ^ 0x51c0de17, p.v.rot_in == 128);
            p.have_fx = true;
            p.ws = try p.rig.input(p.fx.streams);
            p.wsr = try p.rig.input(p.fx.s_row);
            p.wso = try p.rig.input(p.fx.out_signs);
            p.wsi = try p.rig.input(if (p.fx.sign_in) |si| si else &.{});
            p.w = .{
                .streams = common.ref(p.ws),
                .s_row = common.ref(p.wsr),
                .sign_in = if (p.fx.sign_in != null) common.ref(p.wsi) else null,
                .out_signs = common.ref(p.wso),
                .n = p.n,
                .k = p.k,
                .code = p.v.code,
                .rot_in = p.v.rot_in,
                .rot_out = p.v.rot_out,
            };
            if (p.v.kind == .prefill) p.h_w_orig = try ref.decodeOriginalWeights(p.a, &p.fx);
        }
        p.h_x = try fillX(p.a, p.rows, p.k, fill, seed32 ^ 0x13579bdf);
        p.x = try p.rig.input(std.mem.sliceAsBytes(p.h_x));
        const out_bytes: usize = @as(usize, p.rows) * p.n * (if (p.v.kind == .prefill) @as(usize, 2) else @as(usize, 4));
        p.out = try p.rig.output(out_bytes);
        p.es = try common.exactScratch(&p.rig);
        return true;
    }

    pub fn run(p: *DenseProbe) !void {
        const pass = p.rig.begin();
        switch (p.v.kind) {
            .exact => {
                p.shared.exact.resetInd(pass.e, p.es);
                p.shared.exact.dense(pass.e, common.ref(p.x), p.w, common.ref(p.out), p.rows, p.k, p.n, 0, true, 0.0, 5, p.es);
            },
            .prefill => {
                const px = k16.prepX(&p.shared.fp16, pass.e, common.ref(p.x), p.rows, p.k, p.k, false, 0.0, p.es);
                _ = k16.densePrepared(&p.shared.fp16, pass.e, px, p.w, common.ref(p.out), p.rows, p.n, 0, false, p.es);
            },
            .gate => {
                const px = k16.prepX(&p.shared.fp16, pass.e, common.ref(p.x), p.rows, p.k, p.k, false, 0.0, p.es);
                _ = k16.gatePrepared(&p.shared.fp16, pass.e, px, common.ref(p.gw), common.ref(p.out), p.rows, p.n, p.k, p.n, p.es);
            },
        }
        try p.rig.finish(pass);
    }

    pub fn count(p: *DenseProbe) usize {
        return @as(usize, p.rows) * p.n;
    }

    pub fn reference(p: *DenseProbe, want: []f64, mag: []f64) !void {
        switch (p.v.kind) {
            .exact => {
                const tmp = try p.a.alloc(f32, @as(usize, p.rows) * p.n);
                defer p.a.free(tmp);
                try ref.exactDenseF32(p.a, &p.fx, p.h_x, p.rows, tmp);
                for (tmp, 0..) |v, i| {
                    want[i] = @floatCast(v);
                    mag[i] = @abs(want[i]);
                }
            },
            .prefill => ref.dotDenseF64(p.h_x, p.h_w_orig, p.rows, p.n, p.k, want, mag),
            .gate => ref.gateF64(p.h_x, p.h_w, p.rows, p.n, p.k, want, mag),
        }
    }

    pub fn simulate(p: *DenseProbe, acc: c.Accum, order: g.Order, out: []f64) !void {
        const terms = try p.a.alloc(f64, p.k);
        defer p.a.free(terms);
        for (0..p.rows) |r| for (0..p.n) |col| {
            for (0..p.k) |kk| {
                const xv = @as(f64, ref.f32OfBf16(p.h_x[r * p.k + kk]));
                const wv: f64 = switch (p.v.kind) {
                    .gate => @as(f64, ref.f32OfBf16(p.h_w[col * p.k + kk])),
                    else => @as(f64, p.h_w_orig[col * p.k + kk]),
                };
                terms[kk] = xv * wv;
            }
            out[r * p.n + col] = contract.rows.sumIn(acc, order, terms);
        };
    }

    pub fn check(p: *DenseProbe, at: g.Gate) anyerror!?[]const u8 {
        if (p.v.kind != .exact or (at != .shapes and at != .nonfinite)) return null;
        const got_bytes = try p.rig.outputBytes();
        const got: []const f32 = @alignCast(std.mem.bytesAsSlice(f32, got_bytes));
        const want = try p.a.alloc(f32, @as(usize, p.rows) * p.n);
        defer p.a.free(want);
        ref.exactDenseF32(p.a, &p.fx, p.h_x, p.rows, want) catch return "CPU reference unavailable";
        for (got, want) |gv, wv| {
            if (at == .nonfinite) {
                if (contract.spec.classOf(@floatCast(gv)) != contract.spec.classOf(@floatCast(wv))) return "non-finite class differs from the CPU Kulisch reference";
            } else if (ref.f32Bits(gv) != ref.f32Bits(wv)) {
                return "exact FITQ2 dense bits differ from the CPU Kulisch reference";
            }
        }
        return null;
    }

    const vt = g.hooks(DenseProbe);

    pub fn kernel(p: *DenseProbe) g.Kernel {
        const exact = p.v.kind == .exact;
        return .{
            .spec = .{
                .name = p.v.name,
                .accum = if (exact) .none else .f32,
                .depth = depthOf,
                .ops = if (p.v.kind == .prefill) 8 else 0,
                .mids = if (p.v.kind == .prefill) 1 else 0,
                .out = if (p.v.kind == .prefill) .bf16 else .f32,
                .nan = if (exact) .{ .stated = "exact code dot preserves IEEE classes" } else .propagate,
                .served = if (exact) &served_exact else &served_prefill,
                .sums = if (exact) .{ .f16 = 0, .bf16 = 0, .exact = true, .why = "no floating sums in the exact integer bridge" } else .{ .f16 = 4, .bf16 = 0, .why = "FP16-scaled FP32 accumulations reject narrower sums under stress", .exact = false },
            },
            .ctx = p,
            .vt = &vt,
        };
    }
};
