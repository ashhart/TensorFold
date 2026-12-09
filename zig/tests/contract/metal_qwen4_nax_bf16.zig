//! Contract suite for Qwen4 Metal 4 BF16 NAX and BF16 projection kernels (Gates 1-4 + planted controls).
const std = @import("std");
const mtl = @import("metal");
const ct = @import("contract");
const family = @import("qwen4").family;
const rig = @import("rig.zig");

const g = ct.gates;
const spec = ct.spec;
const rows_mod = ct.rows;

const Args = extern struct {
    rows: u32,
    n: u32,
    k: u32,
    ldy: u32,
    col_off: u32,
    act_mode: u32 = 0,
    streams: u32 = 1,
    pad0: u32 = 0,
};

const HcNormArgs = extern struct { rows: u32, hidden: u32, streams: u32, eps: f32 };

const Variant = enum { nax_gemm, nax_gemm_sn, nax_gu_swiglu, gemv_r8, ksplit_r8, hc_norm };
const Control = enum { production, bad_nan, bad_repeat, bad_shapes, bad_sums };

fn depthK(s: spec.Shape) usize {
    return s.k;
}

const gemm_shapes = [_]spec.Shape{
    .{ .rows = 32, .n = 640, .k = 128 },
    .{ .rows = 65, .n = 640, .k = 256 },
    .{ .rows = 32, .n = 512, .k = 1024 },
};
const sn_shapes = [_]spec.Shape{
    .{ .rows = 32, .n = 128, .k = 128 },
    .{ .rows = 45, .n = 256, .k = 256 },
};
const r8_shapes = [_]spec.Shape{
    .{ .rows = 8, .n = 128, .k = 128 },
    .{ .rows = 5, .n = 256, .k = 1024 },
};
const ksplit_shapes = [_]spec.Shape{
    .{ .rows = 8, .n = 64, .k = 1024 },
    .{ .rows = 5, .n = 128, .k = 1024 },
};
const norm_shapes = [_]spec.Shape{
    .{ .rows = 4, .n = 256, .k = 256 },
    .{ .rows = 2, .n = 2048, .k = 2048 },
};

fn projSourceFor(a: std.mem.Allocator, control: Control) ![]u8 {
    const base = family.metal_bf16.source;
    if (control != .bad_sums) return a.dupe(u8, base);
    const n1 = "acc[r] += dot(wa0, float4(*(const device bfloat4*)xr)) + dot(wb0, float4(*(const device bfloat4*)(xr + 4u)));";
    const n2 = "acc[r] += dot(wa1, float4(*(const device bfloat4*)xr)) + dot(wb1, float4(*(const device bfloat4*)(xr + 4u)));";
    const n3 = "acc[r] += dot(wa, float4(*(const device bfloat4*)xr)) + dot(wb, float4(*(const device bfloat4*)(xr + 4u)));";
    if (std.mem.indexOf(u8, base, n1) == null or std.mem.indexOf(u8, base, n2) == null or std.mem.indexOf(u8, base, n3) == null) return error.Qwen4ContractSourceChanged;
    const s1 = try std.mem.replaceOwned(u8, a, base, n1, "acc[r] = float(bfloat(acc[r] + dot(wa0, float4(*(const device bfloat4*)xr)) + dot(wb0, float4(*(const device bfloat4*)(xr + 4u)))));");
    defer a.free(s1);
    const s2 = try std.mem.replaceOwned(u8, a, s1, n2, "acc[r] = float(bfloat(acc[r] + dot(wa1, float4(*(const device bfloat4*)xr)) + dot(wb1, float4(*(const device bfloat4*)(xr + 4u)))));");
    defer a.free(s2);
    return std.mem.replaceOwned(u8, a, s2, n3, "acc[r] = float(bfloat(acc[r] + dot(wa, float4(*(const device bfloat4*)xr)) + dot(wb, float4(*(const device bfloat4*)(xr + 4u)))));");
}

fn naxSourceFor(a: std.mem.Allocator, control: Control) ![]u8 {
    const base = family.metal_bf16.nax_source;
    return switch (control) {
        .production, .bad_sums => a.dupe(u8, base),
        .bad_nan => blk: {
            const needle = "Yb[ulong(idx[1]) * ldy + uint(idx[0])] = bfloat(acc[i]);";
            const needle2 = "if (r < a.rows && c < a.n) Y[ulong(r) * ldy + col_off + c] = q4_bnax_post(acc[i], act_mode, streams);";
            if (std.mem.indexOf(u8, base, needle) == null or std.mem.indexOf(u8, base, needle2) == null) return error.Qwen4ContractSourceChanged;
            const s1 = try std.mem.replaceOwned(u8, a, base, needle, "Yb[ulong(idx[1]) * ldy + uint(idx[0])] = isnan(acc[i]) ? bfloat(0.0f) : bfloat(acc[i]);");
            defer a.free(s1);
            break :blk try std.mem.replaceOwned(u8, a, s1, needle2, "if (r < a.rows && c < a.n) Y[ulong(r) * ldy + col_off + c] = isnan(acc[i]) ? bfloat(0.0f) : q4_bnax_post(acc[i], act_mode, streams);");
        },
        .bad_repeat => blk: {
            const needle = "if (r < a.rows && c < a.n) Y[ulong(r) * ldy + col_off + c] = q4_bnax_post(acc[i], act_mode, streams);";
            const needle2 = "Yb[ulong(idx[1]) * ldy + uint(idx[0])] = bfloat(acc[i]);";
            if (std.mem.indexOf(u8, base, needle) == null or std.mem.indexOf(u8, base, needle2) == null) return error.Qwen4ContractSourceChanged;
            const s1 = try std.mem.replaceOwned(u8, a, base, needle2, "Yb[ulong(idx[1]) * ldy + uint(idx[0])] = bfloat(acc[i] + float(a.pad0));");
            defer a.free(s1);
            break :blk try std.mem.replaceOwned(u8, a, s1, needle, "if (r < a.rows && c < a.n) Y[ulong(r) * ldy + col_off + c] = q4_bnax_post(acc[i] + float(a.pad0), act_mode, streams);");
        },
        .bad_shapes => blk: {
            const needle = "if (r < a.rows && c < a.n) Y[ulong(r) * ldy + col_off + c] = q4_bnax_post(acc[i], act_mode, streams);";
            const needle2 = "Yb[ulong(idx[1]) * ldy + uint(idx[0])] = bfloat(acc[i]);";
            if (std.mem.indexOf(u8, base, needle) == null or std.mem.indexOf(u8, base, needle2) == null) return error.Qwen4ContractSourceChanged;
            const s1 = try std.mem.replaceOwned(u8, a, base, needle2, "Yb[ulong(idx[1]) * ldy + uint(idx[0])] = bfloat(acc[i] + 2.0f);");
            defer a.free(s1);
            break :blk try std.mem.replaceOwned(u8, a, s1, needle, "if (r < a.rows && c < a.n) Y[ulong(r) * ldy + col_off + c] = q4_bnax_post(acc[i] + 2.0f, act_mode, streams);");
        },
    };
}

fn fillStressMat(x: []u16, w: []u16, rows: usize, n: usize, k: usize, _: std.Random) void {
    const half_k = k / 2;
    for (0..n) |col| {
        const w_row = w[col * k ..][0..k];
        for (0..half_k) |i| {
            w_row[i] = spec.toBf16(1.0);
            w_row[half_k + i] = spec.toBf16(1.0);
        }
    }
    for (0..rows) |r| {
        const x_row = x[r * k ..][0..k];
        // Exact BF16: 32 terms of +1.0 plus cancelling +-512.0 halves -> exact 32.0 in f32, 0.0 in f16/bf16.
        for (0..half_k) |i| {
            x_row[i] = spec.toBf16(if (i < 32) 1.0 else 512.0);
            x_row[half_k + i] = spec.toBf16(if (i < 32) 0.0 else -512.0);
        }
    }
}

const Case = struct {
    a: std.mem.Allocator,
    rig: rig.Rig,
    pipe: mtl.Pipeline,
    variant: Variant,
    control: Control,
    shape: spec.Shape = gemm_shapes[0],
    run_id: u32 = 0,
    x_host: std.ArrayList(u16) = .empty,
    w_host: std.ArrayList(u16) = .empty,
    w2_host: std.ArrayList(u16) = .empty,
    nw_host: std.ArrayList(f32) = .empty,
    x_ref: rig.Ref = undefined,
    w_ref: rig.Ref = undefined,
    w2_ref: rig.Ref = undefined,
    y_ref: rig.Ref = undefined,

    fn deinit(c: *Case) void {
        c.nw_host.deinit(c.a);
        c.w2_host.deinit(c.a);
        c.w_host.deinit(c.a);
        c.x_host.deinit(c.a);
        c.rig.deinit();
        c.pipe.deinit();
    }

    pub fn prepare(c: *Case, s: spec.Shape, fill: g.Fill, seed: u64) !bool {
        c.rig.reset();
        c.shape = s;
        c.run_id = 0;
        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();
        c.x_host.clearRetainingCapacity();
        c.w_host.clearRetainingCapacity();
        c.w2_host.clearRetainingCapacity();
        c.nw_host.clearRetainingCapacity();
        if (c.variant == .hc_norm) {
            try c.x_host.resize(c.a, s.rows * s.k);
            try c.nw_host.resize(c.a, s.k);
            for (c.x_host.items) |*v| v.* = spec.toBf16(rng.float(f32) * 4.0 - 2.0);
            for (c.nw_host.items) |*v| v.* = 0.5 + rng.float(f32);
            if (fill == .nonfinite) {
                c.x_host.items[0] = spec.toBf16(std.math.nan(f32));
                if (s.rows > 1) c.x_host.items[s.k + 3] = spec.toBf16(std.math.inf(f32));
            }
            c.x_ref = try c.rig.input(std.mem.sliceAsBytes(c.x_host.items));
            c.w_ref = try c.rig.input(std.mem.sliceAsBytes(c.nw_host.items));
            c.y_ref = try c.rig.output(s.rows * s.k * 2);
            return true;
        }
        try c.x_host.resize(c.a, s.rows * s.k);
        try c.w_host.resize(c.a, s.n * s.k);
        for (c.x_host.items) |*v| v.* = spec.toBf16((rng.float(f32) * 2.0 - 1.0) * 0.5);
        for (c.w_host.items) |*v| v.* = spec.toBf16((rng.float(f32) * 2.0 - 1.0) * 0.5);
        if (c.variant == .nax_gu_swiglu) {
            try c.w2_host.resize(c.a, s.n * s.k);
            for (c.w2_host.items) |*v| v.* = spec.toBf16((rng.float(f32) * 2.0 - 1.0) * 0.5);
        }
        if (fill == .stress) {
            fillStressMat(c.x_host.items, c.w_host.items, s.rows, s.n, s.k, rng);
        } else if (fill == .nonfinite) {
            const nan_b = spec.toBf16(std.math.nan(f32));
            const inf_b = spec.toBf16(std.math.inf(f32));
            c.x_host.items[0] = nan_b;
            if (s.rows > 1) {
                for (0..s.k) |kk| c.w_host.items[kk] = spec.toBf16(1.0);
                c.x_host.items[s.k] = inf_b;
            }
        }
        c.x_ref = try c.rig.input(std.mem.sliceAsBytes(c.x_host.items));
        c.w_ref = try c.rig.input(std.mem.sliceAsBytes(c.w_host.items));
        if (c.variant == .nax_gu_swiglu) c.w2_ref = try c.rig.input(std.mem.sliceAsBytes(c.w2_host.items));
        c.y_ref = try c.rig.output(s.rows * s.n * 2);
        return true;
    }

    pub fn run(c: *Case) !void {
        const pass = c.rig.begin();
        const e = pass.e;
        e.setPipeline(c.pipe);
        if (c.variant == .hc_norm) {
            const a: HcNormArgs = .{ .rows = @intCast(c.shape.rows), .hidden = @intCast(c.shape.k), .streams = 1, .eps = 1e-6 };
            e.setBuffer(c.x_ref.buf, c.x_ref.off, 0);
            e.setBuffer(c.w_ref.buf, c.w_ref.off, 1);
            e.setBuffer(c.y_ref.buf, c.y_ref.off, 2);
            e.setBytes(std.mem.asBytes(&a), 3);
            e.dispatchGroups(.{ .width = 1, .height = c.shape.rows, .depth = 1 }, .{ .width = 256, .height = 1, .depth = 1 });
            try c.rig.finish(pass);
            return;
        }
        const args: Args = .{
            .rows = @intCast(c.shape.rows),
            .n = @intCast(c.shape.n),
            .k = @intCast(c.shape.k),
            .ldy = @intCast(c.shape.n),
            .col_off = 0,
            .pad0 = if (c.control == .bad_repeat) c.run_id else 0,
        };
        c.run_id +%= 1;
        e.setBuffer(c.x_ref.buf, c.x_ref.off, 0);
        e.setBuffer(c.w_ref.buf, c.w_ref.off, 1);
        if (c.variant == .nax_gu_swiglu) {
            e.setBuffer(c.w2_ref.buf, c.w2_ref.off, 2);
            e.setBuffer(c.y_ref.buf, c.y_ref.off, 3);
            e.setBytes(std.mem.asBytes(&args), 4);
            e.dispatchGroups(.{ .width = (c.shape.n + 63) / 64, .height = (c.shape.rows + 63) / 64, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 });
        } else {
            e.setBuffer(c.y_ref.buf, c.y_ref.off, 2);
            e.setBytes(std.mem.asBytes(&args), 3);
            switch (c.variant) {
                .nax_gemm => e.dispatchGroups(.{ .width = (c.shape.n + 127) / 128, .height = (c.shape.rows + 63) / 64, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 }),
                .nax_gemm_sn => e.dispatchGroups(.{ .width = (c.shape.n + 63) / 64, .height = (c.shape.rows + 63) / 64, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 }),
                .gemv_r8 => e.dispatchGroups(.{ .width = (c.shape.n + 1) / 2, .height = 1, .depth = 1 }, .{ .width = 64, .height = 1, .depth = 1 }),
                .ksplit_r8 => e.dispatchGroups(.{ .width = c.shape.n, .height = 1, .depth = 1 }, .{ .width = 128, .height = 1, .depth = 1 }),
                else => unreachable,
            }
        }
        try c.rig.finish(pass);
    }

    pub fn count(c: *Case) usize {
        return c.shape.rows * c.shape.n;
    }

    pub fn reference(c: *Case, want: []f64, mag: []f64) !void {
        const rows = c.shape.rows;
        const n = c.shape.n;
        const k = c.shape.k;
        if (c.variant == .hc_norm) {
            for (0..rows) |r| {
                var sq: f64 = 0;
                for (0..k) |j| {
                    const v: f64 = spec.fromBf16(c.x_host.items[r * k + j]);
                    sq += v * v;
                }
                const rv = 1.0 / @sqrt(sq / @as(f64, @floatFromInt(k)) + 1e-6);
                for (0..k) |j| {
                    const v: f64 = spec.fromBf16(c.x_host.items[r * k + j]);
                    const y = (v * rv) * @as(f64, c.nw_host.items[j]);
                    want[r * k + j] = y;
                    mag[r * k + j] = @abs(y);
                }
            }
            return;
        }
        for (0..rows) |r| for (0..n) |j| {
            var sg: f64 = 0;
            var mg: f64 = 0;
            var su: f64 = 0;
            for (0..k) |kk| {
                const xv: f64 = spec.fromBf16(c.x_host.items[r * k + kk]);
                const gv: f64 = spec.fromBf16(c.w_host.items[j * k + kk]);
                const pg = xv * gv;
                sg += pg;
                mg += @abs(pg);
                if (c.variant == .nax_gu_swiglu) {
                    const uv: f64 = spec.fromBf16(c.w2_host.items[j * k + kk]);
                    su += xv * uv;
                }
            }
            if (c.variant == .nax_gu_swiglu) {
                const g_bf: f64 = spec.fromBf16(spec.toBf16(@floatCast(sg)));
                const u_bf: f64 = spec.fromBf16(spec.toBf16(@floatCast(su)));
                const e = @exp(-@abs(g_bf));
                const silu: f64 = spec.fromBf16(spec.toBf16(@floatCast((if (g_bf < 0) g_bf * e else g_bf) / (1.0 + e))));
                want[r * n + j] = silu * u_bf;
                mag[r * n + j] = @abs(want[r * n + j]) + mg;
            } else {
                want[r * n + j] = sg;
                mag[r * n + j] = mg;
            }
        };
    }

    pub fn simulate(c: *Case, acc: spec.Accum, order: rows_mod.Order, out: []f64) !void {
        const rows = c.shape.rows;
        const n = c.shape.n;
        const k = c.shape.k;
        const terms = try c.a.alloc(f64, k);
        defer c.a.free(terms);
        for (0..rows) |r| for (0..n) |j| {
            for (0..k) |kk| {
                terms[kk] = @as(f64, spec.fromBf16(c.x_host.items[r * k + kk])) * @as(f64, spec.fromBf16(c.w_host.items[j * k + kk]));
            }
            out[r * n + j] = rows_mod.sumIn(acc, order, terms);
        };
    }

    fn kernel(c: *Case, name: []const u8) g.Kernel {
        const vt = &struct {
            const v = g.hooks(Case);
        }.v;
        const has_sums = c.variant == .nax_gemm or c.variant == .gemv_r8 or c.variant == .ksplit_r8;
        return .{
            .spec = .{
                .name = name,
                .accum = if (has_sums) .f32 else .none,
                .depth = depthK,
                .ops = if (c.variant == .hc_norm or c.variant == .nax_gu_swiglu) 8 else 1,
                .mids = if (c.variant == .nax_gu_swiglu) 4 else 0,
                .out = .bf16,
                .served = switch (c.variant) {
                    .nax_gemm => &gemm_shapes,
                    .nax_gemm_sn, .nax_gu_swiglu => &sn_shapes,
                    .gemv_r8 => &r8_shapes,
                    .ksplit_r8 => &ksplit_shapes,
                    .hc_norm => &norm_shapes,
                },
                .sums = .{ .f16 = 50, .bf16 = 50 },
            },
            .ctx = c,
            .vt = vt,
            .control = switch (c.control) {
                .production => null,
                .bad_nan => .nonfinite,
                .bad_repeat => .repeat,
                .bad_shapes => .shapes,
                .bad_sums => .sums,
            },
        };
    }
};

pub const Suite = struct {
    a: std.mem.Allocator,
    cases: [10]Case = undefined,
    made: usize = 0,

    pub fn create(a: std.mem.Allocator, device: mtl.Device, queue: mtl.Queue, out: *std.ArrayList(g.Kernel), only: ?[]const u8) !*Suite {
        const s = try a.create(Suite);
        s.* = .{ .a = a };
        errdefer s.destroy();
        const Entry = struct { label: []const u8, variant: Variant, control: Control, fn_name: []const u8, nax: bool };
        const entries = [_]Entry{
            .{ .label = "metal Qwen4 bf16_nax gemm production", .variant = .nax_gemm, .control = .production, .fn_name = "qwen4_bf16_nax_gemm", .nax = true },
            .{ .label = "metal Qwen4 bf16_nax gemm bad_nan", .variant = .nax_gemm, .control = .bad_nan, .fn_name = "qwen4_bf16_nax_gemm", .nax = true },
            .{ .label = "metal Qwen4 bf16_nax gemm bad_repeat", .variant = .nax_gemm, .control = .bad_repeat, .fn_name = "qwen4_bf16_nax_gemm", .nax = true },
            .{ .label = "metal Qwen4 bf16_nax gemm bad_shapes", .variant = .nax_gemm, .control = .bad_shapes, .fn_name = "qwen4_bf16_nax_gemm", .nax = true },
            .{ .label = "metal Qwen4 bf16_proj gemv_r8 bad_sums", .variant = .gemv_r8, .control = .bad_sums, .fn_name = "qwen4_bf16_gemv_r8", .nax = false },
            .{ .label = "metal Qwen4 bf16_nax gemm_sn production", .variant = .nax_gemm_sn, .control = .production, .fn_name = "qwen4_bf16_nax_gemm_sn", .nax = true },
            .{ .label = "metal Qwen4 bf16_nax gu_swiglu production", .variant = .nax_gu_swiglu, .control = .production, .fn_name = "qwen4_bf16_gu_swiglu_nax", .nax = true },
            .{ .label = "metal Qwen4 bf16_proj gemv_r8 production", .variant = .gemv_r8, .control = .production, .fn_name = "qwen4_bf16_gemv_r8", .nax = false },
            .{ .label = "metal Qwen4 bf16_proj ksplit_r8 production", .variant = .ksplit_r8, .control = .production, .fn_name = "qwen4_bf16_ksplit_r8", .nax = false },
            .{ .label = "metal Qwen4 bf16_proj hc_norm production", .variant = .hc_norm, .control = .production, .fn_name = "qwen4_hc_norm_fused", .nax = false },
        };
        const tensor = device.tensorUnits();
        for (entries) |item| {
            if (item.nax and !tensor) continue;
            if (only) |needle| if (std.mem.indexOf(u8, item.label, needle) == null) continue;
            const src = if (item.nax) try naxSourceFor(a, item.control) else try projSourceFor(a, item.control);
            defer a.free(src);
            const lib = try mtl.Library.fromSource(device, src, mtl.CompileOptions.mlx());
            defer lib.deinit();
            const pipe = try mtl.Pipeline.init(device, lib, item.fn_name, false);
            const c = &s.cases[s.made];
            c.* = .{ .a = a, .rig = .{ .a = a, .device = device, .queue = queue }, .pipe = pipe, .variant = item.variant, .control = item.control };
            s.made += 1;
            try out.append(a, c.kernel(item.label));
        }
        return s;
    }

    pub fn destroy(s: *Suite) void {
        for (s.cases[0..s.made]) |*c| c.deinit();
        s.a.destroy(s);
    }
};
