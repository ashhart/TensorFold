//! Mistral-Contrastive Metal kernel contracts (ops, GEMM, causal & bidirectional attention) + planted red controls.
const std = @import("std");
const mtl = @import("metal");
const tf = @import("tensorfold");
const contract = @import("contract");
const rig_ = @import("rig.zig");

const c = contract.spec;
const g = contract.gates;
const rows_ref = contract.rows;
const mc = tf.mistral_contrastive.contracts;

fn depthOne(_: c.Shape) usize {
    return 1;
}
fn depthK(s: c.Shape) usize {
    return s.k;
}
fn bf(v: f64) f64 {
    return c.fromBf16(c.toBf16(@floatCast(v)));
}

fn fillRandBf(dst: []u16, rng: std.Random, scale: f32) void {
    for (dst) |*v| v.* = c.toBf16((rng.float(f32) * 2 - 1) * scale);
}

fn mcErfRef(x: f64) f64 {
    const a = @abs(x);
    const t = 1.0 / (1.0 + 0.3275911 * a);
    const poly = t * (0.254829592 + t * (-0.284496736 + t * (1.421413741 + t * (-1.453152027 + t * 1.061405429))));
    const res = 1.0 - poly * @exp(-a * a);
    return if (x < 0.0) -res else res;
}

pub const OpKind = enum {
    rms_norm,
    layer_norm,
    rope_1d,
    rope_2d,
    rope_3d,
    swiglu,
    gelu_exact,
    unfold_2x2,
    amax_pool,
    ctrl_rms_bad_div,
    ctrl_gelu_bad_const,
    ctrl_amax_hide_nan,

    fn controlGate(k: OpKind) ?c.Gate {
        return switch (k) {
            .ctrl_rms_bad_div, .ctrl_gelu_bad_const => .shapes,
            .ctrl_amax_hide_nan => .nonfinite,
            else => null,
        };
    }

    fn kernelName(k: OpKind) []const u8 {
        return switch (k) {
            .rms_norm, .ctrl_rms_bad_div => "mc_rms_norm",
            .layer_norm => "mc_layer_norm",
            .rope_1d => "mc_rope_1d_interleaved",
            .rope_2d => "mc_rope_2d_interleaved",
            .rope_3d => "mc_rope_3d_rotate_half",
            .swiglu => "mc_swiglu",
            .gelu_exact, .ctrl_gelu_bad_const => "mc_gelu_exact",
            .unfold_2x2 => "mc_unfold_2x2",
            .amax_pool, .ctrl_amax_hide_nan => "mc_amax_pool",
        };
    }

    fn displayName(k: OpKind) []const u8 {
        return switch (k) {
            .rms_norm => "mistral_contrastive ops mc_rms_norm",
            .layer_norm => "mistral_contrastive ops mc_layer_norm",
            .rope_1d => "mistral_contrastive ops mc_rope_1d_interleaved",
            .rope_2d => "mistral_contrastive ops mc_rope_2d_interleaved",
            .rope_3d => "mistral_contrastive ops mc_rope_3d_rotate_half",
            .swiglu => "mistral_contrastive ops mc_swiglu",
            .gelu_exact => "mistral_contrastive ops mc_gelu_exact",
            .unfold_2x2 => "mistral_contrastive ops mc_unfold_2x2",
            .amax_pool => "mistral_contrastive ops mc_amax_pool",
            .ctrl_rms_bad_div => "control: mistral_contrastive rms wrong mean width",
            .ctrl_gelu_bad_const => "control: mistral_contrastive gelu wrong scale",
            .ctrl_amax_hide_nan => "control: mistral_contrastive amax drops NaN",
        };
    }
};

const RmsArgs = extern struct { width: u32, eps: f32 };
const Rope1dArgs = extern struct { rows: u32, heads: u32, head_dim: u32, row_offset: u32, theta: f32 };
const Rope2dArgs = extern struct { rows: u32, frame_rows: u32, gw: u32, heads: u32, head_dim: u32, theta: f32 };
const Rope3dArgs = extern struct { rows: u32, mh: u32, mw: u32, heads: u32, head_dim: u32, theta: f32 };
const UnfoldArgs = extern struct { frames: u32, mh: u32, mw: u32, dim: u32 };
const AmaxArgs = extern struct { rows: u32, dim: u32 };

pub const OpProbe = struct {
    a: std.mem.Allocator,
    rig: rig_.Rig,
    pipe: mtl.Pipeline,
    op: OpKind,
    shape: c.Shape = .{ .rows = 0, .n = 0, .k = 0 },
    x: []u16 = &.{},
    w: []u16 = &.{},
    b: []u16 = &.{},
    arg0: rig_.Ref = undefined,
    arg1: rig_.Ref = undefined,
    arg2: rig_.Ref = undefined,
    out: rig_.Ref = undefined,
    gw: u32 = 4,
    mh: u32 = 2,
    mw: u32 = 2,

    pub fn init(a: std.mem.Allocator, device: mtl.Device, queue: mtl.Queue, op: OpKind) !OpProbe {
        const base = mc.opsSource();
        const src = switch (op) {
            .ctrl_rms_bad_div => try replaceOnce(a, base, "mc_sum(s, part, sg, lane) / float(p.width) + p.eps", "mc_sum(s, part, sg, lane) / float(p.width + 1u) + p.eps"),
            .ctrl_gelu_bad_const => try replaceOnce(a, base, "0.5f * v * (1.0f + mc_erf", "0.25f * v * (1.0f + mc_erf"),
            .ctrl_amax_hide_nan => try replaceOnce(a, base, "if (isnan(v) || v > best) best = v;", "if (v > best) best = v;"),
            else => try a.dupe(u8, base),
        };
        defer a.free(src);
        const lib = try mtl.Library.fromSource(device, src, .{ .language = mtl.CompileOptions.mlx().language, .math_functions = .precise });
        defer lib.deinit();
        return .{ .a = a, .rig = .{ .a = a, .device = device, .queue = queue }, .pipe = try mtl.Pipeline.init(device, lib, op.kernelName(), false), .op = op };
    }

    pub fn deinit(p: *OpProbe) void {
        p.drop();
        p.rig.deinit();
        p.pipe.deinit();
    }

    fn drop(p: *OpProbe) void {
        p.a.free(p.x);
        p.a.free(p.w);
        p.a.free(p.b);
        p.x = &.{};
        p.w = &.{};
        p.b = &.{};
        p.rig.reset();
    }

    pub fn kernel(p: *OpProbe) g.Kernel {
        const norm = p.op == .rms_norm or p.op == .layer_norm or p.op == .ctrl_rms_bad_div;
        const served: []const c.Shape = switch (p.op) {
            .rms_norm, .layer_norm, .ctrl_rms_bad_div => &.{ .{ .rows = 1, .n = 128, .k = 128 }, .{ .rows = 17, .n = 1024, .k = 1024 } },
            .rope_1d => &.{ .{ .rows = 1, .n = 1792, .k = 128 }, .{ .rows = 17, .n = 1792, .k = 128 } },
            .rope_2d => &.{ .{ .rows = 16, .n = 1024, .k = 128 }, .{ .rows = 24, .n = 1024, .k = 128 } },
            .rope_3d => &.{ .{ .rows = 12, .n = 1024, .k = 128 }, .{ .rows = 24, .n = 1024, .k = 128 } },
            .swiglu, .gelu_exact, .ctrl_gelu_bad_const => &.{ .{ .rows = 1, .n = 128, .k = 128 }, .{ .rows = 17, .n = 1024, .k = 1024 } },
            .unfold_2x2 => &.{ .{ .rows = 4, .n = 128, .k = 128 }, .{ .rows = 16, .n = 256, .k = 256 } },
            .amax_pool, .ctrl_amax_hide_nan => &.{ .{ .rows = 1, .n = 128, .k = 1 }, .{ .rows = 33, .n = 1024, .k = 33 } },
        };
        const inplace = switch (p.op) {
            .rope_1d, .rope_2d, .rope_3d, .gelu_exact, .ctrl_gelu_bad_const => true,
            else => false,
        };
        return .{
            .ctx = p,
            .vt = &vt,
            .control = p.op.controlGate(),
            .spec = .{
                .name = p.op.displayName(),
                .accum = if (norm) .f32 else .none,
                .depth = if (norm) depthK else depthOne,
                .ops = if (norm) 4 else 2,
                .mids = if (norm or p.op == .unfold_2x2 or p.op == .amax_pool or p.op == .ctrl_amax_hide_nan) 0 else 1,
                .out = .bf16,
                .in_place = inplace,
                .served = served,
                .sums = .{ .f16 = if (norm) 10 else 0, .bf16 = 0, .exact = false, .why = "bf16 output masks bf16 variance range; fp16 overflows" },
            },
        };
    }

    const vt = g.hooks(OpProbe);

    pub fn count(p: *OpProbe) usize {
        return switch (p.op) {
            .unfold_2x2 => (p.shape.rows / 4) * (4 * p.shape.n),
            .amax_pool, .ctrl_amax_hide_nan => p.shape.n,
            else => p.shape.rows * p.shape.n,
        };
    }

    pub fn prepare(p: *OpProbe, s: c.Shape, fill: g.Fill, seed: u64) !bool {
        p.drop();
        p.shape = s;
        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();
        const n_in = s.rows * s.n;
        p.x = try p.a.alloc(u16, n_in);
        fillRandBf(p.x, rng, 2.0);
        if (fill == .stress and (p.op == .rms_norm or p.op == .layer_norm or p.op == .ctrl_rms_bad_div)) {
            for (p.x) |*v| v.* = c.toBf16(400.0);
        }
        if (fill == .nonfinite) {
            // Place a NaN in row 1 when possible so reductions over rows must check all rows, not just row 0.
            if (p.op == .amax_pool or p.op == .ctrl_amax_hide_nan) {
                p.x[0] = c.toBf16(1.0);
                p.x[s.n] = c.toBf16(std.math.nan(f32));
                if (s.n > 1) p.x[s.n + 1] = c.toBf16(std.math.inf(f32));
            } else {
                p.x[0] = c.toBf16(std.math.nan(f32));
                if (p.x.len > 3) p.x[1] = c.toBf16(std.math.inf(f32));
                if (p.x.len > 4) p.x[p.x.len - 1] = c.toBf16(-std.math.inf(f32));
            }
        }
        if (p.op == .rms_norm or p.op == .layer_norm or p.op == .ctrl_rms_bad_div) {
            p.w = try p.a.alloc(u16, s.n);
            p.b = try p.a.alloc(u16, s.n);
            fillRandBf(p.w, rng, 1.5);
            fillRandBf(p.b, rng, 0.5);
            p.arg0 = try p.rig.input(std.mem.sliceAsBytes(p.x));
            p.arg1 = try p.rig.input(std.mem.sliceAsBytes(p.w));
            p.arg2 = try p.rig.input(std.mem.sliceAsBytes(p.b));
            p.out = try p.rig.output(p.count() * 2);
        } else if (p.op == .swiglu) {
            p.w = try p.a.alloc(u16, n_in);
            fillRandBf(p.w, rng, 2.0);
            p.arg0 = try p.rig.input(std.mem.sliceAsBytes(p.x));
            p.arg1 = try p.rig.input(std.mem.sliceAsBytes(p.w));
            p.out = try p.rig.output(p.count() * 2);
        } else if (p.op == .unfold_2x2 or p.op == .amax_pool or p.op == .ctrl_amax_hide_nan) {
            p.arg0 = try p.rig.input(std.mem.sliceAsBytes(p.x));
            p.out = try p.rig.output(p.count() * 2);
        } else {
            p.out = try p.rig.output(p.count() * 2);
            @memcpy(p.rig.bytes(p.out, p.count() * 2), std.mem.sliceAsBytes(p.x));
        }
        p.gw = if (s.rows == 16) 4 else 6;
        p.mh = 2;
        p.mw = 2;
        return true;
    }

    pub fn run(p: *OpProbe) !void {
        switch (p.op) {
            .rope_1d, .rope_2d, .rope_3d, .gelu_exact, .ctrl_gelu_bad_const => {
                @memcpy(p.rig.bytes(p.out, p.count() * 2), std.mem.sliceAsBytes(p.x));
            },
            else => {},
        }
        const pass = p.rig.begin();
        const e = pass.e;
        e.setPipeline(p.pipe);
        const rows: u32 = @intCast(p.shape.rows);
        const width: u32 = @intCast(p.shape.n);
        switch (p.op) {
            .rms_norm, .ctrl_rms_bad_div => {
                const args: RmsArgs = .{ .width = width, .eps = 1e-5 };
                e.setBuffer(p.arg0.buf, p.arg0.off, 0);
                e.setBuffer(p.arg1.buf, p.arg1.off, 1);
                e.setBuffer(p.out.buf, p.out.off, 2);
                e.setBytes(std.mem.asBytes(&args), 3);
                e.dispatchGroups(mtl.Size.of(rows, 1, 1), mtl.Size.of(256, 1, 1));
            },
            .layer_norm => {
                const args: RmsArgs = .{ .width = width, .eps = 1e-5 };
                e.setBuffer(p.arg0.buf, p.arg0.off, 0);
                e.setBuffer(p.arg1.buf, p.arg1.off, 1);
                e.setBuffer(p.arg2.buf, p.arg2.off, 2);
                e.setBuffer(p.out.buf, p.out.off, 3);
                e.setBytes(std.mem.asBytes(&args), 4);
                e.dispatchGroups(mtl.Size.of(rows, 1, 1), mtl.Size.of(256, 1, 1));
            },
            .rope_1d => {
                const args: Rope1dArgs = .{ .rows = rows, .heads = mc.text_heads, .head_dim = mc.head_dim, .row_offset = 0, .theta = 1_000_000.0 };
                e.setBuffer(p.out.buf, p.out.off, 0);
                e.setBytes(std.mem.asBytes(&args), 1);
                e.dispatchThreads(mtl.Size.of(mc.head_dim / 2, mc.text_heads, rows), mtl.Size.of(64, 4, 1));
            },
            .rope_2d => {
                const args: Rope2dArgs = .{ .rows = rows, .frame_rows = rows, .gw = p.gw, .heads = mc.vision_heads, .head_dim = mc.head_dim, .theta = 10_000.0 };
                e.setBuffer(p.out.buf, p.out.off, 0);
                e.setBytes(std.mem.asBytes(&args), 1);
                e.dispatchThreads(mtl.Size.of(mc.head_dim / 2, mc.vision_heads, rows), mtl.Size.of(64, 4, 1));
            },
            .rope_3d => {
                const args: Rope3dArgs = .{ .rows = rows, .mh = p.mh, .mw = p.mw, .heads = mc.vision_heads, .head_dim = mc.head_dim, .theta = 10_000.0 };
                e.setBuffer(p.out.buf, p.out.off, 0);
                e.setBytes(std.mem.asBytes(&args), 1);
                e.dispatchThreads(mtl.Size.of(mc.head_dim / 2, mc.vision_heads, rows), mtl.Size.of(64, 4, 1));
            },
            .swiglu => {
                const cnt: u32 = @intCast(p.count());
                e.setBuffer(p.arg0.buf, p.arg0.off, 0);
                e.setBuffer(p.arg1.buf, p.arg1.off, 1);
                e.setBuffer(p.out.buf, p.out.off, 2);
                e.setBytes(std.mem.asBytes(&cnt), 3);
                e.dispatchThreads(mtl.Size.of(cnt, 1, 1), mtl.Size.of(256, 1, 1));
            },
            .gelu_exact, .ctrl_gelu_bad_const => {
                const cnt: u32 = @intCast(p.count());
                e.setBuffer(p.out.buf, p.out.off, 0);
                e.setBytes(std.mem.asBytes(&cnt), 1);
                e.dispatchThreads(mtl.Size.of(cnt, 1, 1), mtl.Size.of(256, 1, 1));
            },
            .unfold_2x2 => {
                const mh: u32 = @intCast(if (p.shape.rows == 4) @as(usize, 1) else 2);
                const mw: u32 = @intCast(if (p.shape.rows == 4) @as(usize, 1) else 2);
                const args: UnfoldArgs = .{ .frames = 1, .mh = mh, .mw = mw, .dim = width };
                e.setBuffer(p.arg0.buf, p.arg0.off, 0);
                e.setBuffer(p.out.buf, p.out.off, 1);
                e.setBytes(std.mem.asBytes(&args), 2);
                e.dispatchThreads(mtl.Size.of(4 * width, mh * mw, 1), mtl.Size.of(64, 4, 1));
            },
            .amax_pool, .ctrl_amax_hide_nan => {
                const args: AmaxArgs = .{ .rows = rows, .dim = width };
                e.setBuffer(p.arg0.buf, p.arg0.off, 0);
                e.setBuffer(p.out.buf, p.out.off, 1);
                e.setBytes(std.mem.asBytes(&args), 2);
                e.dispatchThreads(mtl.Size.of(width, 1, 1), mtl.Size.of(128, 1, 1));
            },
        }
        try p.rig.finish(pass);
    }

    pub fn reference(p: *OpProbe, want: []f64, mag: []f64) !void {
        return switch (p.op) {
            .rms_norm, .layer_norm, .ctrl_rms_bad_div => p.evalNorm(.f32, .sequential, want, mag),
            else => p.evalOther(want, mag),
        };
    }

    pub fn simulate(p: *OpProbe, acc: c.Accum, order: rows_ref.Order, got: []f64) !void {
        const scratch_mag = try p.a.alloc(f64, got.len);
        defer p.a.free(scratch_mag);
        return p.evalNorm(acc, order, got, scratch_mag);
    }

    fn evalNorm(p: *OpProbe, acc: c.Accum, order: rows_ref.Order, want: []f64, mag: []f64) !void {
        const w = p.shape.n;
        const terms = try p.a.alloc(f64, w);
        defer p.a.free(terms);
        for (0..p.shape.rows) |r| {
            const row = p.x[r * w ..][0..w];
            var mean: f64 = 0;
            if (p.op == .layer_norm) {
                for (row, terms) |v, *t| t.* = c.fromBf16(v);
                mean = rows_ref.sumIn(acc, order, terms) / @as(f64, @floatFromInt(w));
            }
            for (row, terms) |v, *t| {
                const d = c.fromBf16(v) - mean;
                t.* = d * d;
            }
            const ss = rows_ref.sumIn(acc, order, terms);
            const inv = 1.0 / @sqrt(ss / @as(f64, @floatFromInt(w)) + 1e-5);
            for (row, 0..) |v, col| {
                const xv = c.fromBf16(v);
                if (p.op == .layer_norm) {
                    const scaled = (xv - mean) * inv * c.fromBf16(p.w[col]);
                    const out_v = scaled + c.fromBf16(p.b[col]);
                    want[r * w + col] = out_v;
                    mag[r * w + col] = @abs(xv * inv * c.fromBf16(p.w[col])) + @abs(mean * inv * c.fromBf16(p.w[col])) + @abs(c.fromBf16(p.b[col]));
                } else {
                    const out_v = bf(xv * inv) * c.fromBf16(p.w[col]);
                    want[r * w + col] = bf(out_v);
                    mag[r * w + col] = @abs(out_v);
                }
            }
        }
    }

    fn evalOther(p: *OpProbe, want: []f64, mag: []f64) void {
        const rows = p.shape.rows;
        const w = p.shape.n;
        switch (p.op) {
            .swiglu => for (p.x, p.w, 0..) |gv, uv, i| {
                const gf = c.fromBf16(gv);
                const sig = 1.0 / (1.0 + @exp(-gf));
                const silu = bf(gf * sig);
                const out_v = silu * c.fromBf16(uv);
                want[i] = bf(out_v);
                mag[i] = @abs(out_v);
            },
            .gelu_exact, .ctrl_gelu_bad_const => for (p.x, 0..) |xv, i| {
                const x = c.fromBf16(xv);
                const out_v = 0.5 * x * (1.0 + mcErfRef(x * std.math.sqrt1_2));
                want[i] = bf(out_v);
                mag[i] = @abs(out_v);
            },
            .unfold_2x2 => {
                const mh: usize = if (rows == 4) 1 else 2;
                const mw: usize = if (rows == 4) 1 else 2;
                const gw_u = 2 * mw;
                for (0..mh * mw) |m| {
                    const mr = m / mw;
                    const mc_col = m % mw;
                    for (0..w * 4) |col| {
                        const d = col >> 2;
                        const sub = col & 3;
                        const kh = sub >> 1;
                        const kw = sub & 1;
                        const src_r = (2 * mr + kh) * gw_u + (2 * mc_col + kw);
                        const v = c.fromBf16(p.x[src_r * w + d]);
                        want[m * (4 * w) + col] = v;
                        mag[m * (4 * w) + col] = @abs(v);
                    }
                }
            },
            .amax_pool, .ctrl_amax_hide_nan => for (0..w) |col| {
                var best = c.fromBf16(p.x[col]);
                for (1..rows) |r| {
                    const v = c.fromBf16(p.x[r * w + col]);
                    if (std.math.isNan(v) or v > best) best = v;
                }
                want[col] = bf(best);
                mag[col] = @abs(best);
            },
            .rope_1d, .rope_2d, .rope_3d => {
                const heads: usize = if (p.op == .rope_1d) mc.text_heads else mc.vision_heads;
                const dh: usize = mc.head_dim;
                const half = dh / 2;
                for (0..rows) |row| {
                    for (0..heads) |h| {
                        for (0..half) |pair| {
                            const angle: f64 = switch (p.op) {
                                .rope_1d => @as(f64, @floatFromInt(row)) * std.math.pow(f64, 1_000_000.0, -@as(f64, @floatFromInt(2 * pair)) / @as(f64, @floatFromInt(dh))),
                                .rope_2d => blk: {
                                    const qh = half / 2;
                                    const pos = if (pair < qh) row / p.gw else row % p.gw;
                                    const fi = if (pair < qh) 2 * pair else 2 * (pair - qh) + 1;
                                    break :blk @as(f64, @floatFromInt(pos)) * std.math.pow(f64, 10_000.0, -@as(f64, @floatFromInt(2 * fi)) / @as(f64, @floatFromInt(dh)));
                                },
                                .rope_3d => blk: {
                                    const nh = half / 3;
                                    const nw = half / 3;
                                    const nt = half - nh - nw;
                                    const area = p.mh * p.mw;
                                    const frame = row / area;
                                    const patch = row % area;
                                    var pos: usize = patch % p.mw;
                                    var fi: usize = pair - nt - nh;
                                    var nf: usize = nw;
                                    if (pair < nt) {
                                        pos = frame;
                                        fi = pair;
                                        nf = nt;
                                    } else if (pair < nt + nh) {
                                        pos = patch / p.mw;
                                        fi = pair - nt;
                                        nf = nh;
                                    }
                                    break :blk @as(f64, @floatFromInt(pos)) * std.math.pow(f64, 10_000.0, -@as(f64, @floatFromInt(fi)) / @as(f64, @floatFromInt(@max(nf, 1))));
                                },
                                else => unreachable,
                            };
                            const cos_v = if (p.op == .rope_3d) bf(@cos(angle)) else @cos(angle);
                            const sin_v = if (p.op == .rope_3d) bf(@sin(angle)) else @sin(angle);
                            const idx0 = (row * heads + h) * dh + (if (p.op == .rope_3d) pair else 2 * pair);
                            const idx1 = if (p.op == .rope_3d) idx0 + half else idx0 + 1;
                            const x0 = c.fromBf16(p.x[idx0]);
                            const x1 = c.fromBf16(p.x[idx1]);
                            want[idx0] = bf(x0 * cos_v - x1 * sin_v);
                            want[idx1] = bf(x0 * sin_v + x1 * cos_v);
                            mag[idx0] = @abs(want[idx0]);
                            mag[idx1] = @abs(want[idx1]);
                        }
                    }
                }
            },
            else => unreachable,
        }
    }
};

const nax_probes = @import("metal_mistral_contrastive_nax.zig");
const GemmProbe = nax_probes.GemmProbe;
const AttnProbe = nax_probes.AttnProbe;
const replaceOnce = nax_probes.replaceOnce;

fn wanted(only: ?[]const u8, name: []const u8) bool {
    const s = only orelse return true;
    return std.mem.indexOf(u8, name, s) != null;
}

pub const Suite = struct {
    a: std.mem.Allocator,
    ops: std.ArrayList(*OpProbe) = .empty,
    gemms: std.ArrayList(*GemmProbe) = .empty,
    attns: std.ArrayList(*AttnProbe) = .empty,

    pub fn create(a: std.mem.Allocator, device: mtl.Device, queue: mtl.Queue, tensor: bool, kernels: *std.ArrayList(g.Kernel), only: ?[]const u8) !Suite {
        var s: Suite = .{ .a = a };
        errdefer s.destroy();
        for (std.enums.values(OpKind)) |op| {
            if (!wanted(only, op.displayName())) continue;
            const p = try a.create(OpProbe);
            errdefer a.destroy(p);
            p.* = try OpProbe.init(a, device, queue, op);
            errdefer p.deinit();
            try contract.register(a, &s.ops, &kernels, p, p.kernel());
        }
        for (std.enums.values(GemmProbe.Kind)) |kind| {
            if (kind == .nax and !tensor) continue;
            if (!wanted(only, kind.label())) continue;
            const p = try a.create(GemmProbe);
            errdefer a.destroy(p);
            p.* = try GemmProbe.init(a, device, queue, kind);
            errdefer p.deinit();
            try contract.register(a, &s.gemms, &kernels, p, p.kernel());
        }
        if (tensor) {
            const attn_specs = [_]struct { causal: bool, ctrl: bool, label: []const u8 }{
                .{ .causal = true, .ctrl = false, .label = "mistral_contrastive attn mc_attn_causal" },
                .{ .causal = false, .ctrl = false, .label = "mistral_contrastive attn mc_attn_bidir" },
                .{ .causal = false, .ctrl = true, .label = "control: mistral_contrastive bidir masked as causal" },
            };
            for (attn_specs) |sp| {
                if (!wanted(only, sp.label)) continue;
                const p = try a.create(AttnProbe);
                errdefer a.destroy(p);
                p.* = try AttnProbe.init(a, device, queue, sp.causal, sp.ctrl);
                errdefer p.deinit();
                try contract.register(a, &s.attns, &kernels, p, p.kernel());
            }
        }
        return s;
    }

    pub fn destroy(s: *Suite) void {
        for (s.ops.items) |p| {
            p.deinit();
            s.a.destroy(p);
        }
        for (s.gemms.items) |p| {
            p.deinit();
            s.a.destroy(p);
        }
        for (s.attns.items) |p| {
            p.deinit();
            s.a.destroy(p);
        }
        s.ops.deinit(s.a);
        s.gemms.deinit(s.a);
        s.attns.deinit(s.a);
    }
};

pub fn limits(a: std.mem.Allocator, device: mtl.Device, only: ?[]const u8) !usize {
    var problems: usize = 0;
    for (mc.ops_names) |sym| {
        var name_buf: [80]u8 = undefined;
        const label = try std.fmt.bufPrint(&name_buf, "mistral_contrastive ops {s}", .{sym});
        if (!wanted(only, label)) continue;
        problems += try @import("metal_limits.zig").onThisGpu(a, device, .{ .decl = .{ .name = label, .threads = 256, .tg_memory = 64, .offline = false }, .function = sym, .here = mc.opsSource(), .pre_m5 = "" }, false);
    }
    if (mc.available(device) and wanted(only, "mistral_contrastive gemm mc_gemm_bf16")) {
        const src = try mc.gemmSource(device, a);
        defer a.free(src);
        problems += try @import("metal_limits.zig").onThisGpu(a, device, .{ .decl = .{ .name = "mistral_contrastive gemm mc_gemm_bf16", .threads = 256, .tg_memory = 0, .offline = false }, .function = mc.gemm_name, .here = src, .pre_m5 = "" }, false);
    }
    if (mc.available(device)) for ([_]bool{ true, false }) |causal| {
        const label = if (causal) "mistral_contrastive attn mc_attn_causal" else "mistral_contrastive attn mc_attn_bidir";
        if (!wanted(only, label)) continue;
        const src = try mc.attnSource(device, a, causal);
        defer a.free(src);
        problems += try @import("metal_limits.zig").onThisGpu(a, device, .{ .decl = .{ .name = label, .threads = 256, .tg_memory = 20000, .offline = false }, .function = if (causal) mc.attn_causal_name else mc.attn_bidir_name, .here = src, .pre_m5 = "" }, false);
    };
    return problems;
}
