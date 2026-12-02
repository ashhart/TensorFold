//! Mistral-Contrastive NAX GEMM and causal/bidirectional attention kernel contracts.
const std = @import("std");
const mtl = @import("metal");
const tf = @import("tensorfold");
const contract = @import("contract");
const rig_ = @import("rig.zig");

const c = contract.spec;
const g = contract.gates;
const rows_ref = contract.rows;
const mc = tf.mistral_contrastive.contracts;

fn depthK(s: c.Shape) usize {
    return s.k;
}
fn bf(v: f64) f64 {
    return c.fromBf16(c.toBf16(@floatCast(v)));
}
fn fillRandBf(dst: []u16, rng: std.Random, scale: f32) void {
    for (dst) |*v| v.* = c.toBf16((rng.float(f32) * 2 - 1) * scale);
}
pub fn replaceOnce(a: std.mem.Allocator, src: []const u8, needle: []const u8, repl: []const u8) ![]u8 {
    if (std.mem.count(u8, src, needle) != 1) return error.ControlEditMissing;
    return std.mem.replaceOwned(u8, a, src, needle, repl);
}

const MatvecArgs = extern struct { rows: u32, n: u32, k: u32, ldy: u32 };

pub const GemmProbe = struct {
    pub const Kind = enum {
        nax,
        mv_1,
        mv_2,
        mv_4,
        mv_8,
        mv_16,
        mv_32,

        pub fn label(k: Kind) []const u8 {
            return switch (k) {
                .nax => "mistral_contrastive gemm mc_gemm_bf16",
                .mv_1 => "mistral_contrastive ops mc_matvec_1",
                .mv_2 => "mistral_contrastive ops mc_matvec_2",
                .mv_4 => "mistral_contrastive ops mc_matvec_4",
                .mv_8 => "mistral_contrastive ops mc_matvec_8",
                .mv_16 => "mistral_contrastive ops mc_matvec_16",
                .mv_32 => "mistral_contrastive ops mc_matvec_32",
            };
        }

        pub fn fnName(k: Kind) [:0]const u8 {
            return switch (k) {
                .nax => mc.gemm_name,
                .mv_1 => "mc_matvec_1",
                .mv_2 => "mc_matvec_2",
                .mv_4 => "mc_matvec_4",
                .mv_8 => "mc_matvec_8",
                .mv_16 => "mc_matvec_16",
                .mv_32 => "mc_matvec_32",
            };
        }

        pub fn capRows(k: Kind) u32 {
            return switch (k) {
                .nax => 0,
                .mv_1 => 1,
                .mv_2 => 2,
                .mv_4 => 4,
                .mv_8 => 8,
                .mv_16 => 16,
                .mv_32 => 32,
            };
        }
    };

    a: std.mem.Allocator,
    rig: rig_.Rig,
    pipe: mtl.Pipeline,
    kind: Kind,
    served_buf: [2]c.Shape = undefined,
    shape: c.Shape = .{ .rows = 0, .n = 0, .k = 0 },
    A: []u16 = &.{},
    B: []u16 = &.{},
    ar: rig_.Ref = undefined,
    br: rig_.Ref = undefined,
    out: rig_.Ref = undefined,

    pub fn init(a: std.mem.Allocator, device: mtl.Device, queue: mtl.Queue, kind: Kind) !GemmProbe {
        const src = if (kind == .nax) try mc.gemmSource(device, a) else try a.dupe(u8, mc.opsSource());
        defer a.free(src);
        var opts = mtl.CompileOptions.mlx();
        if (kind != .nax) opts.math_functions = .precise;
        const lib = try mtl.Library.fromSource(device, src, opts);
        defer lib.deinit();
        const r = kind.capRows();
        const served_buf: [2]c.Shape = if (kind == .nax)
            .{ .{ .rows = 1, .n = 128, .k = 588 }, .{ .rows = 17, .n = 1024, .k = 1024 } }
        else if (r == 1)
            .{ .{ .rows = 1, .n = 32, .k = 512 }, .{ .rows = 1, .n = 64, .k = 512 } }
        else
            .{ .{ .rows = r - 1, .n = 32, .k = 512 }, .{ .rows = r, .n = 64, .k = 512 } };
        return .{ .a = a, .rig = .{ .a = a, .device = device, .queue = queue }, .pipe = try mtl.Pipeline.init(device, lib, kind.fnName(), false), .kind = kind, .served_buf = served_buf };
    }

    pub fn deinit(p: *GemmProbe) void {
        p.drop();
        p.rig.deinit();
        p.pipe.deinit();
    }

    fn drop(p: *GemmProbe) void {
        p.a.free(p.A);
        p.a.free(p.B);
        p.A = &.{};
        p.B = &.{};
        p.rig.reset();
    }

    pub fn kernel(p: *GemmProbe) g.Kernel {
        return .{
            .ctx = p,
            .vt = &vt,
            .spec = .{
                .name = p.kind.label(),
                .accum = .f32,
                .depth = depthK,
                .ops = 0,
                .mids = 0,
                .out = .bf16,
                .tiles = if (p.kind == .nax) .{ .{}, .{}, .{} } else .{ .{ .size = p.kind.capRows(), .step = 1, .min = 1 }, .{ .size = 8, .step = 1, .min = 1 }, .{ .size = 1024, .step = 256, .min = 256 } },
                .served = if (p.kind == .nax) &.{ .{ .rows = 1, .n = 128, .k = 588 }, .{ .rows = 17, .n = 1024, .k = 1024 }, .{ .rows = 33, .n = 256, .k = 588 } } else &p.served_buf,
                .sums = .{ .f16 = 50, .bf16 = 50, .exact = true, .why = "tensor-unit fp32 accumulation preserves cancellation" },
            },
        };
    }

    const vt = g.hooks(GemmProbe);

    pub fn count(p: *GemmProbe) usize {
        return p.shape.rows * p.shape.n;
    }

    pub fn prepare(p: *GemmProbe, s: c.Shape, fill: g.Fill, seed: u64) !bool {
        p.drop();
        p.shape = s;
        p.A = try p.a.alloc(u16, s.rows * s.k);
        p.B = try p.a.alloc(u16, s.n * s.k);
        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();
        fillRandBf(p.A, rng, 0.5);
        fillRandBf(p.B, rng, 0.5);
        if (fill == .stress) {
            @memset(p.A, c.toBf16(0));
            @memset(p.B, c.toBf16(1.0));
            for (0..s.rows) |r| {
                const row = p.A[r * s.k ..][0..s.k];
                const half_k = (s.k - 1) / 2;
                row[0] = c.toBf16(0.25);
                for (1..1 + half_k) |k| row[k] = c.toBf16(4096.0);
                for (1 + half_k..1 + 2 * half_k) |k| row[k] = c.toBf16(-4096.0);
            }
        }
        if (fill == .nonfinite) {
            p.A[0] = c.toBf16(std.math.nan(f32));
            if (p.A.len > s.k) p.A[s.k] = c.toBf16(std.math.inf(f32));
        }
        p.ar = try p.rig.input(std.mem.sliceAsBytes(p.A));
        p.br = try p.rig.input(std.mem.sliceAsBytes(p.B));
        p.out = try p.rig.output(p.count() * 2);
        return true;
    }

    pub fn run(p: *GemmProbe) !void {
        const pass = p.rig.begin();
        const e = pass.e;
        const m = p.shape.rows;
        const n = p.shape.n;
        const k = p.shape.k;
        e.setPipeline(p.pipe);
        e.setBuffer(p.ar.buf, p.ar.off, 0);
        e.setBuffer(p.br.buf, p.br.off, 1);
        e.setBuffer(p.out.buf, p.out.off, 3);
        if (p.kind == .nax) {
            const tn = (n + 127) / 128;
            const tm = (m + 63) / 64;
            var params: [16]i32 = @splat(0);
            const vals = [_]usize{ m, n, k, k, k, n, tn, tm, 0, k / 256, 0, 0, 0, 0, 0 };
            for (vals, 0..) |v, idx| params[idx] = @intCast(v);
            e.setBytes(std.mem.asBytes(&params), 2);
            e.dispatchGroups(mtl.Size.of(tn, tm, 1), mtl.Size.of(32, 4, 2));
        } else {
            const cap = p.kind.capRows();
            var at: usize = 0;
            while (at < m) : (at += cap) {
                const here: u32 = @intCast(@min(cap, m - at));
                e.setBuffer(p.ar.buf, p.ar.off + at * k * 2, 0);
                e.setBuffer(p.br.buf, p.br.off, 1);
                e.setBuffer(p.out.buf, p.out.off + at * n * 2, 3);
                const args: MatvecArgs = .{ .rows = here, .n = @intCast(n), .k = @intCast(k), .ldy = @intCast(n) };
                e.setBytes(std.mem.asBytes(&args), 2);
                e.dispatchGroups(mtl.Size.of((n + 7) / 8, 1, 1), mtl.Size.of(32, 8, 1));
            }
        }
        try p.rig.finish(pass);
    }

    pub fn reference(p: *GemmProbe, want: []f64, mag: []f64) !void {
        return p.eval(.f32, .sequential, want, mag);
    }

    pub fn simulate(p: *GemmProbe, acc: c.Accum, order: rows_ref.Order, got: []f64) !void {
        const dummy = try p.a.alloc(f64, got.len);
        defer p.a.free(dummy);
        return p.eval(acc, order, got, dummy);
    }

    fn eval(p: *GemmProbe, acc: c.Accum, order: rows_ref.Order, out_vals: []f64, mag: []f64) !void {
        const terms = try p.a.alloc(f64, p.shape.k);
        defer p.a.free(terms);
        for (0..p.shape.rows) |r| {
            for (0..p.shape.n) |col| {
                var sum_abs: f64 = 0;
                for (0..p.shape.k) |k| {
                    const t = c.fromBf16(p.A[r * p.shape.k + k]) * c.fromBf16(p.B[col * p.shape.k + k]);
                    terms[k] = t;
                    sum_abs += @abs(t);
                }
                const val = rows_ref.sumIn(acc, order, terms);
                out_vals[r * p.shape.n + col] = bf(val);
                mag[r * p.shape.n + col] = sum_abs;
            }
        }
    }
};

pub const AttnProbe = struct {
    a: std.mem.Allocator,
    rig: rig_.Rig,
    pipe: mtl.Pipeline,
    causal: bool,
    control: bool,
    heads: usize,
    shape: c.Shape = .{ .rows = 0, .n = 0, .k = 0 },
    Q: []u16 = &.{},
    K: []u16 = &.{},
    V: []u16 = &.{},
    qr: rig_.Ref = undefined,
    kr: rig_.Ref = undefined,
    vr: rig_.Ref = undefined,
    out: rig_.Ref = undefined,

    pub fn init(a: std.mem.Allocator, device: mtl.Device, queue: mtl.Queue, causal: bool, force_causal_control: bool) !AttnProbe {
        const base = try mc.attnSource(device, a, causal);
        defer a.free(base);
        const src = if (force_causal_control) try replaceOnce(a, base, "#define MC_CAUSAL 0", "#define MC_CAUSAL 1") else try a.dupe(u8, base);
        defer a.free(src);
        const lib = try mtl.Library.fromSource(device, src, mtl.CompileOptions.mlx());
        defer lib.deinit();
        const fn_name = if (causal) mc.attn_causal_name else mc.attn_bidir_name;
        return .{
            .a = a,
            .rig = .{ .a = a, .device = device, .queue = queue },
            .pipe = try mtl.Pipeline.init(device, lib, fn_name, false),
            .causal = causal,
            .control = force_causal_control,
            .heads = if (causal) mc.text_heads else mc.vision_heads,
        };
    }

    pub fn deinit(p: *AttnProbe) void {
        p.drop();
        p.rig.deinit();
        p.pipe.deinit();
    }

    fn drop(p: *AttnProbe) void {
        p.a.free(p.Q);
        p.a.free(p.K);
        p.a.free(p.V);
        p.Q = &.{};
        p.K = &.{};
        p.V = &.{};
        p.rig.reset();
    }

    pub fn kernel(p: *AttnProbe) g.Kernel {
        return .{
            .ctx = p,
            .vt = &vt,
            .control = if (p.control) .shapes else null,
            .spec = .{
                .name = if (p.control) "control: mistral_contrastive bidir masked as causal" else if (p.causal) "mistral_contrastive attn mc_attn_causal" else "mistral_contrastive attn mc_attn_bidir",
                .accum = .f32,
                .depth = depthK,
                .ops = 16,
                .mids = 2,
                .out = .bf16,
                .served = &.{ .{ .rows = 1, .n = 128, .k = 128 }, .{ .rows = 17, .n = 128, .k = 128 }, .{ .rows = 65, .n = 128, .k = 128 } },
                .sums = .{ .f16 = 0, .bf16 = 0, .exact = false, .why = "online softmax and fp32 MMA attention accumulators" },
            },
        };
    }

    const vt = g.hooks(AttnProbe);

    pub fn count(p: *AttnProbe) usize {
        return p.shape.rows * p.heads * mc.head_dim;
    }

    pub fn prepare(p: *AttnProbe, s: c.Shape, fill: g.Fill, seed: u64) !bool {
        p.drop();
        p.shape = s;
        const n = p.count();
        p.Q = try p.a.alloc(u16, n);
        p.K = try p.a.alloc(u16, n);
        p.V = try p.a.alloc(u16, n);
        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();
        fillRandBf(p.Q, rng, 0.5);
        fillRandBf(p.K, rng, 0.5);
        fillRandBf(p.V, rng, 0.5);
        if (fill == .stress and s.rows > 2) {
            @memset(p.V, c.toBf16(0));
            for (0..s.rows) |r| {
                for (0..p.heads) |h| {
                    p.V[(r * p.heads + h) * mc.head_dim] = c.toBf16(if (r == 0) 16384.0 else if (r == 1) -16384.0 else 0.5);
                }
            }
        }
        if (fill == .nonfinite) {
            p.Q[0] = c.toBf16(std.math.nan(f32));
        }
        p.qr = try p.rig.input(std.mem.sliceAsBytes(p.Q));
        p.kr = try p.rig.input(std.mem.sliceAsBytes(p.K));
        p.vr = try p.rig.input(std.mem.sliceAsBytes(p.V));
        p.out = try p.rig.output(n * 2);
        return true;
    }

    pub fn run(p: *AttnProbe) !void {
        const pass = p.rig.begin();
        const e = pass.e;
        const r_i: i32 = @intCast(p.shape.rows);
        e.setPipeline(p.pipe);
        e.setBuffer(p.qr.buf, p.qr.off, 0);
        e.setBuffer(p.kr.buf, p.kr.off, 1);
        e.setBuffer(p.vr.buf, p.vr.off, 2);
        e.setBuffer(p.out.buf, p.out.off, 3);
        e.setBytes(std.mem.asBytes(&r_i), 4);
        e.dispatchGroups(mtl.Size.of((p.shape.rows + 31) / 32, p.heads, 1), mtl.Size.of(32, 2, 1));
        try p.rig.finish(pass);
    }

    pub fn reference(p: *AttnProbe, want: []f64, mag: []f64) !void {
        return p.eval(.f32, .sequential, want, mag);
    }

    /// NAX matmul2d takes fp32 probabilities at relaxed precision: a bf16 ulp per weighted term more.
    pub fn bounds(_: *AttnProbe, want: []const f64, mag: []const f64, allow: []f64) !void {
        for (allow, want, mag) |*l, w, m| l.* += 0x1p-7 * m + 0x1p-8 * @abs(w);
    }

    pub fn simulate(p: *AttnProbe, acc: c.Accum, order: rows_ref.Order, got: []f64) !void {
        const dummy = try p.a.alloc(f64, got.len);
        defer p.a.free(dummy);
        return p.eval(acc, order, got, dummy);
    }

    fn eval(p: *AttnProbe, acc: c.Accum, order: rows_ref.Order, out_vals: []f64, mag: []f64) !void {
        const dh = mc.head_dim;
        const scale = 1.0 / @sqrt(@as(f64, @floatFromInt(dh)));
        const stride = p.heads * dh;
        const qk_terms = try p.a.alloc(f64, dh);
        defer p.a.free(qk_terms);
        const scores = try p.a.alloc(f64, p.shape.rows);
        defer p.a.free(scores);
        const pv_terms = try p.a.alloc(f64, p.shape.rows);
        defer p.a.free(pv_terms);
        for (0..p.shape.rows) |qi| {
            const kend = if (p.causal) qi + 1 else p.shape.rows;
            for (0..p.heads) |h| {
                var max_s: f64 = -std.math.inf(f64);
                var has_nan = false;
                for (0..kend) |ki| {
                    for (0..dh) |d| {
                        qk_terms[d] = c.fromBf16(p.Q[qi * stride + h * dh + d]) * c.fromBf16(p.K[ki * stride + h * dh + d]);
                    }
                    const s = rows_ref.sumIn(acc, order, qk_terms) * scale;
                    scores[ki] = s;
                    if (std.math.isNan(s)) has_nan = true else if (s > max_s) max_s = s;
                }
                var z: f64 = 0;
                for (0..kend) |ki| {
                    scores[ki] = if (has_nan) std.math.nan(f64) else @exp(scores[ki] - max_s);
                    z += scores[ki];
                }
                for (0..dh) |d| {
                    var sum_abs: f64 = 0;
                    for (0..kend) |ki| {
                        const prob = scores[ki] / z;
                        const t = prob * c.fromBf16(p.V[ki * stride + h * dh + d]);
                        pv_terms[ki] = t;
                        sum_abs += @abs(t);
                    }
                    const val = rows_ref.sumIn(acc, order, pv_terms[0..kend]);
                    out_vals[qi * stride + h * dh + d] = val;
                    mag[qi * stride + h * dh + d] = sum_abs + 0.05;
                }
            }
        }
    }
};
