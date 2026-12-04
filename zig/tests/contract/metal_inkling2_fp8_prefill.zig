//! Pre-dequantized tiled 128x128 8-SG NAX prefill Block-FP8 GEMM & proj6 contract probe (0-ULP FP32 exact).
const std = @import("std");
const mtl = @import("metal");
const contract = @import("contract");
const c = contract.spec;
const g = contract.gates;
const src = @import("inkling2_exl3_metal");
const rig_ = @import("rig.zig");
const fp8 = @import("tensorfold").quant.fp8;

const base_name = "metal inkling2_exl3 fp8_nax tf_ink2_fp8_tl128_nax";

pub const Mutation = enum {
    none,
    scale_drift,

    pub fn name(m: Mutation) []const u8 {
        return switch (m) {
            .none => base_name,
            .scale_drift => "control: metal inkling2_exl3 fp8_nax tf_ink2_fp8_tl128_nax scale drift",
        };
    }

    pub fn gate(m: Mutation) ?g.Gate {
        return if (m == .none) null else .shapes;
    }

    pub fn apply(a: std.mem.Allocator, m: Mutation) ![]u8 {
        const text = src.fp8_matmul_nax;
        if (m == .none) return a.dupe(u8, text);
        const from = "    op.run(ak, bk, part);\n    const float sc = ink_fp8_scale(S, scale_dtype, rb128 * kb + cb);";
        const to = "    op.run(ak, bk, part);\n    const float sc = ink_fp8_scale(S, scale_dtype, rb128 * kb + cb) * 1.01f;";
        if (std.mem.count(u8, text, from) != 1) return error.ControlEditCount;
        return std.mem.replaceOwned(u8, a, text, from, to);
    }
};

fn depth(s: c.Shape) usize {
    return s.k;
}

const DeqArgs = extern struct { n: u32, k: u32, kb: u32 };
const DeqProj5Args = extern struct { k: u32, kb: u32, tq: u32, tk: u32, tv: u32, tr: u32, tg_n: u32 };
const Fp8Args = extern struct { rows: u32, n: u32, k: u32, kb: u32, row_block: u32, scale_dtype: u32, x_stride: u32, y_stride: u32 };
const Proj6Args = extern struct { rows: u32, k: u32, kb: u32, nq: u32, nk: u32, nv: u32, nr: u32, ng: u32, ns: u32, rb_q: u32, rb_k: u32, rb_v: u32, rb_r: u32, rb_g: u32, dt_q: u32, dt_k: u32, dt_v: u32, dt_r: u32, dt_g: u32, pad: u32 = 0 };

const shapes = [_]c.Shape{
    .{ .rows = 256, .n = 128, .k = 2304 },
    .{ .rows = 300, .n = 128, .k = 2304 },
    .{ .rows = 256, .n = 256, .k = 1024 },
    .{ .rows = 261, .n = 256, .k = 1280 },
};

pub fn spec(m: Mutation) c.Spec {
    return .{
        .name = m.name(),
        .accum = .f32,
        .depth = depth,
        .out = .bf16,
        .nan = .{ .stated = "non-finite inputs propagate NaN/Inf identically across tiled 128x128 prefill and baseline NAX" },
        .tiles = .{ .{ .size = 128 }, .{ .size = 128, .min = 128, .step = 128 }, .{ .size = 128, .min = 128, .step = 128 } },
        .served = &shapes,
        .sums = .{ .f16 = 0, .bf16 = 0, .why = "pre-dequantized ALU E4M3FN->BF16 tiles with 8-SG FP32 NAX MMA and exact scale fold; 0-ULP vs gemm_nax and proj6_nax" },
    };
}

pub const Probe = struct {
    a: std.mem.Allocator,
    rig: rig_.Rig,
    lib: mtl.Library,
    deq: mtl.Pipeline,
    deq_proj5: mtl.Pipeline,
    gemm_tl128: mtl.Pipeline,
    proj6_tl128: mtl.Pipeline,
    ref_gemm: mtl.Pipeline,
    ref_proj6: mtl.Pipeline,
    mutation: Mutation,
    shape: c.Shape = undefined,
    fill: g.Fill = .random,
    x: []u16 = &.{},
    w: []u8 = &.{},
    s: []f32 = &.{},
    refs: [4]rig_.Ref = undefined,
    w_bf16: rig_.Ref = undefined,
    ref_gemm_out: rig_.Ref = undefined,
    aux_w: [4]rig_.Ref = undefined,
    aux_s: [4]rig_.Ref = undefined,
    sink_w: rig_.Ref = undefined,
    tl_yq: rig_.Ref = undefined,
    tl_aux_y: [4]rig_.Ref = undefined,
    tl_ys: rig_.Ref = undefined,
    ref_yq: rig_.Ref = undefined,
    ref_aux_y: [4]rig_.Ref = undefined,
    ref_ys: rig_.Ref = undefined,

    pub fn init(a: std.mem.Allocator, device: mtl.Device, queue: mtl.Queue, mutation: Mutation) !Probe {
        const text = try Mutation.apply(a, mutation);
        defer a.free(text);
        var lib = try mtl.Library.fromSource(device, text, mtl.CompileOptions.mlx());
        errdefer lib.deinit();
        const deq = try mtl.Pipeline.init(device, lib, "tf_ink2_fp8_deq_tl128_nax", false);
        errdefer deq.deinit();
        const deq_proj5 = try mtl.Pipeline.init(device, lib, "tf_ink2_fp8_deq_proj5_tl128_nax", false);
        errdefer deq_proj5.deinit();
        const gemm_tl128 = try mtl.Pipeline.init(device, lib, "tf_ink2_fp8_gemm_tl128_nax", false);
        errdefer gemm_tl128.deinit();
        const proj6_tl128 = try mtl.Pipeline.init(device, lib, "tf_ink2_fp8_proj6_tl128_nax", false);
        errdefer proj6_tl128.deinit();
        const ref_gemm = try mtl.Pipeline.init(device, lib, "tf_ink2_fp8_gemm_nax_pf64", false);
        errdefer ref_gemm.deinit();
        const ref_proj6 = try mtl.Pipeline.init(device, lib, "tf_ink2_fp8_proj6_nax_pf64", false);
        errdefer ref_proj6.deinit();
        return .{
            .a = a,
            .rig = .{ .a = a, .device = device, .queue = queue },
            .lib = lib,
            .deq = deq,
            .deq_proj5 = deq_proj5,
            .gemm_tl128 = gemm_tl128,
            .proj6_tl128 = proj6_tl128,
            .ref_gemm = ref_gemm,
            .ref_proj6 = ref_proj6,
            .mutation = mutation,
        };
    }

    fn clear(p: *Probe) void {
        p.a.free(p.x);
        p.a.free(p.w);
        p.a.free(p.s);
        p.x = &.{};
        p.w = &.{};
        p.s = &.{};
        p.rig.reset();
    }

    pub fn deinit(p: *Probe) void {
        p.clear();
        p.ref_proj6.deinit();
        p.ref_gemm.deinit();
        p.proj6_tl128.deinit();
        p.gemm_tl128.deinit();
        p.deq_proj5.deinit();
        p.deq.deinit();
        p.lib.deinit();
        p.rig.deinit();
    }

    pub fn kernel(p: *Probe) g.Kernel {
        return .{ .spec = spec(p.mutation), .ctx = p, .vt = &vt, .control = p.mutation.gate() };
    }
    const vt = g.hooks(Probe);

    pub fn prepare(p: *Probe, shape: c.Shape, fill: g.Fill, seed: u64) !bool {
        if (shape.rows == 0 or shape.rows > 512 or shape.n == 0 or shape.n % 128 != 0 or shape.n > 256 or
            shape.k == 0 or shape.k % 128 != 0 or shape.k > 3072)
            return false;
        p.clear();
        p.shape = shape;
        p.fill = fill;
        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();
        const kb = shape.k / 128;
        const nt = shape.n / 128;
        p.x = try p.a.alloc(u16, shape.rows * shape.k);
        p.w = try p.a.alloc(u8, shape.n * shape.k);
        p.s = try p.a.alloc(f32, nt * kb);
        for (p.x) |*v| v.* = c.toBf16((rng.float(f32) * 2.0 - 1.0) * 0.25);
        for (p.w, 0..) |*byte, idx| {
            var code: u8 = if (idx < 254) @intCast(if (idx < 0x7F) idx else idx + 1) else rng.int(u8);
            if ((code & 0x7F) == 0x7F) code &= 0xFE;
            byte.* = code;
        }
        for (p.s) |*sv| sv.* = 0.02 + rng.float(f32) * 0.08;
        if (fill == .stress) {
            const h = shape.k / 2;
            const pos_w = [_]u8{ 0x38, 0x40, 0x44, 0x48 };
            for (0..shape.rows) |r| {
                for (0..h) |i| {
                    const v: f32 = @floatFromInt(1 + rng.uintLessThan(u32, 64));
                    const nudge: f32 = if (i < 8) 1.0 else 0.0;
                    p.x[r * shape.k + i] = c.toBf16(v);
                    p.x[r * shape.k + h + i] = c.toBf16(v + nudge);
                }
            }
            for (0..shape.n) |o| {
                for (0..h) |i| {
                    const code = pos_w[rng.uintLessThan(usize, pos_w.len)];
                    p.w[o * shape.k + i] = code;
                    p.w[o * shape.k + h + i] = code | 0x80;
                }
            }
            @memset(p.s, 1.0);
        } else if (fill == .nonfinite) {
            p.x[0] = c.toBf16(std.math.nan(f32));
            p.x[p.x.len / 2] = c.toBf16(std.math.inf(f32));
            p.x[p.x.len - 1] = c.toBf16(-std.math.inf(f32));
            p.w[0] = 0x7F;
            if (p.w.len > 1) p.w[1] = 0xFF;
        }
        p.refs[0] = try p.rig.input(std.mem.sliceAsBytes(p.x));
        p.refs[1] = try p.rig.input(p.w);
        p.refs[2] = try p.rig.input(std.mem.sliceAsBytes(p.s));
        p.refs[3] = try p.rig.output(p.count() * 2);
        // Reusable tiled BF16 scratch large enough for fused proj5 (tq + 4 tiles of 128 x k).
        p.w_bf16 = try p.rig.scratch((nt + 4) * 128 * shape.k * 2);
        p.ref_gemm_out = try p.rig.scratch(p.count() * 2);
        const aux_w_host = try p.a.alloc(u8, 128 * shape.k);
        defer p.a.free(aux_w_host);
        const aux_s_host = try p.a.alloc(f32, kb);
        defer p.a.free(aux_s_host);
        for (0..4) |bi| {
            for (aux_w_host) |*byte| {
                var code = rng.int(u8);
                if ((code & 0x7F) == 0x7F) code &= 0xFE;
                byte.* = code;
            }
            for (aux_s_host) |*sv| sv.* = 0.02 + rng.float(f32) * 0.08;
            p.aux_w[bi] = try p.rig.input(aux_w_host);
            p.aux_s[bi] = try p.rig.input(std.mem.sliceAsBytes(aux_s_host));
            p.tl_aux_y[bi] = try p.rig.scratch(shape.rows * 128 * 2);
            p.ref_aux_y[bi] = try p.rig.scratch(shape.rows * 128 * 2);
        }
        const sink_bf = try p.a.alloc(u16, 24 * shape.k);
        defer p.a.free(sink_bf);
        for (sink_bf) |*v| v.* = c.toBf16((rng.float(f32) * 2.0 - 1.0) * 0.25);
        p.sink_w = try p.rig.input(std.mem.sliceAsBytes(sink_bf));
        p.tl_yq = try p.rig.scratch(p.count() * 2);
        p.tl_ys = try p.rig.scratch(shape.rows * 24 * 2);
        p.ref_yq = try p.rig.scratch(p.count() * 2);
        p.ref_ys = try p.rig.scratch(shape.rows * 24 * 2);
        return true;
    }

    pub fn run(p: *Probe) !void {
        const rows: u32 = @intCast(p.shape.rows);
        const n: u32 = @intCast(p.shape.n);
        const k: u32 = @intCast(p.shape.k);
        const kb: u32 = k / 128;
        const nt: u32 = n / 128;
        const pass = p.rig.begin();
        const e = pass.e;

        // 1. Standalone deq + gemm_tl128 -> p.refs[3] (primary output checked by Gates 1-4).
        e.setPipeline(p.deq);
        e.setBuffer(p.refs[1].buf, p.refs[1].off, 0);
        e.setBuffer(p.w_bf16.buf, p.w_bf16.off, 1);
        e.setValue(DeqArgs{ .n = n, .k = k, .kb = kb }, 2);
        e.dispatchGroups(mtl.Size.of(kb, nt, 1), mtl.Size.of(256, 1, 1));
        e.barrier();
        e.setPipeline(p.gemm_tl128);
        e.setBuffer(p.refs[0].buf, p.refs[0].off, 0);
        e.setBuffer(p.w_bf16.buf, p.w_bf16.off, 1);
        e.setBuffer(p.refs[2].buf, p.refs[2].off, 2);
        e.setBuffer(p.refs[3].buf, p.refs[3].off, 3);
        e.setValue(Fp8Args{ .rows = rows, .n = n, .k = k, .kb = kb, .row_block = 128, .scale_dtype = 0, .x_stride = k, .y_stride = n }, 4);
        e.dispatchGroups(mtl.Size.of(nt, (rows + 127) / 128, 1), mtl.Size.of(256, 1, 1));
        e.barrier();

        // 2. Fused deq_proj5 + proj6_tl128 (all 5 FP8 projections + BF16 sink band).
        e.setPipeline(p.deq_proj5);
        const dw_bufs = [_]rig_.Ref{ p.refs[1], p.aux_w[0], p.aux_w[1], p.aux_w[2], p.aux_w[3], p.w_bf16 };
        for (dw_bufs, 0..) |b, i| e.setBuffer(b.buf, b.off, i);
        e.setValue(DeqProj5Args{ .k = k, .kb = kb, .tq = nt, .tk = 1, .tv = 1, .tr = 1, .tg_n = 1 }, 6);
        e.dispatchGroups(mtl.Size.of(kb, nt + 4, 1), mtl.Size.of(256, 1, 1));
        e.barrier();
        const p6_args = Proj6Args{ .rows = rows, .k = k, .kb = kb, .nq = n, .nk = 128, .nv = 128, .nr = 128, .ng = 128, .ns = 24, .rb_q = 128, .rb_k = 128, .rb_v = 128, .rb_r = 128, .rb_g = 128, .dt_q = 0, .dt_k = 0, .dt_v = 0, .dt_r = 0, .dt_g = 0 };
        e.setPipeline(p.proj6_tl128);
        const tl_bufs = [_]rig_.Ref{
            p.refs[0], p.refs[0],     p.refs[0],     p.w_bf16,      p.sink_w,
            p.refs[2], p.aux_s[0],    p.aux_s[1],    p.aux_s[2],    p.aux_s[3],
            p.tl_yq,   p.tl_aux_y[0], p.tl_aux_y[1], p.tl_aux_y[2], p.tl_aux_y[3],
            p.tl_ys,
        };
        for (tl_bufs, 0..) |b, i| e.setBuffer(b.buf, b.off, i);
        e.setValue(p6_args, 16);
        e.dispatchGroups(mtl.Size.of(nt + 5, (rows + 127) / 128, 1), mtl.Size.of(256, 1, 1));

        // 3. Baseline NAX references for 0-ULP byte-equality checks.
        e.setPipeline(p.ref_gemm);
        e.setBuffer(p.refs[0].buf, p.refs[0].off, 0);
        e.setBuffer(p.refs[1].buf, p.refs[1].off, 1);
        e.setBuffer(p.refs[2].buf, p.refs[2].off, 2);
        e.setBuffer(p.ref_gemm_out.buf, p.ref_gemm_out.off, 3);
        e.setValue(Fp8Args{ .rows = rows, .n = n, .k = k, .kb = kb, .row_block = 128, .scale_dtype = 0, .x_stride = k, .y_stride = n }, 4);
        e.dispatchGroups(mtl.Size.of(n / 64, (rows + 63) / 64, 1), mtl.Size.of(128, 1, 1));

        e.setPipeline(p.ref_proj6);
        const ref_bufs = [_]rig_.Ref{
            p.refs[0],      p.refs[0],      p.refs[0],
            p.refs[1],      p.aux_w[0],     p.aux_w[1],
            p.aux_w[2],     p.aux_w[3],     p.sink_w,
            p.refs[2],      p.aux_s[0],     p.aux_s[1],
            p.aux_s[2],     p.aux_s[3],     p.ref_yq,
            p.ref_aux_y[0], p.ref_aux_y[1], p.ref_aux_y[2],
            p.ref_aux_y[3], p.ref_ys,
        };
        for (ref_bufs, 0..) |b, i| e.setBuffer(b.buf, b.off, i);
        e.setValue(p6_args, 20);
        e.dispatchGroups(mtl.Size.of((n / 64) + 9, (rows + 63) / 64, 1), mtl.Size.of(128, 1, 1));
        try p.rig.finish(pass);
    }

    pub fn count(p: *const Probe) usize {
        return p.shape.rows * p.shape.n;
    }

    pub fn reference(p: *Probe, want: []f64, mag: []f64) !void {
        const kb = p.shape.k / 128;
        for (0..p.shape.rows) |r| {
            const xr = p.x[r * p.shape.k ..][0..p.shape.k];
            for (0..p.shape.n) |o| {
                const wr = p.w[o * p.shape.k ..][0..p.shape.k];
                const rb = o / 128;
                var sum: f64 = 0.0;
                var amag: f64 = 0.0;
                for (0..kb) |cb| {
                    const sc: f64 = p.s[rb * kb + cb];
                    const c0 = cb * 128;
                    for (0..128) |j| {
                        const xv: f64 = c.fromBf16(xr[c0 + j]);
                        const wv: f64 = fp8.e4m3(wr[c0 + j]) * sc;
                        const prod = xv * wv;
                        sum += prod;
                        amag += @abs(prod);
                    }
                }
                want[r * p.shape.n + o] = sum;
                mag[r * p.shape.n + o] = amag;
            }
        }
    }

    pub fn simulate(p: *Probe, acc: c.Accum, order: g.Order, out: []f64) !void {
        const kb = p.shape.k / 128;
        const term = try p.a.alloc(f64, p.shape.k);
        defer p.a.free(term);
        for (0..p.shape.rows) |r| {
            const xr = p.x[r * p.shape.k ..][0..p.shape.k];
            for (0..p.shape.n) |o| {
                const wr = p.w[o * p.shape.k ..][0..p.shape.k];
                const rb = o / 128;
                for (0..kb) |cb| {
                    const sc: f64 = p.s[rb * kb + cb];
                    const c0 = cb * 128;
                    for (0..128) |j| term[c0 + j] = c.fromBf16(xr[c0 + j]) * (fp8.e4m3(wr[c0 + j]) * sc);
                }
                out[r * p.shape.n + o] = contract.rows.sumIn(acc, order, term);
            }
        }
    }

    pub fn check(p: *Probe, _: g.Gate) !?[]const u8 {
        const got = try p.rig.outputBytes();
        const ref_g = p.rig.bytes(p.ref_gemm_out, p.count() * 2);
        if (!std.mem.eql(u8, got, ref_g))
            return "tf_ink2_fp8_gemm_tl128_nax output differs from tf_ink2_fp8_gemm_nax_pf64 (0-ULP broken)";
        const tl_q = p.rig.bytes(p.tl_yq, p.count() * 2);
        if (!std.mem.eql(u8, got, tl_q))
            return "tf_ink2_fp8_proj6_tl128_nax Q output differs from tf_ink2_fp8_gemm_tl128_nax (0-ULP broken)";
        const ref_q = p.rig.bytes(p.ref_yq, p.count() * 2);
        if (!std.mem.eql(u8, tl_q, ref_q))
            return "tf_ink2_fp8_proj6_tl128_nax Q output differs from tf_ink2_fp8_proj6_nax_pf64 (0-ULP broken)";
        for (0..4) |bi| {
            const tl_b = p.rig.bytes(p.tl_aux_y[bi], p.shape.rows * 128 * 2);
            const ref_b = p.rig.bytes(p.ref_aux_y[bi], p.shape.rows * 128 * 2);
            if (!std.mem.eql(u8, tl_b, ref_b))
                return "tf_ink2_fp8_proj6_tl128_nax K/V/R/G output differs from tf_ink2_fp8_proj6_nax_pf64 (0-ULP broken)";
        }
        const tl_s = p.rig.bytes(p.tl_ys, p.shape.rows * 24 * 2);
        const ref_s = p.rig.bytes(p.ref_ys, p.shape.rows * 24 * 2);
        if (!std.mem.eql(u8, tl_s, ref_s))
            return "tf_ink2_fp8_proj6_tl128_nax sink output differs from tf_ink2_fp8_proj6_nax_pf64 (0-ULP broken)";
        if (p.fill != .nonfinite) {
            const cnt = p.count();
            const want = try p.a.alloc(f64, cnt);
            defer p.a.free(want);
            const mag = try p.a.alloc(f64, cnt);
            defer p.a.free(mag);
            try p.reference(want, mag);
            const sp = spec(p.mutation);
            for (want, mag, 0..) |w, m, i| {
                const got_v = c.read(sp.out, got, i);
                const limit = c.bound(sp, p.shape, w, m);
                if (got_v != w and !(@abs(got_v - w) <= limit))
                    return "FP8 tl128 output exceeds strict FP32 accumulation bound against exact FP64 reference";
            }
        }
        return null;
    }
};

test "inkling2 fp8 contract: gates 1-4 and planted controls" {
    const fp8_suite = @import("metal_inkling2_fp8.zig");
    const a = std.testing.allocator;
    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    const device = mtl.Device.init() catch return error.SkipZigTest;
    defer device.deinit();
    const queue = try device.queue();
    defer queue.deinit();
    var kernels: std.ArrayList(g.Kernel) = .empty;
    defer kernels.deinit(a);
    var suite = fp8_suite.Suite{ .a = a, .device = device, .queue = queue, .kernels = &kernels };
    defer suite.deinit();
    try suite.collect(null);
    var t: g.Tally = .{};
    try g.runAll(a, kernels.items, 0x6b63, &t);
    const want: usize = if (device.tensorUnits()) 2 else 1;
    const want_caught: usize = if (device.tensorUnits()) 3 else 1;
    try std.testing.expectEqual(@as(usize, 0), t.failed);
    try std.testing.expectEqual(@as(usize, 0), t.missed);
    try std.testing.expectEqual(want, t.passed);
    try std.testing.expectEqual(want_caught, t.caught);
}
