//! Native exact 128x128 OCP E4M3FN Block-FP8 dense, fused proj6, wo_conv_partial & logits contract probe.
const std = @import("std");
const mtl = @import("metal");
const contract = @import("contract");
const c = contract.spec;
const g = contract.gates;
const src = @import("inkling2_exl3_metal");
const rig_ = @import("rig.zig");
const prefill_k = @import("metal_inkling2_fp8_prefill.zig");
const fp8 = @import("tensorfold").quant.fp8;

const base_name = "metal inkling2_exl3 fp8 tf_ink2_fp8_gemm";

pub const Mutation = enum {
    none,
    scale_drift,

    pub fn name(m: Mutation) []const u8 {
        return switch (m) {
            .none => base_name,
            .scale_drift => "control: metal inkling2_exl3 fp8 tf_ink2_fp8_gemm scale drift",
        };
    }

    pub fn gate(m: Mutation) ?g.Gate {
        return if (m == .none) null else .shapes;
    }

    pub fn apply(a: std.mem.Allocator, m: Mutation, use_nax: bool) ![]u8 {
        const text = if (use_nax) src.fp8_matmul_nax else src.fp8_matmul;
        if (m == .none) return a.dupe(u8, text);
        const from = "if (scale_dtype == 0u) return reinterpret_cast<const device float*>(s)[idx];";
        const to = "if (scale_dtype == 0u) return reinterpret_cast<const device float*>(s)[idx] * 1.01f;";
        if (std.mem.count(u8, text, from) != 1) return error.ControlEditCount;
        return std.mem.replaceOwned(u8, a, text, from, to);
    }
};

fn depth(s: c.Shape) usize {
    return s.k;
}

const Fp8Args = extern struct { rows: u32, n: u32, k: u32, kb: u32, row_block: u32, scale_dtype: u32, x_stride: u32, y_stride: u32 };
const LogitsArgs = extern struct { rows: u32, vocab: u32, k: u32, kb: u32, row_block: u32, scale_dtype: u32, part_stride: u32, flags: u32, softcap: f32, pad: u32 = 0 };
const Proj6Args = extern struct { rows: u32, k: u32, kb: u32, nq: u32, nk: u32, nv: u32, nr: u32, ng: u32, ns: u32, rb_q: u32, rb_k: u32, rb_v: u32, rb_r: u32, rb_g: u32, dt_q: u32, dt_k: u32, dt_v: u32, dt_r: u32, dt_g: u32, pad: u32 = 0 };
const ConvSeg = extern struct { hist0: u64, raw0: u64, staged0: u64, out0: u64, hist1: u64, raw1: u64, staged1: u64, out1: u64, rows: u32, commit: u32 };
const WoConvArgs = extern struct { raw_base: u64, rows: u32, n: u32, k: u32, kb: u32, row_block: u32, scale_dtype: u32, n_segs: u32, boundary: u32, is_tree: u32, pad: u32 = 0 };

const shapes = [_]c.Shape{
    .{ .rows = 1, .n = 32, .k = 2304 },
    .{ .rows = 7, .n = 38, .k = 2304 },
    .{ .rows = 16, .n = 128, .k = 2304 },
    .{ .rows = 25, .n = 64, .k = 2304 },
    .{ .rows = 37, .n = 64, .k = 3072 },
    .{ .rows = 65, .n = 38, .k = 2304 },
};

pub fn spec(m: Mutation) c.Spec {
    return .{
        .name = m.name(),
        .accum = .f32,
        .depth = depth,
        .out = .bf16,
        .nan = .{ .stated = "non-finite inputs propagate NaN/Inf identically across row tiles" },
        .tiles = .{ .{ .size = 32 }, .{ .size = 32 }, .{ .size = 128, .min = 128, .step = 128 } },
        .served = &shapes,
        .sums = .{ .f16 = 0, .bf16 = 0, .why = "exact E4M3FN->BF16 LUT with FP32 MMA and wave K-split 128-K scale fold; 0-ULP invariant across gemm/proj6/wo_conv/logits" },
    };
}

fn naxGemmIdx(rows: u32) usize {
    return if (rows <= 8) 0 else if (rows <= 16) 1 else if (rows <= 32) 2 else if (rows <= 64) 3 else 4;
}
fn naxGemmTile(rows: u32) u32 {
    return if (rows <= 8) 8 else if (rows <= 32) 16 else 64;
}
fn naxGemmCols(rows: u32) u32 {
    return if (rows > 64) 64 else 32;
}
fn naxGemmThr(rows: u32) usize {
    return if (rows <= 16) 192 else if (rows <= 32) 96 else 128;
}
fn naxWoThr(rows: u32) usize {
    return if (rows <= 32) 384 else 512;
}
fn naxLogitsIdx(rows: u32) usize {
    return if (rows <= 8) 0 else if (rows <= 16) 1 else if (rows <= 32) 2 else 3;
}
fn naxLogitsTile(rows: u32) u32 {
    return if (rows <= 8) 8 else if (rows <= 16) 16 else if (rows <= 32) 32 else 64;
}
fn naxLogitsCols(rows: u32) u32 {
    return if (rows > 32) 64 else 32;
}
fn naxLogitsThr(rows: u32) usize {
    return if (rows <= 16) 64 else if (rows <= 32) 32 else 128;
}

pub const Probe = struct {
    a: std.mem.Allocator,
    rig: rig_.Rig,
    use_nax: bool,
    lib: mtl.Library,
    gemm: [5]mtl.Pipeline,
    proj6: ?[5]mtl.Pipeline = null,
    wo_conv: ?[4]mtl.Pipeline = null,
    logits_pipes: [4]mtl.Pipeline,
    mutation: Mutation,
    shape: c.Shape = undefined,
    fill: g.Fill = .random,
    x: []u16 = &.{},
    w: []u8 = &.{},
    s: []f32 = &.{},
    conv_w_host: []u16 = &.{},
    hist_init: []u16 = &.{},
    p_in_host: []u16 = &.{},
    refs: [4]rig_.Ref = undefined,
    single_row_out: rig_.Ref = undefined,
    proj6_out: rig_.Ref = undefined,
    sink_w: rig_.Ref = undefined,
    sink_out: rig_.Ref = undefined,
    wo_hist: rig_.Ref = undefined,
    wo_staged: rig_.Ref = undefined,
    wo_segs: rig_.Ref = undefined,
    wo_conv_w: rig_.Ref = undefined,
    wo_p_in: rig_.Ref = undefined,
    wo_blocks: rig_.Ref = undefined,
    wo_partial: rig_.Ref = undefined,
    wo_tested: bool = false,
    logits_out: rig_.Ref = undefined,
    raw_out: rig_.Ref = undefined,
    part_v: rig_.Ref = undefined,
    part_i: rig_.Ref = undefined,

    pub fn init(a: std.mem.Allocator, device: mtl.Device, queue: mtl.Queue, mutation: Mutation) !Probe {
        const use_nax = device.tensorUnits();
        const text = try Mutation.apply(a, mutation, use_nax);
        defer a.free(text);
        var lib = try mtl.Library.fromSource(device, text, mtl.CompileOptions.mlx());
        errdefer lib.deinit();
        const g_names = if (use_nax)
            [_][:0]const u8{ "tf_ink2_fp8_gemm_nax_r8", "tf_ink2_fp8_gemm_nax_r16", "tf_ink2_fp8_gemm_nax_r32", "tf_ink2_fp8_gemm_nax_r64", "tf_ink2_fp8_gemm_nax_pf64" }
        else
            [_][:0]const u8{ "tf_ink2_fp8_gemm_m3_r8", "tf_ink2_fp8_gemm_m3_r32", "tf_ink2_fp8_gemm_m3_r32", "tf_ink2_fp8_gemm_m3_r32", "tf_ink2_fp8_gemm_m3_r32" };
        const l_names = if (use_nax)
            [_][:0]const u8{ "tf_ink2_fp8_logits_nax_r8", "tf_ink2_fp8_logits_nax_r16", "tf_ink2_fp8_logits_nax_r32", "tf_ink2_fp8_logits_nax_r64" }
        else
            [_][:0]const u8{ "tf_ink2_fp8_logits_m3", "tf_ink2_fp8_logits_m3", "tf_ink2_fp8_logits_m3", "tf_ink2_fp8_logits_m3" };
        var gemm: [5]mtl.Pipeline = undefined;
        var g_made: usize = 0;
        errdefer for (gemm[0..g_made]) |p_| p_.deinit();
        for (g_names, &gemm) |name, *pipe| {
            pipe.* = try mtl.Pipeline.init(device, lib, name, false);
            g_made += 1;
        }
        var proj6: ?[5]mtl.Pipeline = null;
        var p6_made: usize = 0;
        errdefer if (proj6) |arr| for (arr[0..p6_made]) |p_| p_.deinit();
        var wo_conv: ?[4]mtl.Pipeline = null;
        var wo_made: usize = 0;
        errdefer if (wo_conv) |arr| for (arr[0..wo_made]) |p_| p_.deinit();
        if (use_nax) {
            const p6_names = [_][:0]const u8{ "tf_ink2_fp8_proj6_nax_r8", "tf_ink2_fp8_proj6_nax_r16", "tf_ink2_fp8_proj6_nax_r32", "tf_ink2_fp8_proj6_nax_r64", "tf_ink2_fp8_proj6_nax_pf64" };
            var p6_arr: [5]mtl.Pipeline = undefined;
            errdefer if (proj6 == null) for (p6_arr[0..p6_made]) |p_| p_.deinit();
            for (p6_names, &p6_arr) |name, *pipe| {
                pipe.* = try mtl.Pipeline.init(device, lib, name, false);
                p6_made += 1;
            }
            proj6 = p6_arr;
            const wo_names = [_][:0]const u8{ "tf_ink2_fp8_wo_conv_partial_nax_r8", "tf_ink2_fp8_wo_conv_partial_nax_r16", "tf_ink2_fp8_wo_conv_partial_nax_r32", "tf_ink2_fp8_wo_conv_partial_nax_r64" };
            var wo_arr: [4]mtl.Pipeline = undefined;
            errdefer if (wo_conv == null) for (wo_arr[0..wo_made]) |p_| p_.deinit();
            for (wo_names, &wo_arr) |name, *pipe| {
                pipe.* = try mtl.Pipeline.init(device, lib, name, false);
                wo_made += 1;
            }
            wo_conv = wo_arr;
        }
        var logits_pipes: [4]mtl.Pipeline = undefined;
        var l_made: usize = 0;
        errdefer for (logits_pipes[0..l_made]) |p_| p_.deinit();
        for (l_names, &logits_pipes) |name, *pipe| {
            pipe.* = try mtl.Pipeline.init(device, lib, name, false);
            l_made += 1;
        }
        return .{ .a = a, .rig = .{ .a = a, .device = device, .queue = queue }, .use_nax = use_nax, .lib = lib, .gemm = gemm, .proj6 = proj6, .wo_conv = wo_conv, .logits_pipes = logits_pipes, .mutation = mutation };
    }

    fn clear(p: *Probe) void {
        p.a.free(p.x);
        p.a.free(p.w);
        p.a.free(p.s);
        p.a.free(p.conv_w_host);
        p.a.free(p.hist_init);
        p.a.free(p.p_in_host);
        p.x = &.{};
        p.w = &.{};
        p.s = &.{};
        p.conv_w_host = &.{};
        p.hist_init = &.{};
        p.p_in_host = &.{};
        p.wo_tested = false;
        p.rig.reset();
    }

    pub fn deinit(p: *Probe) void {
        p.clear();
        for (p.logits_pipes) |pipe| pipe.deinit();
        if (p.wo_conv) |arr| for (arr) |pipe| pipe.deinit();
        if (p.proj6) |arr| for (arr) |pipe| pipe.deinit();
        for (p.gemm) |pipe| pipe.deinit();
        p.lib.deinit();
        p.rig.deinit();
    }

    pub fn kernel(p: *Probe) g.Kernel {
        return .{ .spec = spec(p.mutation), .ctx = p, .vt = &vt, .control = p.mutation.gate() };
    }
    const vt = g.hooks(Probe);

    pub fn prepare(p: *Probe, shape: c.Shape, fill: g.Fill, seed: u64) !bool {
        if (shape.rows == 0 or shape.rows > 128 or shape.n == 0 or shape.n > 256 or shape.k == 0 or shape.k % 128 != 0 or shape.k > 4096)
            return false;
        p.clear();
        p.shape = shape;
        p.fill = fill;
        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();
        const kb = shape.k / 128;
        const nb = (shape.n + 127) / 128;
        p.x = try p.a.alloc(u16, shape.rows * shape.k);
        p.w = try p.a.alloc(u8, shape.n * shape.k);
        p.s = try p.a.alloc(f32, nb * kb);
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
        p.single_row_out = try p.rig.scratch(shape.n * 2);
        p.proj6_out = try p.rig.scratch(p.count() * 2);
        const sink_bf = try p.a.alloc(u16, 24 * shape.k);
        defer p.a.free(sink_bf);
        for (sink_bf) |*v| v.* = c.toBf16((rng.float(f32) * 2.0 - 1.0) * 0.25);
        p.sink_w = try p.rig.input(std.mem.sliceAsBytes(sink_bf));
        p.sink_out = try p.rig.scratch(shape.rows * 24 * 2);
        p.logits_out = try p.rig.scratch(p.count() * 4);
        p.raw_out = try p.rig.scratch(p.count() * 2);
        const groups = (shape.n + 31) / 32;
        p.part_v = try p.rig.scratch(shape.rows * groups * 4);
        p.part_i = try p.rig.scratch(shape.rows * groups * 4);
        // Prepare fused wo_conv_partial parity fixtures for NAX rows <= 64 (linear single-segment).
        if (p.wo_conv != null and shape.rows <= 64 and fill != .nonfinite) {
            p.wo_tested = true;
            p.conv_w_host = try p.a.alloc(u16, shape.n * 4);
            p.hist_init = try p.a.alloc(u16, 3 * shape.n);
            p.p_in_host = try p.a.alloc(u16, p.count());
            for (p.conv_w_host) |*v| v.* = c.toBf16((rng.float(f32) * 2.0 - 1.0) * 0.5);
            for (p.hist_init) |*v| v.* = c.toBf16((rng.float(f32) * 2.0 - 1.0) * 0.25);
            for (p.p_in_host) |*v| v.* = c.toBf16((rng.float(f32) * 2.0 - 1.0) * 0.25);
            p.wo_hist = try p.rig.scratch(3 * shape.n * 2);
            @memcpy(p.wo_hist.buf.contents()[p.wo_hist.off .. p.wo_hist.off + 3 * shape.n * 2], std.mem.sliceAsBytes(p.hist_init));
            p.wo_staged = try p.rig.scratch((3 + shape.rows) * shape.n * 2);
            p.wo_conv_w = try p.rig.input(std.mem.sliceAsBytes(p.conv_w_host));
            p.wo_p_in = try p.rig.input(std.mem.sliceAsBytes(p.p_in_host));
            p.wo_blocks = try p.rig.scratch(shape.rows * 4 * shape.n * 2);
            p.wo_partial = try p.rig.scratch(p.count() * 4);
            const seg = ConvSeg{
                .hist0 = p.wo_hist.buf.gpuAddress() + p.wo_hist.off,
                .raw0 = p.refs[3].buf.gpuAddress() + p.refs[3].off,
                .staged0 = p.wo_staged.buf.gpuAddress() + p.wo_staged.off,
                .out0 = 0,
                .hist1 = 0,
                .raw1 = 0,
                .staged1 = 0,
                .out1 = 0,
                .rows = @intCast(shape.rows),
                .commit = 1,
            };
            p.wo_segs = try p.rig.input(std.mem.asBytes(&seg));
        }
        return true;
    }

    pub fn run(p: *Probe) !void {
        const rows: u32 = @intCast(p.shape.rows);
        const n: u32 = @intCast(p.shape.n);
        const k: u32 = @intCast(p.shape.k);
        const kb: u32 = k / 128;
        const g_idx: usize = if (p.use_nax) naxGemmIdx(rows) else if (rows <= 16) 0 else 1;
        const cols: u32 = if (p.use_nax) naxGemmCols(rows) else 32;
        const rtile: u32 = if (p.use_nax) naxGemmTile(rows) else if (rows <= 16) 8 else 32;
        const thr: usize = if (p.use_nax) naxGemmThr(rows) else 128;
        const pass = p.rig.begin();
        const e = pass.e;
        e.setPipeline(p.gemm[g_idx]);
        e.setBuffer(p.refs[0].buf, p.refs[0].off, 0);
        e.setBuffer(p.refs[1].buf, p.refs[1].off, 1);
        e.setBuffer(p.refs[2].buf, p.refs[2].off, 2);
        e.setBuffer(p.refs[3].buf, p.refs[3].off, 3);
        e.setValue(Fp8Args{ .rows = rows, .n = n, .k = k, .kb = kb, .row_block = 128, .scale_dtype = 0, .x_stride = k, .y_stride = n }, 4);
        e.dispatchGroups(mtl.Size.of((n + cols - 1) / cols, (rows + rtile - 1) / rtile, 1), mtl.Size.of(thr, 1, 1));
        const s_thr: usize = if (p.use_nax) 192 else 128;
        e.setPipeline(p.gemm[0]);
        e.setBuffer(p.refs[0].buf, p.refs[0].off, 0);
        e.setBuffer(p.refs[1].buf, p.refs[1].off, 1);
        e.setBuffer(p.refs[2].buf, p.refs[2].off, 2);
        e.setBuffer(p.single_row_out.buf, p.single_row_out.off, 3);
        e.setValue(Fp8Args{ .rows = 1, .n = n, .k = k, .kb = kb, .row_block = 128, .scale_dtype = 0, .x_stride = k, .y_stride = n }, 4);
        e.dispatchGroups(mtl.Size.of((n + 31) / 32, 1, 1), mtl.Size.of(s_thr, 1, 1));
        if (p.proj6) |p6| {
            e.setPipeline(p6[g_idx]);
            const bufs = [_]rig_.Ref{
                p.refs[0],   p.refs[0],   p.refs[0],
                p.refs[1],   p.refs[1],   p.refs[1],
                p.refs[1],   p.refs[1],   p.sink_w,
                p.refs[2],   p.refs[2],   p.refs[2],
                p.refs[2],   p.refs[2],   p.proj6_out,
                p.proj6_out, p.proj6_out, p.proj6_out,
                p.proj6_out, p.sink_out,
            };
            for (bufs, 0..) |b, i| e.setBuffer(b.buf, b.off, i);
            e.setValue(Proj6Args{ .rows = rows, .k = k, .kb = kb, .nq = n, .nk = 0, .nv = 0, .nr = 0, .ng = 0, .ns = 24, .rb_q = 128, .rb_k = 128, .rb_v = 128, .rb_r = 128, .rb_g = 128, .dt_q = 0, .dt_k = 0, .dt_v = 0, .dt_r = 0, .dt_g = 0 }, 20);
            e.dispatchGroups(mtl.Size.of((n + cols - 1) / cols + 1, (rows + rtile - 1) / rtile, 1), mtl.Size.of(thr, 1, 1));
        }
        if (p.wo_tested) {
            @memcpy(p.wo_hist.buf.contents()[p.wo_hist.off .. p.wo_hist.off + 3 * p.shape.n * 2], std.mem.sliceAsBytes(p.hist_init));
            const wo_pipes = p.wo_conv.?;
            const ids = [_]mtl.objc.Id{ p.wo_hist.buf.id, p.wo_staged.buf.id };
            e.useResources(&ids, mtl.ResourceUsage.read | mtl.ResourceUsage.write);
            e.setPipeline(wo_pipes[g_idx]);
            e.setBuffer(p.refs[0].buf, p.refs[0].off, 0);
            e.setBuffer(p.refs[1].buf, p.refs[1].off, 1);
            e.setBuffer(p.refs[2].buf, p.refs[2].off, 2);
            e.setBuffer(p.wo_segs.buf, p.wo_segs.off, 3);
            e.setBuffer(p.wo_segs.buf, p.wo_segs.off, 4);
            e.setBuffer(p.wo_conv_w.buf, p.wo_conv_w.off, 5);
            e.setBuffer(p.wo_p_in.buf, p.wo_p_in.off, 6);
            e.setBuffer(p.wo_blocks.buf, p.wo_blocks.off, 7);
            e.setBuffer(p.wo_partial.buf, p.wo_partial.off, 8);
            e.setValue(WoConvArgs{ .raw_base = p.refs[3].buf.gpuAddress() + p.refs[3].off, .rows = rows, .n = n, .k = k, .kb = kb, .row_block = 128, .scale_dtype = 0, .n_segs = 1, .boundary = 0, .is_tree = 0 }, 9);
            e.dispatchGroups(mtl.Size.of((n + 15) / 16, 1, 1), mtl.Size.of(naxWoThr(rows), 1, 1));
        }
        const l_idx: usize = if (p.use_nax) naxLogitsIdx(rows) else 0;
        const l_rtile: u32 = if (p.use_nax) naxLogitsTile(rows) else 8;
        const l_thr: usize = if (p.use_nax) naxLogitsThr(rows) else 128;
        const l_cols: u32 = if (p.use_nax) naxLogitsCols(rows) else 32;
        const l_groups: u32 = (n + l_cols - 1) / l_cols;
        e.setPipeline(p.logits_pipes[l_idx]);
        e.setBuffer(p.refs[0].buf, p.refs[0].off, 0);
        e.setBuffer(p.refs[1].buf, p.refs[1].off, 1);
        e.setBuffer(p.refs[2].buf, p.refs[2].off, 2);
        e.setBuffer(p.logits_out.buf, p.logits_out.off, 3);
        e.setBuffer(p.part_v.buf, p.part_v.off, 4);
        e.setBuffer(p.part_i.buf, p.part_i.off, 5);
        e.setBuffer(p.raw_out.buf, p.raw_out.off, 6);
        e.setValue(LogitsArgs{ .rows = rows, .vocab = n, .k = k, .kb = kb, .row_block = 128, .scale_dtype = 0, .part_stride = l_groups, .flags = 4, .softcap = 30.0 }, 7);
        e.dispatchGroups(mtl.Size.of(l_groups, (rows + l_rtile - 1) / l_rtile, 1), mtl.Size.of(l_thr, 1, 1));
        e.setValue(LogitsArgs{ .rows = rows, .vocab = n, .k = k, .kb = kb, .row_block = 128, .scale_dtype = 0, .part_stride = l_groups, .flags = 3, .softcap = 30.0 }, 7);
        e.dispatchGroups(mtl.Size.of(l_groups, (rows + l_rtile - 1) / l_rtile, 1), mtl.Size.of(l_thr, 1, 1));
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

    /// Strict 0-ULP contract check: row-invariance, proj6, wo_conv_partial, raw_bf16 logits & softcap30.
    pub fn check(p: *Probe, _: g.Gate) !?[]const u8 {
        const got = try p.rig.outputBytes();
        const row0_single = p.rig.bytes(p.single_row_out, p.shape.n * 2);
        const raw = p.rig.bytes(p.raw_out, p.count() * 2);
        if (!std.mem.eql(u8, got[0 .. p.shape.n * 2], row0_single))
            return "row 0 of multi-row FP8 gemm differs from single-row gemm[0] (row-invariance broken)";
        if (p.proj6 != null) {
            const p6 = p.rig.bytes(p.proj6_out, p.count() * 2);
            if (!std.mem.eql(u8, got, p6))
                return "tf_ink2_fp8_proj6_nax output differs from tf_ink2_fp8_gemm_nax";
        }
        if (p.wo_tested) {
            const staged = p.rig.bytes(p.wo_staged, (3 + p.shape.rows) * p.shape.n * 2);
            if (!std.mem.eql(u8, staged[3 * p.shape.n * 2 ..], got))
                return "tf_ink2_fp8_wo_conv_partial_nax staged raw disagrees with tf_ink2_fp8_gemm_nax (0-ULP broken)";
            const part = p.rig.bytes(p.wo_partial, p.count() * 4);
            const norm: f32 = @sqrt(@as(f32, 5.0));
            for (0..p.shape.n) |ch| {
                var t0 = p.hist_init[ch];
                var t1 = p.hist_init[p.shape.n + ch];
                var t2 = p.hist_init[2 * p.shape.n + ch];
                const w0 = c.fromBf16(p.conv_w_host[ch * 4 + 0]);
                const w1 = c.fromBf16(p.conv_w_host[ch * 4 + 1]);
                const w2 = c.fromBf16(p.conv_w_host[ch * 4 + 2]);
                const w3 = c.fromBf16(p.conv_w_host[ch * 4 + 3]);
                for (0..p.shape.rows) |r| {
                    const idx = r * p.shape.n + ch;
                    const t3 = std.mem.readInt(u16, got[idx * 2 ..][0..2], .little);
                    var sum: f32 = c.fromBf16(t3);
                    sum += w0 * c.fromBf16(t0);
                    sum += w1 * c.fromBf16(t1);
                    sum += w2 * c.fromBf16(t2);
                    sum += w3 * c.fromBf16(t3);
                    const conv_bf = c.toBf16(sum / norm);
                    const want_p: f32 = c.fromBf16(p.p_in_host[idx]) + c.fromBf16(conv_bf);
                    const got_p: f32 = @bitCast(std.mem.readInt(u32, part[idx * 4 ..][0..4], .little));
                    if (@as(u32, @bitCast(got_p)) != @as(u32, @bitCast(want_p)))
                        return "tf_ink2_fp8_wo_conv_partial_nax partial differs from exact conv+partial (0-ULP broken)";
                    t0 = t1;
                    t1 = t2;
                    t2 = t3;
                }
            }
        }
        if (!std.mem.eql(u8, got, raw))
            return "tf_ink2_fp8_logits raw_bf16 output differs from tf_ink2_fp8_gemm";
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
                    return "FP8 gemm output exceeds strict FP32 accumulation bound against exact FP64 reference";
            }
            const log_bytes = p.rig.bytes(p.logits_out, p.count() * 4);
            const l_cols: usize = if (p.use_nax) naxLogitsCols(@intCast(p.shape.rows)) else 32;
            const l_groups: usize = (p.shape.n + l_cols - 1) / l_cols;
            const pv_bytes = p.rig.bytes(p.part_v, p.shape.rows * l_groups * 4);
            const pi_bytes = p.rig.bytes(p.part_i, p.shape.rows * l_groups * 4);
            for (0..p.shape.rows) |r| {
                for (0..l_groups) |grp| {
                    var best_v: f32 = -std.math.inf(f32);
                    var best_id: u32 = 0xffffffff;
                    const o0 = grp * l_cols;
                    const o1 = @min(p.shape.n, o0 + l_cols);
                    for (o0..o1) |o| {
                        const idx = r * p.shape.n + o;
                        const rb = std.mem.readInt(u16, raw[idx * 2 ..][0..2], .little);
                        const rf = c.fromBf16(rb);
                        const want_l: f32 = 30.0 * std.math.tanh(rf / 30.0);
                        const got_l: f32 = @bitCast(std.mem.readInt(u32, log_bytes[idx * 4 ..][0..4], .little));
                        if (@abs(got_l - want_l) > 1e-5) return "fused A9(a) softcap30 logit disagrees with bf16-rounded tanh";
                        if (got_l > best_v or (got_l == best_v and @as(u32, @intCast(o)) < best_id)) {
                            best_v = got_l;
                            best_id = @intCast(o);
                        }
                    }
                    const pidx = r * l_groups + grp;
                    const got_pv: f32 = @bitCast(std.mem.readInt(u32, pv_bytes[pidx * 4 ..][0..4], .little));
                    const got_pi: u32 = std.mem.readInt(u32, pi_bytes[pidx * 4 ..][0..4], .little);
                    if (@as(u32, @bitCast(got_pv)) != @as(u32, @bitCast(best_v)) or got_pi != best_id)
                        return "fused FP8 argmax partial disagrees with logits";
                }
            }
        }
        return null;
    }
};

pub const Suite = struct {
    a: std.mem.Allocator,
    device: mtl.Device,
    queue: mtl.Queue,
    kernels: *std.ArrayList(g.Kernel),
    probes: [2]Probe = undefined,
    made: usize = 0,
    prefill_probes: [2]prefill_k.Probe = undefined,
    prefill_made: usize = 0,

    pub fn deinit(s: *Suite) void {
        for (s.prefill_probes[0..s.prefill_made]) |*probe| probe.deinit();
        for (s.probes[0..s.made]) |*probe| probe.deinit();
    }

    pub fn collect(s: *Suite, only: ?[]const u8) !void {
        for ([_]Mutation{ .none, .scale_drift }) |mutation| {
            if (only) |needle| if (std.mem.indexOf(u8, mutation.name(), needle) == null) continue;
            s.probes[s.made] = try Probe.init(s.a, s.device, s.queue, mutation);
            s.made += 1;
            try s.kernels.append(s.a, s.probes[s.made - 1].kernel());
        }
        if (s.device.tensorUnits()) {
            for ([_]prefill_k.Mutation{ .none, .scale_drift }) |mutation| {
                if (only) |needle| if (std.mem.indexOf(u8, mutation.name(), needle) == null) continue;
                s.prefill_probes[s.prefill_made] = try prefill_k.Probe.init(s.a, s.device, s.queue, mutation);
                s.prefill_made += 1;
                try s.kernels.append(s.a, s.prefill_probes[s.prefill_made - 1].kernel());
            }
        }
    }
};
