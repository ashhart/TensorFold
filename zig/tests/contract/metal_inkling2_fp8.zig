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
    shuffle_lane_bug,

    pub fn name(m: Mutation) []const u8 {
        return switch (m) {
            .none => base_name,
            .scale_drift => "control: metal inkling2_exl3 fp8 tf_ink2_fp8_gemm scale drift",
            .shuffle_lane_bug => "control: metal inkling2_exl3 fp8 tf_ink2_fp8_gemm shuffle lane bug",
        };
    }

    pub fn gate(m: Mutation) ?g.Gate {
        return if (m == .none) null else .shapes;
    }

    pub fn apply(a: std.mem.Allocator, m: Mutation, use_nax: bool) ![]u8 {
        const text = if (use_nax) src.fp8_matmul_nax else src.fp8_matmul;
        const edit: ?[2][]const u8 = switch (m) {
            .none => null,
            .scale_drift => .{
                "if (scale_dtype == 0u) return reinterpret_cast<const device float*>(s)[idx];",
                "if (scale_dtype == 0u) return reinterpret_cast<const device float*>(s)[idx] * 1.01f;",
            },
            .shuffle_lane_bug => .{
                "const uint2 s1 = simd_shuffle_xor(p0 ? uint2(q.x, q.z) : uint2(q.y, q.w), 1u);",
                "const uint2 s1 = simd_shuffle_xor(p0 ? uint2(q.x, q.z) : uint2(q.y, q.w), 2u);",
            },
        };
        const pair = edit orelse return a.dupe(u8, text);
        if (std.mem.count(u8, text, pair[0]) != 1) return error.ControlEditCount;
        return std.mem.replaceOwned(u8, a, text, pair[0], pair[1]);
    }
};

fn depth(s: c.Shape) usize {
    return s.k;
}

const Fp8Args = extern struct { rows: u32, n: u32, k: u32, kb: u32, row_block: u32, scale_dtype: u32, x_stride: u32, y_stride: u32 };
const LogitsArgs = extern struct { rows: u32, vocab: u32, k: u32, kb: u32, row_block: u32, scale_dtype: u32, part_stride: u32, flags: u32, softcap: f32, pad: u32 = 0 };
const Proj6Args = extern struct { rows: u32, k: u32, kb: u32, nq: u32, nk: u32, nv: u32, nr: u32, ng: u32, ns: u32, rb_q: u32, rb_k: u32, rb_v: u32, rb_r: u32, rb_g: u32, dt_q: u32, dt_k: u32, dt_v: u32, dt_r: u32, dt_g: u32, pad: u32 = 0 };
const ConvSeg = extern struct { hist0: u64, raw0: u64, staged0: u64, out0: u64, hist1: u64, raw1: u64, staged1: u64, out1: u64, rows: u32, commit: u32 };
const TreeSeg = extern struct { row0: u32 = 0, rows: u32 = 0, base_pos: u32 = 0, pad: u32 = 0, depths: [16]u32 = @splat(0), conv_taps: [16][4]u32 = @splat(.{ 0, 0, 0, 0 }), anc_row: [16][16]u8 = @splat(@splat(0)) };
const WoConvArgs = extern struct { raw_base: u64, rows: u32, n: u32, k: u32, kb: u32, row_block: u32, scale_dtype: u32, n_segs: u32, boundary: u32, is_tree: u32, pad: u32 = 0 };

const shapes = [_]c.Shape{
    .{ .rows = 1, .n = 32, .k = 2304 },
    .{ .rows = 7, .n = 38, .k = 2304 },
    .{ .rows = 8, .n = 64, .k = 2304 },
    .{ .rows = 9, .n = 38, .k = 2304 },
    .{ .rows = 16, .n = 128, .k = 2304 },
    .{ .rows = 25, .n = 64, .k = 2304 },
    .{ .rows = 32, .n = 38, .k = 3072 },
    .{ .rows = 37, .n = 64, .k = 3072 },
    .{ .rows = 64, .n = 64, .k = 3072 },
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
        .sums = .{ .f16 = 0, .bf16 = 0, .why = "exact E4M3FN->BF16 LUT with coalesced uint4 transpose, FP32 MMA and 128-K scale fold; 0-ULP invariant across gemm/proj6/wo_conv/logits" },
    };
}

const TileCfg = struct { idx: usize, rtile: u32, cols: u32, thr: usize };
fn gemmCfg(use_nax: bool, rows: u32) TileCfg {
    if (!use_nax) return .{ .idx = if (rows <= 16) 0 else 1, .rtile = if (rows <= 16) 8 else 32, .cols = 32, .thr = 128 };
    if (rows <= 8) return .{ .idx = 0, .rtile = 8, .cols = 32, .thr = 96 };
    if (rows <= 16) return .{ .idx = 1, .rtile = 16, .cols = 32, .thr = 96 };
    if (rows <= 32) return .{ .idx = 2, .rtile = 16, .cols = 32, .thr = 96 };
    if (rows <= 64) return .{ .idx = 3, .rtile = 64, .cols = 32, .thr = 128 };
    return .{ .idx = 4, .rtile = 64, .cols = 64, .thr = 128 };
}
fn logitsCfg(use_nax: bool, rows: u32) TileCfg {
    if (!use_nax) return .{ .idx = 0, .rtile = 8, .cols = 32, .thr = 128 };
    if (rows <= 8) return .{ .idx = 0, .rtile = 8, .cols = 32, .thr = 192 };
    if (rows <= 16) return .{ .idx = 1, .rtile = 16, .cols = 32, .thr = 128 };
    if (rows <= 32) return .{ .idx = 2, .rtile = 32, .cols = 32, .thr = 192 };
    return .{ .idx = 3, .rtile = 64, .cols = 64, .thr = 128 };
}

fn loadPipes(comptime N: usize, device: mtl.Device, lib: mtl.Library, names: [N][:0]const u8) ![N]mtl.Pipeline {
    var out: [N]mtl.Pipeline = undefined;
    var made: usize = 0;
    errdefer for (out[0..made]) |p_| p_.deinit();
    for (names, &out) |name, *pipe| {
        pipe.* = try mtl.Pipeline.init(device, lib, name, false);
        made += 1;
    }
    return out;
}

fn bindBufs(e: mtl.ComputeEncoder, bufs: []const rig_.Ref) void {
    for (bufs, 0..) |b, i| e.setBuffer(b.buf, b.off, i);
}

fn makeTreeSeg(rows: usize) TreeSeg {
    var ts: TreeSeg = .{ .row0 = 0, .rows = @intCast(rows) };
    for (0..rows) |r| {
        const cur: u32 = @intCast(3 + r);
        const p1: u32 = if (r == 0) 2 else if (r == 1) 3 else @intCast(3 + (r - 1) / 2);
        const p2: u32 = if (p1 <= 3) p1 - 1 else @intCast(3 + (p1 - 4) / 2);
        const p3: u32 = if (p2 == 0) 0 else if (p2 <= 3) p2 - 1 else @intCast(3 + (p2 - 4) / 2);
        ts.conv_taps[r] = .{ p3, p2, p1, cur };
    }
    return ts;
}

const WoRefs = struct {
    hist: rig_.Ref = undefined,
    staged: rig_.Ref = undefined,
    segs: rig_.Ref = undefined,
    blocks: rig_.Ref = undefined,
    partial: rig_.Ref = undefined,
};

pub const Probe = struct {
    a: std.mem.Allocator,
    rig: rig_.Rig,
    use_nax: bool,
    lib: mtl.Library,
    m3_lib: ?mtl.Library = null,
    m3_r8: ?mtl.Pipeline = null,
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
    tree_seg_host: TreeSeg = .{},
    refs: [4]rig_.Ref = undefined,
    single_row_out: rig_.Ref = undefined,
    m3_out: rig_.Ref = undefined,
    m3_tested: bool = false,
    proj6_out: rig_.Ref = undefined,
    sink_w: rig_.Ref = undefined,
    sink_out: rig_.Ref = undefined,
    wo_lin: WoRefs = .{},
    wo_tree: WoRefs = .{},
    wo_tseg: rig_.Ref = undefined,
    wo_conv_w: rig_.Ref = undefined,
    wo_p_in: rig_.Ref = undefined,
    wo_tested: bool = false,
    wo_tree_tested: bool = false,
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
        var m3_lib: ?mtl.Library = null;
        var m3_r8: ?mtl.Pipeline = null;
        errdefer if (m3_r8) |p_| p_.deinit();
        errdefer if (m3_lib) |l_| l_.deinit();
        if (use_nax and mutation == .none) {
            m3_lib = try mtl.Library.fromSource(device, src.fp8_matmul, mtl.CompileOptions.mlx());
            m3_r8 = try mtl.Pipeline.init(device, m3_lib.?, "tf_ink2_fp8_gemm_m3_r8", false);
        }
        const gemm = try loadPipes(5, device, lib, if (use_nax)
            .{ "tf_ink2_fp8_gemm_nax_r8", "tf_ink2_fp8_gemm_nax_r16", "tf_ink2_fp8_gemm_nax_r32", "tf_ink2_fp8_gemm_nax_r64", "tf_ink2_fp8_gemm_nax_pf64" }
        else
            .{ "tf_ink2_fp8_gemm_m3_r8", "tf_ink2_fp8_gemm_m3_r32", "tf_ink2_fp8_gemm_m3_r32", "tf_ink2_fp8_gemm_m3_r32", "tf_ink2_fp8_gemm_m3_r32" });
        errdefer for (gemm) |p_| p_.deinit();
        const proj6 = if (use_nax) try loadPipes(5, device, lib, .{ "tf_ink2_fp8_proj6_nax_r8", "tf_ink2_fp8_proj6_nax_r16", "tf_ink2_fp8_proj6_nax_r32", "tf_ink2_fp8_proj6_nax_r64", "tf_ink2_fp8_proj6_nax_pf64" }) else null;
        errdefer if (proj6) |arr| for (arr) |p_| p_.deinit();
        const wo_conv = if (use_nax) try loadPipes(4, device, lib, .{ "tf_ink2_fp8_wo_conv_partial_nax_r8", "tf_ink2_fp8_wo_conv_partial_nax_r16", "tf_ink2_fp8_wo_conv_partial_nax_r32", "tf_ink2_fp8_wo_conv_partial_nax_r64" }) else null;
        errdefer if (wo_conv) |arr| for (arr) |p_| p_.deinit();
        const logits_pipes = try loadPipes(4, device, lib, if (use_nax)
            .{ "tf_ink2_fp8_logits_nax_r8", "tf_ink2_fp8_logits_nax_r16", "tf_ink2_fp8_logits_nax_r32", "tf_ink2_fp8_logits_nax_r64" }
        else
            .{ "tf_ink2_fp8_logits_m3", "tf_ink2_fp8_logits_m3", "tf_ink2_fp8_logits_m3", "tf_ink2_fp8_logits_m3" });
        return .{ .a = a, .rig = .{ .a = a, .device = device, .queue = queue }, .use_nax = use_nax, .lib = lib, .m3_lib = m3_lib, .m3_r8 = m3_r8, .gemm = gemm, .proj6 = proj6, .wo_conv = wo_conv, .logits_pipes = logits_pipes, .mutation = mutation };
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
        p.m3_tested = false;
        p.wo_tested = false;
        p.wo_tree_tested = false;
        p.rig.reset();
    }

    pub fn deinit(p: *Probe) void {
        p.clear();
        for (p.logits_pipes) |pipe| pipe.deinit();
        if (p.wo_conv) |arr| for (arr) |pipe| pipe.deinit();
        if (p.proj6) |arr| for (arr) |pipe| pipe.deinit();
        for (p.gemm) |pipe| pipe.deinit();
        if (p.m3_r8) |pipe| pipe.deinit();
        if (p.m3_lib) |lib| lib.deinit();
        p.lib.deinit();
        p.rig.deinit();
    }

    pub fn kernel(p: *Probe) g.Kernel {
        return .{ .spec = spec(p.mutation), .ctx = p, .vt = &vt, .control = p.mutation.gate() };
    }
    const vt = g.hooks(Probe);

    fn allocWoRefs(p: *Probe, rows: usize, n: usize) !WoRefs {
        var r: WoRefs = .{};
        r.hist = try p.rig.scratch(3 * n * 2);
        r.staged = try p.rig.scratch((3 + rows) * n * 2);
        r.blocks = try p.rig.scratch(rows * 4 * n * 2);
        r.partial = try p.rig.scratch(rows * n * 4);
        const seg = ConvSeg{ .hist0 = r.hist.buf.gpuAddress() + r.hist.off, .raw0 = p.refs[3].buf.gpuAddress() + p.refs[3].off, .staged0 = r.staged.buf.gpuAddress() + r.staged.off, .out0 = 0, .hist1 = 0, .raw1 = 0, .staged1 = 0, .out1 = 0, .rows = @intCast(rows), .commit = 1 };
        r.segs = try p.rig.input(std.mem.asBytes(&seg));
        return r;
    }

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
                    p.x[r * shape.k + i] = c.toBf16(v);
                    p.x[r * shape.k + h + i] = c.toBf16(v + if (i < 8) @as(f32, 1.0) else 0.0);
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
        p.single_row_out = try p.rig.scratch(p.count() * 2);
        if (p.m3_r8 != null and fill == .random) {
            p.m3_tested = true;
            p.m3_out = try p.rig.scratch(p.count() * 2);
        }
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
        if (p.wo_conv != null and shape.rows <= 64 and fill != .nonfinite) {
            p.wo_tested = true;
            p.conv_w_host = try p.a.alloc(u16, shape.n * 4);
            p.hist_init = try p.a.alloc(u16, 3 * shape.n);
            p.p_in_host = try p.a.alloc(u16, p.count());
            for (p.conv_w_host) |*v| v.* = c.toBf16((rng.float(f32) * 2.0 - 1.0) * 0.5);
            for (p.hist_init) |*v| v.* = c.toBf16((rng.float(f32) * 2.0 - 1.0) * 0.25);
            for (p.p_in_host) |*v| v.* = c.toBf16((rng.float(f32) * 2.0 - 1.0) * 0.25);
            p.wo_conv_w = try p.rig.input(std.mem.sliceAsBytes(p.conv_w_host));
            p.wo_p_in = try p.rig.input(std.mem.sliceAsBytes(p.p_in_host));
            p.wo_lin = try p.allocWoRefs(shape.rows, shape.n);
            if (shape.rows <= 16) {
                p.wo_tree_tested = true;
                p.wo_tree = try p.allocWoRefs(shape.rows, shape.n);
                p.tree_seg_host = makeTreeSeg(shape.rows);
                p.wo_tseg = try p.rig.input(std.mem.asBytes(&p.tree_seg_host));
            }
        }
        return true;
    }

    fn dispatchWo(p: *Probe, e: mtl.ComputeEncoder, pipe: mtl.Pipeline, wr: WoRefs, tseg: rig_.Ref, rows: u32, n: u32, k: u32, kb: u32, is_tree: u32, boundary: u32) void {
        @memcpy(wr.hist.buf.contents()[wr.hist.off .. wr.hist.off + 3 * p.shape.n * 2], std.mem.sliceAsBytes(p.hist_init));
        const ids = [_]mtl.objc.Id{ wr.hist.buf.id, wr.staged.buf.id };
        e.useResources(&ids, mtl.ResourceUsage.read | mtl.ResourceUsage.write);
        e.setPipeline(pipe);
        bindBufs(e, &.{ p.refs[0], p.refs[1], p.refs[2], wr.segs, tseg, p.wo_conv_w, p.wo_p_in, wr.blocks, wr.partial });
        e.setValue(WoConvArgs{ .raw_base = p.refs[3].buf.gpuAddress() + p.refs[3].off, .rows = rows, .n = n, .k = k, .kb = kb, .row_block = 128, .scale_dtype = 0, .n_segs = 1, .boundary = boundary, .is_tree = is_tree }, 9);
        const wthr: usize = if (rows <= 8) 384 else if (rows <= 16) 256 else if (rows <= 32) 384 else 512;
        e.dispatchGroups(mtl.Size.of((n + 15) / 16, 1, 1), mtl.Size.of(wthr, 1, 1));
    }

    pub fn run(p: *Probe) !void {
        const rows: u32 = @intCast(p.shape.rows);
        const n: u32 = @intCast(p.shape.n);
        const k: u32 = @intCast(p.shape.k);
        const kb: u32 = k / 128;
        const gc = gemmCfg(p.use_nax, rows);
        const pass = p.rig.begin();
        const e = pass.e;
        e.setPipeline(p.gemm[gc.idx]);
        bindBufs(e, &p.refs);
        e.setValue(Fp8Args{ .rows = rows, .n = n, .k = k, .kb = kb, .row_block = 128, .scale_dtype = 0, .x_stride = k, .y_stride = n }, 4);
        e.dispatchGroups(mtl.Size.of((n + gc.cols - 1) / gc.cols, (rows + gc.rtile - 1) / gc.rtile, 1), mtl.Size.of(gc.thr, 1, 1));
        e.setPipeline(p.gemm[0]);
        bindBufs(e, &.{ p.refs[0], p.refs[1], p.refs[2], p.single_row_out });
        e.setValue(Fp8Args{ .rows = rows, .n = n, .k = k, .kb = kb, .row_block = 128, .scale_dtype = 0, .x_stride = k, .y_stride = n }, 4);
        e.dispatchGroups(mtl.Size.of((n + 31) / 32, (rows + 7) / 8, 1), mtl.Size.of(if (p.use_nax) 96 else 128, 1, 1));
        if (p.m3_tested) {
            e.setPipeline(p.m3_r8.?);
            bindBufs(e, &.{ p.refs[0], p.refs[1], p.refs[2], p.m3_out });
            e.setValue(Fp8Args{ .rows = rows, .n = n, .k = k, .kb = kb, .row_block = 128, .scale_dtype = 0, .x_stride = k, .y_stride = n }, 4);
            e.dispatchGroups(mtl.Size.of((n + 31) / 32, (rows + 7) / 8, 1), mtl.Size.of(128, 1, 1));
        }
        if (p.proj6) |p6| {
            e.setPipeline(p6[gc.idx]);
            bindBufs(e, &.{ p.refs[0], p.refs[0], p.refs[0], p.refs[1], p.refs[1], p.refs[1], p.refs[1], p.refs[1], p.sink_w, p.refs[2], p.refs[2], p.refs[2], p.refs[2], p.refs[2], p.proj6_out, p.proj6_out, p.proj6_out, p.proj6_out, p.proj6_out, p.sink_out });
            e.setValue(Proj6Args{ .rows = rows, .k = k, .kb = kb, .nq = n, .nk = 0, .nv = 0, .nr = 0, .ng = 0, .ns = 24, .rb_q = 128, .rb_k = 128, .rb_v = 128, .rb_r = 128, .rb_g = 128, .dt_q = 0, .dt_k = 0, .dt_v = 0, .dt_r = 0, .dt_g = 0 }, 20);
            e.dispatchGroups(mtl.Size.of((n + gc.cols - 1) / gc.cols + 1, (rows + gc.rtile - 1) / gc.rtile, 1), mtl.Size.of(gc.thr, 1, 1));
        }
        if (p.wo_tested) {
            const pipe = p.wo_conv.?[gc.idx];
            p.dispatchWo(e, pipe, p.wo_lin, p.wo_lin.segs, rows, n, k, kb, 0, 0);
            if (p.wo_tree_tested) p.dispatchWo(e, pipe, p.wo_tree, p.wo_tseg, rows, n, k, kb, 1, 1);
        }
        const lc = logitsCfg(p.use_nax, rows);
        const l_groups: u32 = (n + lc.cols - 1) / lc.cols;
        e.setPipeline(p.logits_pipes[lc.idx]);
        bindBufs(e, &.{ p.refs[0], p.refs[1], p.refs[2], p.logits_out, p.part_v, p.part_i, p.raw_out });
        for ([_]u32{ 4, 3 }) |flags| {
            e.setValue(LogitsArgs{ .rows = rows, .vocab = n, .k = k, .kb = kb, .row_block = 128, .scale_dtype = 0, .part_stride = l_groups, .flags = flags, .softcap = 30.0 }, 7);
            e.dispatchGroups(mtl.Size.of(l_groups, (rows + lc.rtile - 1) / lc.rtile, 1), mtl.Size.of(lc.thr, 1, 1));
        }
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
                        const prod = c.fromBf16(xr[c0 + j]) * (fp8.e4m3(wr[c0 + j]) * sc);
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

    fn checkWoConv(p: *Probe, got: []const u8, wr: WoRefs, is_tree: bool) ?[]const u8 {
        const staged = p.rig.bytes(wr.staged, (3 + p.shape.rows) * p.shape.n * 2);
        if (!std.mem.eql(u8, staged[3 * p.shape.n * 2 ..], got))
            return "tf_ink2_fp8_wo_conv_partial_nax staged raw disagrees with tf_ink2_fp8_gemm_nax (0-ULP broken)";
        const part = p.rig.bytes(wr.partial, p.count() * 4);
        const blks = p.rig.bytes(wr.blocks, p.shape.rows * 4 * p.shape.n * 2);
        const norm: f32 = @sqrt(@as(f32, 5.0));
        for (0..p.shape.n) |ch| {
            var buf: [19]u16 = @splat(0);
            buf[0] = p.hist_init[ch];
            buf[1] = p.hist_init[p.shape.n + ch];
            buf[2] = p.hist_init[2 * p.shape.n + ch];
            var t0 = buf[0];
            var t1 = buf[1];
            var t2 = buf[2];
            const w0 = c.fromBf16(p.conv_w_host[ch * 4 + 0]);
            const w1 = c.fromBf16(p.conv_w_host[ch * 4 + 1]);
            const w2 = c.fromBf16(p.conv_w_host[ch * 4 + 2]);
            const w3 = c.fromBf16(p.conv_w_host[ch * 4 + 3]);
            for (0..p.shape.rows) |r| {
                const idx = r * p.shape.n + ch;
                const rv = std.mem.readInt(u16, got[idx * 2 ..][0..2], .little);
                var sum: f32 = undefined;
                if (is_tree) {
                    buf[3 + r] = rv;
                    const taps = p.tree_seg_host.conv_taps[r];
                    const t3 = buf[taps[3]];
                    sum = c.fromBf16(t3) + w0 * c.fromBf16(buf[taps[0]]) + w1 * c.fromBf16(buf[taps[1]]) + w2 * c.fromBf16(buf[taps[2]]) + w3 * c.fromBf16(t3);
                } else {
                    sum = c.fromBf16(rv) + w0 * c.fromBf16(t0) + w1 * c.fromBf16(t1) + w2 * c.fromBf16(t2) + w3 * c.fromBf16(rv);
                    t0 = t1;
                    t1 = t2;
                    t2 = rv;
                }
                const conv_bf = c.toBf16(sum / norm);
                const want_p: f32 = if (is_tree) c.fromBf16(conv_bf) else (c.fromBf16(p.p_in_host[idx]) + c.fromBf16(conv_bf));
                const got_p: f32 = @bitCast(std.mem.readInt(u32, part[idx * 4 ..][0..4], .little));
                if (@as(u32, @bitCast(got_p)) != @as(u32, @bitCast(want_p)))
                    return "tf_ink2_fp8_wo_conv_partial_nax partial differs from exact conv+partial (0-ULP broken)";
                if (is_tree and std.mem.readInt(u16, blks[(r * 4 * p.shape.n + ch) * 2 ..][0..2], .little) != p.p_in_host[idx])
                    return "tf_ink2_fp8_wo_conv_partial_nax boundary block store differs from p_in";
            }
        }
        return null;
    }

    /// 0-ULP contract check: row-invariance, m3_r8 parity, proj6, linear+tree wo_conv_partial, raw & softcap30 logits.
    pub fn check(p: *Probe, _: g.Gate) !?[]const u8 {
        const got = try p.rig.outputBytes();
        const r8_ref = p.rig.bytes(p.single_row_out, p.count() * 2);
        const raw = p.rig.bytes(p.raw_out, p.count() * 2);
        if (!std.mem.eql(u8, got, r8_ref))
            return "multi-row FP8 gemm differs from tiled r8 reference (0-ULP row-tile invariance broken)";
        if (p.proj6 != null and !std.mem.eql(u8, got, p.rig.bytes(p.proj6_out, p.count() * 2)))
            return "tf_ink2_fp8_proj6_nax output differs from tf_ink2_fp8_gemm_nax";
        if (p.wo_tested) {
            if (p.checkWoConv(got, p.wo_lin, false)) |msg| return msg;
            if (p.wo_tree_tested) if (p.checkWoConv(got, p.wo_tree, true)) |msg| return msg;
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
            const m3_bytes = if (p.m3_tested) p.rig.bytes(p.m3_out, cnt * 2) else null;
            for (want, mag, 0..) |w, m, i| {
                const got_v = c.read(sp.out, got, i);
                const limit = c.bound(sp, p.shape, w, m);
                if (got_v != w and !(@abs(got_v - w) <= limit))
                    return "FP8 gemm output exceeds strict FP32 accumulation bound against exact FP64 reference";
                if (m3_bytes) |mb| {
                    const m3_v = c.read(sp.out, mb, i);
                    if (got_v != m3_v and !(@abs(got_v - m3_v) <= limit * 2.0))
                        return "FP8 NAX gemm diverges from Metal 3 m3_r8 beyond strict FP32 tolerance";
                }
            }
            const log_bytes = p.rig.bytes(p.logits_out, p.count() * 4);
            const l_cols: usize = logitsCfg(p.use_nax, @intCast(p.shape.rows)).cols;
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
                        const rf = c.fromBf16(std.mem.readInt(u16, raw[idx * 2 ..][0..2], .little));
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
    probes: [3]Probe = undefined,
    made: usize = 0,
    prefill_probes: [2]prefill_k.Probe = undefined,
    prefill_made: usize = 0,

    pub fn deinit(s: *Suite) void {
        for (s.prefill_probes[0..s.prefill_made]) |*probe| probe.deinit();
        for (s.probes[0..s.made]) |*probe| probe.deinit();
    }

    pub fn collect(s: *Suite, only: ?[]const u8) !void {
        for ([_]Mutation{ .none, .scale_drift, .shuffle_lane_bug }) |mutation| {
            if (mutation == .shuffle_lane_bug and !s.device.tensorUnits()) continue;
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
