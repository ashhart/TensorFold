//! `ernie5_5-layer-hca`: one HCA attention block of ERNIE 5.5 (layer 1, synthetic weights) on 260 tokens, unsplit and
//! split on two virtual ranks (equal bit for bit), against float64.
const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");
const ernie = @import("ernie5_5_hca_cuda");
const synth = @import("ernie5_5_synth");
const check = @import("check.zig");
const rig_ = @import("contract_rig.zig");

const c = core.contract.spec;
const e4m3 = core.quant.fp8.e4m3;
const hh = ernie.hca;
const fp8 = cuda.fp8;

/// Tokens 0 .. 259: two compressed rows (blocks 0 and 1), every later row's full 128-token window.
const T = 260;
const hidden = 4096;
const q_lora = 1024;
const heads = 64;
const hd = hh.head_dim;
const groups = 8;
const o_lora = 1024;
const eps: f32 = 1e-6;
const pre = "model.layers.1.self_attn.";
/// The released config's compress_rope_theta and rope_scaling (YaRN, factor 16 over 65,536 positions, mscale 1).
const theta = 160000;
const factor = 16;
const original = 65536;
const comp = T / hh.ratio;

fn bf(h: u16) f64 {
    return c.fromBf16(h);
}

/// v rounded to bf16 as the vendor stores it (through fp32: the difference is far below the report's scale).
fn bfr(v: f64) f64 {
    return c.fromBf16(c.toBf16(@floatCast(v)));
}

/// A block-FP8 matrix [rows, cols] as the checkpoint holds it: e4m3 codes and fp32 128 x 128 scales.
const Fp8 = struct {
    rows: usize,
    cols: usize,
    codes: []u8,
    inv: []f32,

    fn make(a: std.mem.Allocator, name: []const u8, scale: []const u8, rows: usize, cols: usize) !Fp8 {
        const codes = try a.alloc(u8, rows * cols);
        try synth.fill(name, .f8_e4m3, &.{ rows, cols }, 0, codes);
        const br = (rows + 127) / 128;
        const bc = (cols + 127) / 128;
        const inv = try a.alloc(f32, br * bc);
        var sname: [160]u8 = undefined;
        const s = try std.fmt.bufPrint(&sname, "{s}{s}", .{ name, scale });
        try synth.fill(s, .f32, &.{ br, bc }, 0, std.mem.sliceAsBytes(inv));
        return .{ .rows = rows, .cols = cols, .codes = codes, .inv = inv };
    }

    fn at(m: Fp8, r: usize, k: usize) f64 {
        return e4m3(m.codes[r * m.cols + k]) * m.inv[(r / 128) * ((m.cols + 127) / 128) + k / 128];
    }

    /// Rows [row0, row0 + n) and inputs [k0, k0 + k) packed for the lane, on the device.
    fn upload(m: Fp8, r: *rig_.Rig, a: std.mem.Allocator, row0: usize, n: usize, k0: usize, k: usize) !cuda.qmmf.Weight {
        const sub = try a.alloc(u8, n * k);
        for (0..n) |i| @memcpy(sub[i * k ..][0..k], m.codes[(row0 + i) * m.cols + k0 ..][0..k]);
        const codes = try a.alloc(u8, fp8.padded(n) * k);
        fp8.packCodes(codes, sub, n, k);
        const tiles = try a.alloc(f32, fp8.padded(n) * (k / fp8.group));
        fp8.packScalesAt(tiles, m.inv, m.rows, m.cols, row0, k0, n, k);
        return fp8.weight(try r.input(codes), try r.input(std.mem.sliceAsBytes(tiles)), n, k);
    }
};

/// A bf16 tensor of the map, filled from its name.
fn bf16Of(a: std.mem.Allocator, name: []const u8, dims: []const u64) ![]u16 {
    var n: usize = 1;
    for (dims) |d| n *= d;
    const out = try a.alloc(u16, n);
    try synth.fill(name, .bf16, dims, 0, std.mem.sliceAsBytes(out));
    return out;
}

fn f32Of(a: std.mem.Allocator, name: []const u8, dims: []const u64) ![]f32 {
    var n: usize = 1;
    for (dims) |d| n *= d;
    const out = try a.alloc(f32, n);
    try synth.fill(name, .f32, dims, 0, std.mem.sliceAsBytes(out));
    return out;
}

/// The layer's weights on the host, as the checkpoint would hold them.
const Weights = struct {
    q_down: Fp8,
    kv: Fp8,
    q_up: Fp8,
    wa: Fp8, // linear_o_group_proj [8 x 1024, 8 heads x 512]
    wb: Fp8, // o_proj [4096, 8 x 1024]
    gate: Fp8,
    q_norm: []u16,
    kv_norm: []u16,
    c_norm: []u16,
    c_kv: []u16, // the compressor's linear_wkv then linear_wgate, [2 x 512, 4096]
    ape: []f32,
    sinks: []f32,
    u: []u16,
    v: []u16,

    fn make(a: std.mem.Allocator) !Weights {
        const cmp = pre ++ "core_attention.compressor.";
        const wkv = try bf16Of(a, cmp ++ "linear_wkv.weight", &.{ hd, hidden });
        const wg = try bf16Of(a, cmp ++ "linear_wgate.weight", &.{ hd, hidden });
        const both = try a.alloc(u16, 2 * hd * hidden);
        @memcpy(both[0 .. hd * hidden], wkv);
        @memcpy(both[hd * hidden ..], wg);
        return .{
            .q_down = try Fp8.make(a, pre ++ "linear_q_down_proj.weight", "_scale_inv", q_lora, hidden),
            .kv = try Fp8.make(a, pre ++ "linear_kv_proj.weight", "_scale_inv", hd, hidden),
            .q_up = try Fp8.make(a, pre ++ "linear_q_up_proj.weight", "_scale_inv", heads * hd, q_lora),
            .wa = try Fp8.make(a, pre ++ "linear_o_group_proj", "_scale_inv", groups * o_lora, heads / groups * hd),
            .wb = try Fp8.make(a, pre ++ "o_proj.weight", "_scale_inv", hidden, groups * o_lora),
            .gate = try Fp8.make(a, pre ++ "gate_proj.weight", "_scale_inv", groups * o_lora, q_lora),
            .q_norm = try bf16Of(a, pre ++ "q_layernorm.weight", &.{q_lora}),
            .kv_norm = try bf16Of(a, pre ++ "kv_layernorm.weight", &.{hd}),
            .c_norm = try bf16Of(a, cmp ++ "norm.weight", &.{hd}),
            .c_kv = both,
            .ape = try f32Of(a, cmp ++ "ape", &.{ hh.ratio, hd }),
            .sinks = try f32Of(a, pre ++ "core_attention.attn_sink", &.{heads}),
            .u = try bf16Of(a, pre ++ "vha_postmix_U", &.{ heads, synth.vha_rank }),
            .v = try bf16Of(a, pre ++ "vha_postmix_V", &.{ heads, synth.vha_rank }),
        };
    }
};

/// Row r's key list: the window's rows max(0, r - 127) .. r (store rows comp + t), then compressed rows 0 .. (r + 1) / 128 - 1.
fn lists(tok: []i32, cnt: []i32, w: usize) void {
    @memset(tok, 0);
    for (cnt, 0..) |*n, r| {
        const list = tok[r * w ..][0..hh.keys(r)];
        const ws: usize = @intCast(hh.windowStart(r));
        const win = r + 1 - ws;
        for (list[0..win], 0..) |*t, i| t.* = @intCast(comp + ws + i);
        for (list[win..], 0..) |*t, j| t.* = @intCast(j);
        n.* = @intCast(list.len);
    }
}

/// The device pass, unsplit: every head and group in one launch each, wo_b as its two 4,096-input halves in fp32, added.
const Device = struct {
    r: *rig_.Rig,
    lane: *const cuda.qmmf.Lane,
    norms: *const cuda.norms.Norms,
    mla: *const cuda.mla.Mla,
    attn: *const ernie.Attn,
    hca: *const ernie.Hca,
    part: u64,

    fn mm(x: Device, in: u64, ldx: usize, w: cuda.qmmf.Weight, y: u64, out: cuda.qmmf.Out) !void {
        try x.lane.matmulOut(x.r.s, in, ldx, T, w, y, out, x.part);
    }

    /// Rows `height` of `width` bytes from src (pitch sp) to dst (pitch dp).
    fn copy2d(x: Device, src: u64, sp: usize, dst: u64, dp: usize, width: usize, height: usize) !void {
        const p: cuda.abi.Memcpy2D = .{ .src = src, .src_pitch = sp, .dst = dst, .dst_pitch = dp, .width = width, .height = height };
        try x.r.gpu.d.check(x.r.gpu.d.api.cuMemcpy2DAsync_v2(&p, x.r.s.handle), "cuMemcpy2DAsync");
    }

    /// out (bf16 [T][4096]) = wo_b's two fp32 halves added in order (the lane's reduce, 2 slices, scale 1).
    fn addHalves(x: Device, halves: u64, out: u64) !void {
        var ra: cuda.Args = .{};
        ra.add(halves);
        ra.add(out);
        ra.add(@as(i64, T * hidden));
        ra.add(@as(i32, 2));
        ra.add(@as(f32, 1));
        try cuda.launch.launch(x.lane.reduce[0], .{ .grid = .{ .x = (T * hidden + 255) / 256 }, .block = .{ .x = 256 } }, x.r.s, &ra);
    }
};

/// A rank of the split run at world 2: heads 32 r .., groups 4 r .., wo_b's half r. 32 is a multiple of the
/// attention's 16-head blocks, so a rank's blocks hold the same heads as the unsplit run's (not so at world 8).
const rh = heads / 2;
const rg = groups / 2;
const vr = synth.vha_rank;

const Rank = struct {
    q_up: cuda.qmmf.Weight,
    gate: cuda.qmmf.Weight,
    q: u64,
    qn: u64,
    o: u64,
    ov: u64,
    oi: u64,
    zt: u64,
    z: u64,
    g: u64,
    y: u64,
    parts: cuda.mla.Partials,
};

/// The new entries of the hca image the split run takes: VHA's parts and the inverse turn of a rank's heads.
const Parts = struct {
    z: cuda.Function,
    out: cuda.Function,
    inv: cuda.Function,

    /// A rank's z (fp32 [T x 512][16]) over its heads' o and U rows, from zin's (0: from 0).
    fn vhaZ(p: Parts, x: Device, o: u64, u: u64, zin: u64, zout: u64) !void {
        var a: cuda.Args = .{};
        inline for (.{ o, u, zin, zout }) |v| a.add(v);
        a.add(@as(i64, T * hd));
        a.add(@as(c_int, hd));
        a.add(@as(c_int, rh));
        try cuda.launch.launch(p.z, .{ .grid = .{ .x = (T * hd + 255) / 256 }, .block = .{ .x = 256 } }, x.r.s, &a);
    }

    /// A rank's VHA outputs from the whole z and its heads' V rows.
    fn vhaOut(p: Parts, x: Device, o: u64, v: u64, zs: u64, out: u64) !void {
        var a: cuda.Args = .{};
        inline for (.{ o, v, zs, out }) |w| a.add(w);
        a.add(@as(i64, T * hd));
        a.add(@as(c_int, hd));
        a.add(@as(c_int, rh));
        try cuda.launch.launch(p.out, .{ .grid = .{ .x = (T * hd + 255) / 256 }, .block = .{ .x = 256 } }, x.r.s, &a);
    }

    fn invTurn(p: Parts, x: Device, in: u64, freq: u64, pos: u64, out: u64) !void {
        var a: cuda.Args = .{};
        inline for (.{ in, freq, pos, out }) |w| a.add(w);
        a.add(@as(c_int, rh));
        try cuda.launch.launch(p.inv, .{ .grid = .{ .x = T }, .block = .{ .x = 256 } }, x.r.s, &a);
    }
};

/// The split pass. q_down, kv and the store are every rank's (replicated), so it takes the unsplit pass's. Up to the
/// attention each rank alone; VHA's z over each rank's heads from 0, then the all-reduce, two fp32 values added (on the
/// host here: their sum has no order); `hand_off` is the planted control, rank 1 going on from rank 0's z instead (the
/// one chain over 64 heads); each rank on to its wo_b half; the halves added, the all-reduce.
fn splitPass(x: Device, p: Parts, dd: anytype, ww: anytype, rk: []const Rank, sp: anytype, sc: f32, kw_: usize, nch_: usize, hand_off: bool) !void {
    for (rk, 0..) |r, i| {
        try x.mm(dd.qrn, q_lora, r.q_up, r.q, .bf16);
        try x.norms.rms(x.r.s, r.q, .bf16, null, r.qn, .bf16, T * rh, hd, eps);
        const qrope = r.qn + hh.nope * 2;
        try x.mla.rope(x.r.s, .{ .x = qrope, .x_row = rh * hd, .x_head = hd, .out = qrope, .o_row = rh * hd, .o_head = hd }, T, rh, dd.pos, dd.freq, 1);
        try x.attn.attend(x.mla, x.r.s, r.qn, dd.store, dd.tok, dd.cnt, dd.sinks + i * rh * 4, r.parts, r.o, .{ .rows = T, .heads = rh, .w = kw_, .nch = nch_ }, sc);
    }
    try p.vhaZ(x, rk[0].o, dd.u, 0, sp.zmid);
    if (hand_off) {
        try p.vhaZ(x, rk[1].o, dd.u + rh * vr * 2, sp.zmid, sp.zall);
    } else {
        try p.vhaZ(x, rk[1].o, dd.u + rh * vr * 2, 0, sp.zhi);
        try allReduce2(x, sp.zmid, sp.zhi, sp.zall, T * hd * vr);
    }
    for (rk, 0..) |r, i| {
        try p.vhaOut(x, r.o, dd.v + i * rh * vr * 2, sp.zall, r.ov);
        try p.invTurn(x, r.ov, dd.freq, dd.pos, r.oi);
        for (0..rg) |gl| {
            try x.mm(r.oi + gl * (heads / groups) * hd * 2, rh * hd, ww.wa[i * rg + gl], r.zt, .bf16);
            try x.copy2d(r.zt, o_lora * 2, r.z + gl * o_lora * 2, rg * o_lora * 2, o_lora * 2, T);
        }
        try x.mm(dd.qrn, q_lora, r.gate, r.g, .bf16);
        try x.hca.outGate(x.r.s, r.z, r.g, r.y, T * rg * o_lora);
        try x.mm(r.y, rg * o_lora, ww.wb[i], sp.halves + i * T * hidden * 4, .f32);
    }
    try x.addHalves(sp.halves, sp.out);
    try x.r.s.synchronize();
}

/// A two-rank all-reduce of n fp32 values, as NCCL sums them: out = a + b, each sum rounded once (on the host).
fn allReduce2(x: Device, a: u64, b: u64, out: u64, n: usize) !void {
    const gpa = x.r.gpu.gpa;
    const av = try gpa.alloc(f32, n);
    defer gpa.free(av);
    const bv = try gpa.alloc(f32, n);
    defer gpa.free(bv);
    @memcpy(std.mem.sliceAsBytes(av), try x.r.bytes(a, n * 4));
    @memcpy(std.mem.sliceAsBytes(bv), try x.r.bytes(b, n * 4));
    for (av, bv) |*s, t| s.* += t;
    const buf: cuda.DeviceBuffer = .{ .d = x.r.gpu.d, .ptr = out, .len = n * 4, .borrowed = true };
    try buf.upload(0, std.mem.sliceAsBytes(av));
}

/// bf16 elements of rank i's [T][pw] that differ from columns i pw .. of the unsplit [T][fw].
fn diffCols(full: []const u8, part: []const u8, fw: usize, pw: usize, i: usize) usize {
    const f = std.mem.bytesAsSlice(u16, full);
    const p = std.mem.bytesAsSlice(u16, part);
    var n: usize = 0;
    for (0..T) |t| {
        for (p[t * pw ..][0..pw], f[t * fw + i * pw ..][0..pw]) |a, b| n += @intFromBool(a != b);
    }
    return n;
}

fn rms(xs: []align(1) const u16, width: usize) [3]f64 {
    var lo = std.math.inf(f64);
    var hi: f64 = 0;
    var tot: f64 = 0;
    const rows = xs.len / width;
    for (0..rows) |i| {
        var s: f64 = 0;
        for (xs[i * width ..][0..width]) |h| s += bf(h) * bf(h);
        const v = @sqrt(s / @as(f64, @floatFromInt(width)));
        lo = @min(lo, v);
        hi = @max(hi, v);
        tot += v;
    }
    return .{ lo, tot / @as(f64, @floatFromInt(rows)), hi };
}

pub fn run(gpu: check.Gpu) !void {
    var arena = std.heap.ArenaAllocator.init(gpu.gpa);
    defer arena.deinit();
    const a = arena.allocator();
    var s = try cuda.Stream.init(gpu.d, false);
    defer s.deinit();
    var rig: rig_.Rig = .{ .gpu = gpu, .s = s };
    defer rig.deinit();
    var lane = try cuda.qmmf.Lane.load(gpu.d, (try gpu.ctx.capability()) / 10);
    defer lane.unload();
    var norms = try cuda.norms.Norms.load(gpu.d);
    defer norms.unload();
    var mla = try cuda.mla.Mla.load(gpu.d);
    defer mla.unload();
    var attn = try ernie.Attn.load(gpu.d);
    defer attn.unload();
    var hk = try ernie.Hca.load(gpu.d);
    defer hk.unload();

    const w = try Weights.make(a);
    var prng = std.Random.DefaultPrng.init(0x4c31_4843);
    const h = try a.alloc(u16, T * hidden);
    for (h) |*v| v.* = c.toBf16((prng.random().float(f32) * 2 - 1) * std.math.sqrt(3.0)); // unit variance, as mHC pre's normed rows
    const freq = core.rope_yarn.yarn(theta, factor, original).freq;
    const kw: usize = @intCast(hh.keys(T - 1));
    const nch = (kw + hh.chunk - 1) / hh.chunk;
    const tok = try a.alloc(i32, T * kw);
    const cnt = try a.alloc(i32, T);
    lists(tok, cnt, kw);

    // weights and inputs on the device
    const q_down = try w.q_down.upload(&rig, a, 0, q_lora, 0, hidden);
    const kv_w = try w.kv.upload(&rig, a, 0, hd, 0, hidden);
    const q_up = try w.q_up.upload(&rig, a, 0, heads * hd, 0, q_lora);
    var wa: [groups]cuda.qmmf.Weight = undefined;
    for (&wa, 0..) |*x, g| x.* = try w.wa.upload(&rig, a, g * o_lora, o_lora, 0, heads / groups * hd);
    const gate_w = try w.gate.upload(&rig, a, 0, groups * o_lora, 0, q_lora);
    var wb: [2]cuda.qmmf.Weight = undefined; // rank r's inputs: groups 4r .. 4r + 3
    for (&wb, 0..) |*x, part| x.* = try w.wb.upload(&rig, a, 0, hidden, part * 4 * o_lora, 4 * o_lora);
    var rk: [2]Rank = undefined; // the split run's ranks: q_up's and the gate's rows of their heads and groups
    for (&rk, 0..) |*r, i| {
        r.q_up = try w.q_up.upload(&rig, a, i * rh * hd, rh * hd, 0, q_lora);
        r.gate = try w.gate.upload(&rig, a, i * rg * o_lora, rg * o_lora, 0, q_lora);
    }
    const ckv_packed = try a.alloc(u16, fp8.padded(2 * hd) * hidden);
    cuda.qmmf.packBf16(ckv_packed, w.c_kv, 2 * hd, hidden);
    const ckv: cuda.qmmf.Weight = .{ .mode = .bf16, .codes = try rig.input(std.mem.sliceAsBytes(ckv_packed)), .scales = 0, .n = 2 * hd, .k = hidden, .npad = @intCast(fp8.padded(2 * hd)) };
    const f32s = struct {
        fn of(al: std.mem.Allocator, xs: []const u16) ![]f32 {
            const out = try al.alloc(f32, xs.len);
            for (out, xs) |*o, v| o.* = c.fromBf16(v);
            return out;
        }
    };
    const pos0 = [_]i32{0};
    const d = .{
        .h = try rig.input(std.mem.sliceAsBytes(h)),
        .qn_w = try rig.input(std.mem.sliceAsBytes(try f32s.of(a, w.q_norm))),
        .kvn_w = try rig.input(std.mem.sliceAsBytes(try f32s.of(a, w.kv_norm))),
        .cn_w = try rig.input(std.mem.sliceAsBytes(w.c_norm)),
        .ape = try rig.input(std.mem.sliceAsBytes(w.ape)),
        .sinks = try rig.input(std.mem.sliceAsBytes(w.sinks)),
        .u = try rig.input(std.mem.sliceAsBytes(w.u)),
        .v = try rig.input(std.mem.sliceAsBytes(w.v)),
        .freq = try rig.input(std.mem.sliceAsBytes(&freq)),
        .pos = try rig.input(std.mem.sliceAsBytes(&pos0)),
        .tok = try rig.input(std.mem.sliceAsBytes(tok)),
        .cnt = try rig.input(std.mem.sliceAsBytes(cnt)),
        .qr = try rig.scratch(T * q_lora * 2),
        .kv = try rig.scratch(T * hd * 2),
        .qrn = try rig.scratch(T * q_lora * 2),
        .kvn = try rig.scratch(T * hd * 2),
        .q = try rig.scratch(T * heads * hd * 2),
        .qn = try rig.scratch(T * heads * hd * 2),
        .store = try rig.scratch((comp + T) * hd * 2),
        .st = try rig.scratch(T * 2 * hd * 4),
        .o = try rig.scratch(T * heads * hd * 2),
        .ov = try rig.scratch(T * heads * hd * 2),
        .oi = try rig.scratch(T * heads * hd * 2),
        .zt = try rig.scratch(T * o_lora * 2),
        .z = try rig.scratch(T * groups * o_lora * 2),
        .g = try rig.scratch(T * groups * o_lora * 2),
        .y = try rig.scratch(T * groups * o_lora * 2),
        .halves = try rig.scratch(2 * T * hidden * 4),
        .out = try rig.output(T * hidden * 2),
    };
    const n_part = nch * T * heads;
    const parts: cuda.mla.Partials = .{ .po = try rig.scratch(n_part * hd * 4), .pm = try rig.scratch(n_part * 4), .pl = try rig.scratch(n_part * 4) };
    // the split run's buffers, apart from the unsplit run's and all 0xff (an element it does not write reads as NaN)
    const n_rank = nch * T * rh;
    for (&rk) |*r| {
        inline for (.{ "q", "qn", "o", "ov", "oi" }) |f| @field(r, f) = try rig.output(T * rh * hd * 2);
        r.zt = try rig.output(T * o_lora * 2);
        inline for (.{ "z", "g", "y" }) |f| @field(r, f) = try rig.output(T * rg * o_lora * 2);
        r.parts = .{ .po = try rig.scratch(n_rank * hd * 4), .pm = try rig.scratch(n_rank * 4), .pl = try rig.scratch(n_rank * 4) };
    }
    const sp = .{
        .zmid = try rig.output(T * hd * vr * 4),
        .zhi = try rig.output(T * hd * vr * 4),
        .zall = try rig.output(T * hd * vr * 4),
        .halves = try rig.output(2 * T * hidden * 4),
        .out = try rig.output(T * hidden * 2),
    };
    const pf: Parts = .{ .z = try hk.mod.function("tf_ernie55_vha_z_part"), .out = try hk.mod.function("tf_ernie55_vha_out_part"), .inv = try hk.mod.function("tf_ernie55_inv_rope_heads") };
    var most: usize = 0;
    for ([_]cuda.qmmf.Weight{ q_down, kv_w, q_up, wa[0], gate_w, wb[0], ckv, rk[0].q_up, rk[0].gate }) |x| most = @max(most, lane.partBytes(T, x));
    const dev: Device = .{ .r = &rig, .lane = &lane, .norms = &norms, .mla = &mla, .attn = &attn, .hca = &hk, .part = if (most == 0) 0 else try rig.scratch(most) };
    const scale: f32 = @floatCast(1 / @sqrt(@as(f64, hd)));

    const pass = struct {
        fn go(x: Device, dd: anytype, ww: anytype, sc: f32, kw_: usize, nch_: usize, parts_: cuda.mla.Partials) !void {
            try x.mm(dd.h, hidden, ww.q_down, dd.qr, .bf16);
            try x.mm(dd.h, hidden, ww.kv, dd.kv, .bf16);
            try x.norms.rms(x.r.s, dd.qr, .bf16, dd.qn_w, dd.qrn, .bf16, T, q_lora, eps);
            try x.norms.rms(x.r.s, dd.kv, .bf16, dd.kvn_w, dd.kvn, .bf16, T, hd, eps);
            try x.mm(dd.qrn, q_lora, ww.q_up, dd.q, .bf16);
            // q: each head's weightless RMSNorm (bf16), then its dims 448 .. 511 turned at its position (bf16 again)
            try x.norms.rms(x.r.s, dd.q, .bf16, null, dd.qn, .bf16, T * heads, hd, eps);
            const qrope = dd.qn + hh.nope * 2;
            try x.mla.rope(x.r.s, .{ .x = qrope, .x_row = heads * hd, .x_head = hd, .out = qrope, .o_row = heads * hd, .o_head = hd }, T, heads, dd.pos, dd.freq, 1);
            // the window's keys: kvn's rows after the compressed ones, their rope dims turned at their positions
            const win = dd.store + comp * hd * 2;
            try x.copy2d(dd.kvn, T * hd * 2, win, T * hd * 2, T * hd * 2, 1);
            try x.mla.rope(x.r.s, .{ .x = win + hh.nope * 2, .x_row = hd, .x_head = 0, .out = win + hh.nope * 2, .o_row = hd, .o_head = 0 }, T, 1, dd.pos, dd.freq, 1);
            // the compressor: kv and score in fp32 from the bf16 projections, then each full block's row
            try x.mm(dd.h, hidden, ww.ckv, dd.st, .f32);
            try x.hca.compress(x.r.s, dd.st, dd.ape, dd.cn_w, dd.freq, dd.pos, dd.store, .{ .rows = comp }, eps);
            try x.attn.attend(x.mla, x.r.s, dd.qn, dd.store, dd.tok, dd.cnt, dd.sinks, parts_, dd.o, .{ .rows = T, .heads = heads, .w = kw_, .nch = nch_ }, sc);
            try x.hca.vha(x.r.s, dd.o, dd.u, dd.v, dd.ov, T, hd);
            try x.hca.invRope(x.r.s, dd.ov, dd.freq, dd.pos, dd.oi, T);
            // wo_a: group g's heads 8g .. 8g + 7 into z's columns 1024 g .., then the gate and wo_b's halves
            for (ww.wa, 0..) |wg, g| {
                try x.mm(dd.oi + g * (heads / groups) * hd * 2, heads * hd, wg, dd.zt, .bf16);
                try x.copy2d(dd.zt, o_lora * 2, dd.z + g * o_lora * 2, groups * o_lora * 2, o_lora * 2, T);
            }
            try x.mm(dd.qrn, q_lora, ww.gate, dd.g, .bf16);
            try x.hca.outGate(x.r.s, dd.z, dd.g, dd.y, T * groups * o_lora);
            for (ww.wb, 0..) |wh, part| try x.mm(dd.y + part * 4 * o_lora * 2, groups * o_lora, wh, dd.halves + part * T * hidden * 4, .f32);
            try x.addHalves(dd.halves, dd.out);
            try x.r.s.synchronize();
        }
    };
    const ww = .{ .q_down = q_down, .kv = kv_w, .q_up = q_up, .wa = wa, .gate = gate_w, .wb = wb, .ckv = ckv };
    try pass.go(dev, d, ww, scale, kw, nch, parts);
    const first = try a.dupe(u8, try rig.bytes(d.out, T * hidden * 2));
    try pass.go(dev, d, ww, scale, kw, nch, parts);
    const again = try rig.bytes(d.out, T * hidden * 2);
    try check.expect(std.mem.eql(u8, first, again), "ernie5_5-layer-hca: two passes differ", .{});
    const out = std.mem.bytesAsSlice(u16, first);
    var nonfinite: usize = 0;
    for (out) |v| nonfinite += @intFromBool(!std.math.isFinite(bf(v)));
    for ([_]struct { []const u8, u64, usize, usize }{
        .{ "qr", d.qrn, q_lora, T * q_lora },       .{ "q", d.qn, hd, T * heads * hd },         .{ "attention", d.o, hd, T * heads * hd },
        .{ "z", d.z, o_lora, T * groups * o_lora }, .{ "y", d.y, o_lora, T * groups * o_lora },
    }) |x| {
        const v = std.mem.bytesAsSlice(u16, try a.dupe(u8, try rig.bytes(x[1], x[3] * 2)));
        const st = rms(v, x[2]);
        std.debug.print("rows' RMS {s}: min {e:.3} mean {e:.3} max {e:.3}\n", .{ x[0], st[0], st[1], st[2] });
    }
    const m = rms(out, hidden);
    std.debug.print("rows' RMS out: min {e:.3} mean {e:.3} max {e:.3}; {d} non-finite of {d}\n", .{ m[0], m[1], m[2], nonfinite, out.len });
    try check.expect(nonfinite == 0, "ernie5_5-layer-hca: {d} non-finite outputs", .{nonfinite});

    // the split run on two virtual ranks against the unsplit run, by stage, then its planted control
    const same_sk = cuda.qmmf.splitK(heads * hd, q_lora) == cuda.qmmf.splitK(rh * hd, q_lora) and
        cuda.qmmf.splitK(groups * o_lora, q_lora) == cuda.qmmf.splitK(rg * o_lora, q_lora);
    try check.expect(same_sk, "ernie5_5-layer-hca: a rank's q_up or gate rows change the split-K", .{});
    try splitPass(dev, pf, d, ww, &rk, sp, scale, kw, nch, false);
    var stage_diff: usize = 0;
    inline for (.{
        .{ "q", "qn", heads * hd, rh * hd },         .{ "attention", "o", heads * hd, rh * hd },  .{ "VHA", "ov", heads * hd, rh * hd },
        .{ "turn back", "oi", heads * hd, rh * hd }, .{ "z", "z", groups * o_lora, rg * o_lora }, .{ "y", "y", groups * o_lora, rg * o_lora },
    }) |st| {
        const full = try a.dupe(u8, try rig.bytes(@field(d, st[1]), T * st[2] * 2));
        var n: usize = 0;
        for (rk, 0..) |r, i| n += diffCols(full, try rig.bytes(@field(r, st[1]), T * st[3] * 2), st[2], st[3], i);
        std.debug.print("split {s}: {d} of {d} bf16 differ from the unsplit run\n", .{ st[0], n, T * st[2] });
        stage_diff += n;
    }
    const out_diff = diffCols(first, try rig.bytes(sp.out, T * hidden * 2), hidden, hidden, 0);
    std.debug.print("split out: {d} of {d} bf16 differ from the unsplit run\n", .{ out_diff, T * hidden });
    try check.expect(out_diff == 0 and stage_diff == 0, "ernie5_5-layer-hca: the split run differs: out {d}, stages {d}", .{ out_diff, stage_diff });
    try splitPass(dev, pf, d, ww, &rk, sp, scale, kw, nch, true);
    const ctl = diffCols(first, try rig.bytes(sp.out, T * hidden * 2), hidden, hidden, 0);
    std.debug.print("control, rank 1 going on from rank 0's z: {d} of {d} bf16 outputs differ\n", .{ ctl, T * hidden });
    try check.expect(ctl > 0, "ernie5_5-layer-hca: the control (rank 1 going on from rank 0's z) matched the unsplit run", .{});

    const want = try reference(a, &w, h, &freq, scale);
    var same: usize = 0;
    var worst: f64 = 0;
    var sum: f64 = 0;
    for (0..T) |row| {
        var sq: f64 = 0;
        for (want[row * hidden ..][0..hidden]) |v| sq += v * v;
        const rr = @sqrt(sq / hidden);
        for (out[row * hidden ..][0..hidden], want[row * hidden ..][0..hidden]) |g, v| {
            same += @intFromBool(c.toBf16(@floatCast(v)) == g);
            const e = @abs(bf(g) - v) / rr;
            worst = @max(worst, e);
            sum += e;
        }
    }
    check.pass("ernie5_5-layer-hca: {d} tokens, two passes byte-identical, all finite; split on two virtual ranks byte-identical in out and six stages, its control (rank 1 going on from rank 0's z) off in {d} outputs; against float64 at the vendor's roundings {d} of {d} bf16 outputs equal, |error| / row RMS mean {e:.3} max {e:.3}", .{ T, ctl, same, out.len, sum / @as(f64, @floatFromInt(out.len)), worst });
    try stages(a, &w, &rig, d, h, &freq, scale);
}

/// The block in float64 from the same weights and h, bf16 where the vendor stores bf16 (q's norm and rope rounded once).
fn reference(a: std.mem.Allocator, w: *const Weights, h: []const u16, freq: *const [hh.rope / 2]f32, scale: f32) ![]f64 {
    const hf = try a.alloc(f64, h.len);
    for (hf, h) |*o, v| o.* = bf(v);
    const qr = try proj(a, hf, hidden, w.q_down, true);
    const kv = try proj(a, hf, hidden, w.kv, true);
    normRows(qr, q_lora, w.q_norm);
    normRows(kv, hd, w.kv_norm);
    const q = try proj(a, qr, q_lora, w.q_up, true);
    // q per head: weightless RMSNorm, then the turn, rounded once
    for (0..T * heads) |i| {
        const x: *[hd]f64 = q[i * hd ..][0..hd];
        var sq: f64 = 0;
        for (x) |v| sq += v * v;
        const rs = 1 / @sqrt(sq / hd + eps);
        for (x) |*v| v.* *= rs;
        hh.turn(x, freq, @intCast(i / heads));
        for (x) |*v| v.* = bfr(v.*);
    }
    // the store: compressed rows, then the window's keys
    const store = try a.alloc(f64, (comp + T) * hd);
    const cw = try a.alloc(f64, hd);
    for (cw, w.c_norm) |*o, v| o.* = bf(v);
    const kvs = try a.alloc(f64, T * hd);
    const score = try a.alloc(f64, T * hd);
    const ck = try a.alloc(f64, 2 * hd * hidden);
    for (ck, w.c_kv) |*x, b| x.* = bf(b);
    for (0..T) |tk| for (0..hd) |oc| {
        var s0: f64 = 0;
        var s1: f64 = 0;
        for (hf[tk * hidden ..][0..hidden], ck[oc * hidden ..][0..hidden], ck[(hd + oc) * hidden ..][0..hidden]) |x, k0, k1| {
            s0 += x * k0;
            s1 += x * k1;
        }
        kvs[tk * hd + oc] = s0;
        score[tk * hd + oc] = s1;
    };
    var tmp: [2 * hh.ratio]f64 = undefined;
    for (0..comp) |j| {
        const row: *[hd]f64 = store[j * hd ..][0..hd];
        hh.compress(kvs[j * hh.ratio * hd ..][0 .. hh.ratio * hd], score[j * hh.ratio * hd ..][0 .. hh.ratio * hd], w.ape, cw[0..hd], freq, @intCast(j * hh.ratio), eps, hh.exact, &tmp, row);
        for (row) |*v| v.* = bfr(v.*);
    }
    for (0..T) |t| {
        const row: *[hd]f64 = store[(comp + t) * hd ..][0..hd];
        @memcpy(row, kv[t * hd ..][0..hd]);
        hh.turn(row, freq, @intCast(t));
        for (row[hh.nope..]) |*v| v.* = bfr(v.*);
    }
    // attention, VHA, the inverse turn
    const o = try a.alloc(f64, T * heads * hd);
    const keys = try a.alloc(f64, hh.keys(T - 1) * hd);
    const t = try a.alloc(f64, 4 * hh.keys(T - 1) + 1 + hd);
    for (0..T) |r| {
        const n = hh.keys(r);
        const ws: usize = @intCast(hh.windowStart(r));
        var j: usize = 0;
        for (ws..r + 1) |p| {
            @memcpy(keys[j * hd ..][0..hd], store[(comp + p) * hd ..][0..hd]);
            j += 1;
        }
        for (0..hh.compressedRows(r)) |cr| {
            @memcpy(keys[j * hd ..][0..hd], store[cr * hd ..][0..hd]);
            j += 1;
        }
        for (0..heads) |hi| {
            const out: *[hd]f64 = o[(r * heads + hi) * hd ..][0..hd];
            hh.attend(q[(r * heads + hi) * hd ..][0..hd], keys[0 .. n * hd], w.sinks[hi], scale, hh.exact, t, out);
            for (out) |*v| v.* = bfr(v.*);
        }
        var u: [hh.vha_heads * hh.vha_rank]f64 = undefined;
        var vv: [hh.vha_heads * hh.vha_rank]f64 = undefined;
        for (&u, w.u) |*x, b| x.* = bf(b);
        for (&vv, w.v) |*x, b| x.* = bf(b);
        var col: [heads]f64 = undefined;
        var mixed: [heads]f64 = undefined;
        var vt: [heads]f64 = undefined;
        for (0..hd) |dd| {
            for (&col, 0..) |*x, hi| x.* = o[(r * heads + hi) * hd + dd];
            hh.vha(&col, &u, &vv, hh.exact, &vt, &mixed);
            for (mixed, 0..) |x, hi| o[(r * heads + hi) * hd + dd] = bfr(x);
        }
        for (0..heads) |hi| {
            const x: *[hd]f64 = o[(r * heads + hi) * hd ..][0..hd];
            hh.turnBack(x, freq, @intCast(r));
            for (x) |*v| v.* = bfr(v.*);
        }
    }
    // wo_a by groups, the gate, wo_b
    const z = try a.alloc(f64, T * groups * o_lora);
    const gk = (heads / groups) * hd;
    const wrow = try a.alloc(f64, gk);
    for (0..groups) |g| for (0..o_lora) |n| {
        for (wrow, 0..) |*x, k| x.* = w.wa.at(g * o_lora + n, k);
        for (0..T) |r| {
            var acc: f64 = 0;
            for (o[r * heads * hd + g * gk ..][0..gk], wrow) |v, wv| acc += v * wv;
            z[r * groups * o_lora + g * o_lora + n] = bfr(acc);
        }
    };
    const gl = try proj(a, qr, q_lora, w.gate, true);
    for (z, gl) |*zv, g| zv.* = bfr(zv.* * bfr(1 / (1 + @exp(-g))));
    return proj(a, z, groups * o_lora, w.wb, true);
}

/// bf16 device values as float64.
fn devF64(a: std.mem.Allocator, rig: *rig_.Rig, ptr: u64, n: usize) ![]f64 {
    const b = std.mem.bytesAsSlice(u16, try rig.bytes(ptr, n * 2));
    const out = try a.alloc(f64, n);
    for (out, b) |*o, v| o.* = bf(v);
    return out;
}

/// A stage's device output against float64 from the device's own inputs: equal bf16, and |error| / row RMS.
fn stage(name: []const u8, got: []const f64, want: []const f64, width: usize) void {
    var same: usize = 0;
    var worst: f64 = 0;
    var sum: f64 = 0;
    for (0..got.len / width) |r| {
        var sq: f64 = 0;
        for (want[r * width ..][0..width]) |v| sq += v * v;
        const rr = @sqrt(sq / @as(f64, @floatFromInt(width)));
        for (got[r * width ..][0..width], want[r * width ..][0..width]) |g, v| {
            same += @intFromBool(c.toBf16(@floatCast(v)) == c.toBf16(@floatCast(g)));
            const e = if (rr > 0) @abs(g - v) / rr else @abs(g - v);
            worst = @max(worst, e);
            sum += e;
        }
    }
    const n: f64 = @floatFromInt(got.len);
    std.debug.print("stage {s}: {d} of {d} bf16 equal to float64 from the device's inputs, |error| / row RMS mean {e:.3} max {e:.3}\n", .{ name, same, got.len, sum / n, worst });
}

/// Each stage in float64 from the device's bf16 (fp32 for the compressor's projections) inputs to it, at the
/// vendor's roundings: where the end's agreement with `reference` is lost. A report, not a gate.
fn stages(a: std.mem.Allocator, w: *const Weights, rig: *rig_.Rig, dd: anytype, h: []const u16, freq: *const [hh.rope / 2]f32, scale: f32) !void {
    const hf = try a.alloc(f64, h.len);
    for (hf, h) |*o, v| o.* = bf(v);
    stage("q_down", try devF64(a, rig, dd.qr, T * q_lora), try proj(a, hf, hidden, w.q_down, true), q_lora);
    stage("kv", try devF64(a, rig, dd.kv, T * hd), try proj(a, hf, hidden, w.kv, true), hd);
    const qr = try devF64(a, rig, dd.qr, T * q_lora);
    normRows(qr, q_lora, w.q_norm);
    const qrn = try devF64(a, rig, dd.qrn, T * q_lora);
    stage("q_down's norm", qrn, qr, q_lora);
    const kv = try devF64(a, rig, dd.kv, T * hd);
    normRows(kv, hd, w.kv_norm);
    const kvn = try devF64(a, rig, dd.kvn, T * hd);
    stage("kv's norm", kvn, kv, hd);
    stage("q_up", try devF64(a, rig, dd.q, T * heads * hd), try proj(a, qrn, q_lora, w.q_up, true), hd);
    // q's norm and turn rounded once, as the vendor's (the device rounds after each)
    const q = try devF64(a, rig, dd.q, T * heads * hd);
    for (0..T * heads) |i| {
        const x: *[hd]f64 = q[i * hd ..][0..hd];
        var sq: f64 = 0;
        for (x) |v| sq += v * v;
        const rs = 1 / @sqrt(sq / hd + eps);
        for (x) |*v| v.* *= rs;
        hh.turn(x, freq, @intCast(i / heads));
        for (x) |*v| v.* = bfr(v.*);
    }
    const qn = try devF64(a, rig, dd.qn, T * heads * hd);
    stage("q's norm and turn", qn, q, hd);
    // the store: the window's keys from the device's kvn, the compressed rows from its fp32 projections
    const store = try devF64(a, rig, dd.store, (comp + T) * hd);
    for (0..T) |t| {
        const row: *[hd]f64 = kvn[t * hd ..][0..hd];
        hh.turn(row, freq, @intCast(t));
        for (row[hh.nope..]) |*v| v.* = bfr(v.*);
    }
    stage("the window's keys", store[comp * hd ..], kvn, hd);
    const st = std.mem.bytesAsSlice(f32, try a.dupe(u8, try rig.bytes(dd.st, T * 2 * hd * 4)));
    const kvs = try a.alloc(f64, T * hd);
    const score = try a.alloc(f64, T * hd);
    for (0..T) |t| for (0..hd) |ch| {
        kvs[t * hd + ch] = st[t * 2 * hd + ch];
        score[t * hd + ch] = st[t * 2 * hd + hd + ch];
    };
    const cw = try a.alloc(f64, hd);
    for (cw, w.c_norm) |*o, v| o.* = bf(v);
    const crow = try a.alloc(f64, comp * hd);
    var tmp: [2 * hh.ratio]f64 = undefined;
    for (0..comp) |j| {
        const row: *[hd]f64 = crow[j * hd ..][0..hd];
        hh.compress(kvs[j * hh.ratio * hd ..][0 .. hh.ratio * hd], score[j * hh.ratio * hd ..][0 .. hh.ratio * hd], w.ape, cw[0..hd], freq, @intCast(j * hh.ratio), eps, hh.exact, &tmp, row);
        for (row) |*v| v.* = bfr(v.*);
    }
    stage("the compressor", store[0 .. comp * hd], crow, hd);
    // attention from the device's q and store
    const o = try a.alloc(f64, T * heads * hd);
    const keys = try a.alloc(f64, hh.keys(T - 1) * hd);
    const tt = try a.alloc(f64, 4 * hh.keys(T - 1) + 1 + hd);
    for (0..T) |r| {
        const n = hh.keys(r);
        const ws: usize = @intCast(hh.windowStart(r));
        var j: usize = 0;
        for (ws..r + 1) |p| {
            @memcpy(keys[j * hd ..][0..hd], store[(comp + p) * hd ..][0..hd]);
            j += 1;
        }
        for (0..hh.compressedRows(r)) |cr| {
            @memcpy(keys[j * hd ..][0..hd], store[cr * hd ..][0..hd]);
            j += 1;
        }
        for (0..heads) |hi| {
            const out: *[hd]f64 = o[(r * heads + hi) * hd ..][0..hd];
            hh.attend(qn[(r * heads + hi) * hd ..][0..hd], keys[0 .. n * hd], w.sinks[hi], scale, hh.exact, tt, out);
            for (out) |*v| v.* = bfr(v.*);
        }
    }
    const od = try devF64(a, rig, dd.o, T * heads * hd);
    stage("attention", od, o, hd);
    // VHA from the device's attention, the turn back from its VHA
    var u: [hh.vha_heads * hh.vha_rank]f64 = undefined;
    var vv: [hh.vha_heads * hh.vha_rank]f64 = undefined;
    for (&u, w.u) |*x, b| x.* = bf(b);
    for (&vv, w.v) |*x, b| x.* = bf(b);
    const mixed = try a.alloc(f64, T * heads * hd);
    var col: [heads]f64 = undefined;
    var mx: [heads]f64 = undefined;
    var vt: [heads]f64 = undefined;
    for (0..T) |r| for (0..hd) |di| {
        for (&col, 0..) |*x, hi| x.* = od[(r * heads + hi) * hd + di];
        hh.vha(&col, &u, &vv, hh.exact, &vt, &mx);
        for (mx, 0..) |x, hi| mixed[(r * heads + hi) * hd + di] = bfr(x);
    };
    const ov = try devF64(a, rig, dd.ov, T * heads * hd);
    stage("VHA", ov, mixed, hd);
    for (0..T * heads) |i| {
        const x: *[hd]f64 = ov[i * hd ..][0..hd];
        hh.turnBack(x, freq, @intCast(i / heads));
        for (x) |*v| v.* = bfr(v.*);
    }
    const oi = try devF64(a, rig, dd.oi, T * heads * hd);
    stage("turn back", oi, ov, hd);
    // wo_a by groups, the gate, the out gate, wo_b, each from the device's inputs
    const z = try a.alloc(f64, T * groups * o_lora);
    const gk = (heads / groups) * hd;
    const wrow = try a.alloc(f64, gk);
    for (0..groups) |g| for (0..o_lora) |n| {
        for (wrow, 0..) |*x, k| x.* = w.wa.at(g * o_lora + n, k);
        for (0..T) |r| {
            var acc: f64 = 0;
            for (oi[r * heads * hd + g * gk ..][0..gk], wrow) |v, wv| acc += v * wv;
            z[r * groups * o_lora + g * o_lora + n] = bfr(acc);
        }
    };
    const zd = try devF64(a, rig, dd.z, T * groups * o_lora);
    stage("wo_a", zd, z, o_lora);
    const gd = try devF64(a, rig, dd.g, T * groups * o_lora);
    stage("gate", gd, try proj(a, qrn, q_lora, w.gate, true), o_lora);
    const y = try a.alloc(f64, T * groups * o_lora);
    for (y, zd, gd) |*yv, zv, g| yv.* = bfr(zv * bfr(1 / (1 + @exp(-g))));
    const yd = try devF64(a, rig, dd.y, T * groups * o_lora);
    stage("out gate", yd, y, o_lora);
    stage("wo_b", try devF64(a, rig, dd.out, T * hidden), try proj(a, yd, groups * o_lora, w.wb, true), hidden);
}

/// x [T, k] times m's rows, each sum in float64, rounded to bf16 when `round`.
fn proj(a: std.mem.Allocator, x: []const f64, k: usize, m: Fp8, round: bool) ![]f64 {
    const y = try a.alloc(f64, T * m.rows);
    const row = try a.alloc(f64, k);
    for (0..m.rows) |n| {
        for (row, 0..) |*v, i| v.* = m.at(n, i);
        for (0..T) |r| {
            var acc: f64 = 0;
            for (x[r * k ..][0..k], row) |xv, wv| acc += xv * wv;
            y[r * m.rows + n] = if (round) bfr(acc) else acc;
        }
    }
    return y;
}

/// RMSNorm of each row times w, rounded to bf16 (fp32 inside, as the vendor's).
fn normRows(x: []f64, width: usize, w: []const u16) void {
    for (0..x.len / width) |r| {
        const row = x[r * width ..][0..width];
        var sq: f64 = 0;
        for (row) |v| sq += v * v;
        const rs = 1 / @sqrt(sq / @as(f64, @floatFromInt(width)) + eps);
        for (row, w) |*v, g| v.* = bfr(v.* * rs * bf(g));
    }
}
