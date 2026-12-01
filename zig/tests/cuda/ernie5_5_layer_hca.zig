//! `ernie5_5-layer-hca`: an HCA block on 260 tokens, unsplit and on two ranks (bit for bit), against float64.
const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");
const ernie = @import("ernie5_5_hca_cuda");
const synth = @import("ernie5_5_synth");
const check = @import("check.zig");
const rig_ = @import("contract_rig.zig");
const ref = @import("ernie5_5_layer_hca_ref.zig");

const c = core.contract.spec;
const hh = ernie.hca;
const fp8 = cuda.fp8;
const T = ref.T;
const hidden = ref.hidden;
const q_lora = ref.q_lora;
const heads = ref.heads;
const hd = ref.hd;
const groups = ref.groups;
const o_lora = ref.o_lora;
const eps = ref.eps;
const comp = ref.comp;
const bf = ref.bf;
/// The released config's compress_rope_theta and rope_scaling (YaRN, factor 16 over 65,536 positions, mscale 1).
const theta = 160000;
const factor = 16;
const original = 65536;

/// Row r's keys: window rows max(0, r - 127) .. r (store rows comp + t), then compressed rows 0 .. (r + 1) / 128 - 1.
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

/// The unsplit pass: every head and group in one launch each, wo_b as its two 4,096-input halves in fp32, added.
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

/// A rank's 32 heads at world 2 are whole 16-head attention blocks, as in the unsplit run (not so at world 8).
const rh = heads / 2;
const rg = groups / 2;
const vr = synth.vha_rank;

/// Rank r of the split run: heads 32 r .., groups 4 r .., wo_b's half r.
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

    /// A rank's z (fp32 [T x 512][16]) over its heads' o and U rows, from 0.
    fn vhaZ(p: Parts, x: Device, o: u64, u: u64, zout: u64) !void {
        var a: cuda.Args = .{};
        inline for (.{ o, u, zout }) |v| a.add(v);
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

/// The split pass (q_down, kv and the store are replicated: the unsplit pass's); `no_reduce` is the planted control.
fn splitPass(x: Device, p: Parts, dd: anytype, ww: anytype, rk: []const Rank, sp: anytype, sc: f32, kw_: usize, nch_: usize, no_reduce: bool) !void {
    // up to the attention, each rank alone
    for (rk, 0..) |r, i| {
        try x.mm(dd.qrn, q_lora, r.q_up, r.q, .bf16);
        try x.norms.rms(x.r.s, r.q, .bf16, null, r.qn, .bf16, T * rh, hd, eps);
        const qrope = r.qn + hh.nope * 2;
        try x.mla.rope(x.r.s, .{ .x = qrope, .x_row = rh * hd, .x_head = hd, .out = qrope, .o_row = rh * hd, .o_head = hd }, T, rh, dd.pos, dd.freq, 1);
        try x.attn.attend(x.mla, x.r.s, r.qn, dd.store, dd.tok, dd.cnt, dd.sinks + i * rh * 4, r.parts, r.o, .{ .rows = T, .heads = rh, .w = kw_, .nch = nch_ }, sc);
    }
    // VHA's z over each rank's heads from 0, then the all-reduce: two fp32 values added (on the host: no order)
    try p.vhaZ(x, rk[0].o, dd.u, sp.zmid);
    try p.vhaZ(x, rk[1].o, dd.u + rh * vr * 2, sp.zhi);
    if (!no_reduce) try allReduce2(x, sp.zmid, sp.zhi, sp.zall, T * hd * vr);
    // each rank on to its wo_b half, from the summed z (from its own under `no_reduce`)
    for (rk, 0..) |r, i| {
        const zs = if (!no_reduce) sp.zall else if (i == 0) sp.zmid else sp.zhi;
        try p.vhaOut(x, r.o, dd.v + i * rh * vr * 2, zs, r.ov);
        try p.invTurn(x, r.ov, dd.freq, dd.pos, r.oi);
        for (0..rg) |gl| {
            try x.mm(r.oi + gl * (heads / groups) * hd * 2, rh * hd, ww.wa[i * rg + gl], r.zt, .bf16);
            try x.copy2d(r.zt, o_lora * 2, r.z + gl * o_lora * 2, rg * o_lora * 2, o_lora * 2, T);
        }
        try x.mm(dd.qrn, q_lora, r.gate, r.g, .bf16);
        try x.hca.outGate(x.r.s, r.z, r.g, r.y, T * rg * o_lora);
        try x.mm(r.y, rg * o_lora, ww.wb[i], sp.halves + i * T * hidden * 4, .f32);
    }
    // the halves added: the all-reduce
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

    const w = try ref.Weights.make(a);
    var prng = std.Random.DefaultPrng.init(0x4c31_4843);
    const h = try a.alloc(u16, T * hidden);
    // unit variance, as mHC pre's normed rows
    for (h) |*v| v.* = c.toBf16((prng.random().float(f32) * 2 - 1) * std.math.sqrt(3.0));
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
    std.debug.print("control, each rank's outputs from its own z (no all-reduce): {d} of {d} bf16 outputs differ\n", .{ ctl, T * hidden });
    try check.expect(ctl > 0, "ernie5_5-layer-hca: the control (no all-reduce of z) matched the unsplit run", .{});

    const want = try ref.reference(a, &w, h, &freq, scale);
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
    check.pass("ernie5_5-layer-hca: {d} tokens, two passes byte-identical, all finite; split on two virtual ranks byte-identical in out and six stages, its control (no all-reduce of z) off in {d} outputs; against float64 at the vendor's roundings {d} of {d} bf16 outputs equal, |error| / row RMS mean {e:.3} max {e:.3}", .{ T, ctl, same, out.len, sum / @as(f64, @floatFromInt(out.len)), worst });
    try ref.stages(a, &w, &rig, d, h, &freq, scale);
}
