//! `ernie5_5-layer-hca`: an HCA block on 260 tokens, unsplit and on two ranks (bit for bit), against float64.
const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");
const ernie = @import("ernie5_5").hca_cuda;
const synth = @import("ernie5_5").synth;
const check = @import("check.zig");
const rig_ = @import("contract_rig.zig");
const ref = @import("ernie5_5_layer_hca_ref.zig");
const util = @import("ernie5_5_layer_util.zig");
const family = @import("ernie5_5_layer_hca_family.zig");
const fam = @import("ernie5_5");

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

/// A rank's work rows, as the family's split takes them.
fn rankBufs(r: Rank) fam.forward.HcaRankBufs {
    return .{ .q = r.q, .qn = r.qn, .o = r.o, .ov = r.ov, .oi = r.oi, .zt = r.zt, .z = r.z, .g = r.g, .y = r.y, .parts = r.parts };
}

/// The split run, the family's on the unsplit pass's shared rows (q_c, the store); `no_reduce` is the planted control.
fn splitPass(k: fam.forward.Kernels, x: fam.forward.SplitKernels, s: cuda.Stream, cfg: *const fam.config.Config, w: *const fam.weights.Hca, b: fam.forward.HcaBufs, rk: []const Rank, sb: fam.forward.SplitBufs, out: u64, l: fam.forward.Lists, no_reduce: bool) !void {
    for (rk, 0..) |r, i| try fam.forward.hcaRankFront(k, x, s, cfg, w, b, rankBufs(r), sb, i, T, l);
    if (!no_reduce) try fam.forward.sumZ(k, s, sb, T * hd * vr);
    for (rk, 0..) |r, i| try fam.forward.hcaRankBack(k, x, s, cfg, w, b, rankBufs(r), sb, if (no_reduce) sb.zparts + i * T * hd * vr * 4 else sb.zsum, i, T);
    try fam.forward.addRanks(k, s, cfg, sb, out, T);
    try s.synchronize();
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
    const sb: fam.forward.SplitBufs = .{ .zparts = try rig.output(2 * T * hd * vr * 4), .zsum = try rig.output(T * hd * vr * 4), .halves = try rig.output(2 * T * hidden * 4) };
    const split_out = try rig.output(T * hidden * 2);
    var most: usize = 0;
    for ([_]cuda.qmmf.Weight{ q_down, kv_w, q_up, wa[0], gate_w, wb[0], ckv, rk[0].q_up, rk[0].gate }) |x| most = @max(most, lane.partBytes(T, x));
    const part: u64 = if (most == 0) 0 else try rig.scratch(most);
    const scale: f32 = @floatCast(1 / @sqrt(@as(f64, hd)));

    // the unsplit pass: the family's forward (ernie5_5/forward.zig) over the T rows from position 0
    var problem: fam.config.Problem = .{};
    const cfg = try fam.config.parse(a, fam.load.config_edit.release_json, &problem);
    const fw: fam.weights.Hca = .{ .q_down = q_down, .kv = kv_w, .q_up = q_up, .wa = &wa, .gate = gate_w, .wb = wb, .q_up_ranks = .{ rk[0].q_up, rk[1].q_up }, .gate_ranks = .{ rk[0].gate, rk[1].gate }, .ckv = ckv, .q_norm = d.qn_w, .kv_norm = d.kvn_w, .c_norm = d.cn_w, .ape = d.ape, .sinks = d.sinks, .u = d.u, .v = d.v };
    const k: fam.forward.Kernels = .{ .d = gpu.d, .lane = &lane, .norms = &norms, .mla = &mla, .attn = &attn, .hca = &hk, .part = part };
    const bufs: fam.forward.HcaBufs = .{ .store = d.store, .st = d.st, .pos = d.pos, .block_pos = d.pos, .tok = d.tok, .cnt = d.cnt, .freq = d.freq, .qr = d.qr, .kv = d.kv, .qrn = d.qrn, .kvn = d.kvn, .q = d.q, .qn = d.qn, .o = d.o, .ov = d.ov, .oi = d.oi, .zt = d.zt, .z = d.z, .g = d.g, .y = d.y, .halves = d.halves, .parts = parts };
    const store: fam.state.Store = .{ .positions = T };
    try fam.forward.hcaAttention(k, rig.s, &cfg, &fw, store, bufs, d.h, d.out, 0, T, .{ .w = kw, .nch = nch });
    const first = try a.dupe(u8, try rig.bytes(d.out, T * hidden * 2));
    try fam.forward.hcaAttention(k, rig.s, &cfg, &fw, store, bufs, d.h, d.out, 0, T, .{ .w = kw, .nch = nch });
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
        const st = util.rowRms(v, x[2]);
        std.debug.print("rows' RMS {s}: min {e:.3} mean {e:.3} max {e:.3}\n", .{ x[0], st[0], st[1], st[2] });
    }
    const m = util.rowRms(out, hidden);
    std.debug.print("rows' RMS out: min {e:.3} mean {e:.3} max {e:.3}; {d} non-finite of {d}\n", .{ m[0], m[1], m[2], nonfinite, out.len });
    try check.expect(nonfinite == 0, "ernie5_5-layer-hca: {d} non-finite outputs", .{nonfinite});

    // the split run on two virtual ranks against the unsplit run, by stage, then its planted control
    const same_sk = cuda.qmmf.splitK(heads * hd, q_lora) == cuda.qmmf.splitK(rh * hd, q_lora) and
        cuda.qmmf.splitK(groups * o_lora, q_lora) == cuda.qmmf.splitK(rg * o_lora, q_lora);
    try check.expect(same_sk, "ernie5_5-layer-hca: a rank's q_up or gate rows change the split-K", .{});
    try splitPass(k, try fam.forward.splitKernels(&hk), rig.s, &cfg, &fw, bufs, &rk, sb, split_out, .{ .w = kw, .nch = nch }, false);
    var stage_diff: usize = 0;
    inline for (.{
        .{ "q", "qn", heads * hd, rh * hd },         .{ "attention", "o", heads * hd, rh * hd },  .{ "VHA", "ov", heads * hd, rh * hd },
        .{ "turn back", "oi", heads * hd, rh * hd }, .{ "z", "z", groups * o_lora, rg * o_lora }, .{ "y", "y", groups * o_lora, rg * o_lora },
    }) |st| {
        const full = try a.dupe(u8, try rig.bytes(@field(d, st[1]), T * st[2] * 2));
        var n: usize = 0;
        for (rk, 0..) |r, i| n += util.diffCols(full, try rig.bytes(@field(r, st[1]), T * st[3] * 2), T, st[2], st[3], i);
        std.debug.print("split {s}: {d} of {d} bf16 differ from the unsplit run\n", .{ st[0], n, T * st[2] });
        stage_diff += n;
    }
    const out_diff = util.diffCols(first, try rig.bytes(split_out, T * hidden * 2), T, hidden, hidden, 0);
    std.debug.print("split out: {d} of {d} bf16 differ from the unsplit run\n", .{ out_diff, T * hidden });
    try check.expect(out_diff == 0 and stage_diff == 0, "ernie5_5-layer-hca: the split run differs: out {d}, stages {d}", .{ out_diff, stage_diff });
    try splitPass(k, try fam.forward.splitKernels(&hk), rig.s, &cfg, &fw, bufs, &rk, sb, split_out, .{ .w = kw, .nch = nch }, true);
    const ctl = util.diffCols(first, try rig.bytes(split_out, T * hidden * 2), T, hidden, hidden, 0);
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

    // the forward again on fresh state: whole, in chunks across both block ends, row by row and 60 rows at a time
    // (the last two on rings), against the pass
    const cuts = try family.compare(&rig, a, k, &fw, .{ .h = d.h, .freq = d.freq, .rows = T, .w = kw, .nch = nch }, first);
    std.debug.print("the forward on fresh state against the pass: {d}, {d}, {d} and {d} of {d} bf16 outputs differ whole, in chunks, row by row and 60 rows at a time\n", .{ cuts[0], cuts[1], cuts[2], cuts[3], T * hidden });
    try check.expect(cuts[0] == 0 and cuts[1] == 0 and cuts[2] == 0 and cuts[3] == 0, "ernie5_5-layer-hca: the forward in chunks or rows differs from the pass", .{});
}
