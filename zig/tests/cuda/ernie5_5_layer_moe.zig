//! `ernie5_5-layer-moe`: a latent MoE half with mHC on 260 tokens, unsplit and on two ranks (bit for bit), vs float64.
const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");
const mhc_ = @import("ernie5_5").mhc_cuda;
const moe_ = @import("ernie5_5").moe_cuda;
const fam = @import("ernie5_5");
const check = @import("check.zig");
const rig_ = @import("contract_rig.zig");
const ref = @import("ernie5_5_layer_moe_ref.zig");
const stages = @import("ernie5_5_layer_moe_stages.zig");
const util = @import("ernie5_5_layer_util.zig");

const c = core.contract.spec;
const ex_ = cuda.experts;
const grouped = cuda.grouped;
const T = ref.T;
const hidden = ref.hidden;
const wide = ref.wide;
const latent = ref.latent;
const inter = ref.inter;
const experts = ref.experts;
const own = ref.own;
const topk = ref.topk;
const pairs = ref.pairs;
/// A rank's shared-expert columns at world 2, and the experts' prompt tile.
const half = inter / 2;
const tile = ex_.promptTile(.mxfp4);

/// The gate's own kernels on the rig's stream: mHC, and the lane and norms for a control's fp32 fc2.
const Device = struct {
    r: *rig_.Rig,
    lane: *const cuda.qmmf.Lane,
    norms: *const cuda.norms.Norms,
    mhc: *const mhc_.Mhc,
    part: u64,

    fn mm(x: Device, in: u64, ldx: usize, w: cuda.qmmf.Weight, y: u64, out: cuda.qmmf.Out) !void {
        try x.lane.matmulOut(x.r.s, in, ldx, T, w, y, out, x.part);
    }
};

fn owner(e: i32) usize {
    return @intCast(@divTrunc(e, own));
}

/// Device int32 values, copied into an aligned slice.
fn i32s(a: std.mem.Allocator, bytes: []const u8) ![]i32 {
    const out = try a.alloc(i32, bytes.len / 4);
    @memcpy(std.mem.sliceAsBytes(out), bytes);
    return out;
}

/// Rank r of the split run: the replicated head, its experts on remapped picks, its shared-expert columns.
const Rank = struct {
    post: u64,
    comb: u64,
    h: u64,
    logits: u64,
    ids: u64,
    wts: u64,
    lat: u64,
    own: u64,
    up: u64,
    y: u64,
    rsum: u64,
    ln: u64,
    pair: u64,
    sg: u64,
    su: u64,
    sa: u64,
    ffn: u64,
    out: u64,
    plan: grouped.Plan,
};

/// The planted controls: routed partials not summed, the latent norm on each partial, the router's bias left out.
const Ctl = enum { none, no_reduce, norm_first, no_bias };

/// The family's MoE (ernie5_5/forward.zig) on the gate's modules, the release config and the gate's weights.
const Fam = struct { k: fam.forward.Kernels, x: fam.forward.MoeKernels, c: *const fam.config.Config, w: *const fam.weights.Moe };

/// A run's rows as the family's MoE buffers; the ranks share the halves, the weights' masks and the host rows.
fn moeBufs(o: anytype, dd: anytype, halves: u64, shalves: u64) fam.forward.MoeBufs {
    return .{ .logits = o.logits, .ids = o.ids, .wts = o.wts, .own = o.own, .wm = dd.wm, .lat = o.lat, .up = o.up, .y = o.y, .halves = halves, .rsum = o.rsum, .ln = o.ln, .pair = o.pair, .sg = o.sg, .su = o.su, .sa = o.sa, .shalves = shalves, .ones = dd.ones, .plan = o.plan };
}

/// mHC post on o's feed-forward out.
fn post(x: Device, dd: anytype, o: anytype) !void {
    try x.mhc.postSide(x.r.s, o.ffn, dd.x, o.post, o.comb, o.out, .{ .rows = T });
    try x.r.s.synchronize();
}

/// The unsplit pass: mHC pre, the family's MoE half, mHC post.
fn pass(x: Device, f: Fam, dd: anytype) !void {
    try x.mhc.pre(x.r.s, dd.x, dd.fnw, dd.sc, dd.base, dd.hcw, dd.post, dd.comb, dd.h, .{ .rows = T }, ref.params);
    try fam.forward.moeFfn(f.k, f.x, x.r.s, f.c, f.w, moeBufs(dd, dd, dd.halves, dd.shalves), dd.h, dd.ffn, T);
    try post(x, dd, dd);
}

/// The family's split at world 2 on two virtual ranks; `ctl` plants one, a rank's halves alone or the bias zeroed.
fn splitPass(x: Device, f: Fam, dd: anytype, rk: []const Rank, sp: anytype, ctl: Ctl) !void {
    const s = x.r.s;
    const alone = ctl == .no_reduce or ctl == .norm_first;
    var nb = f.w.*;
    nb.bias = dd.zbias;
    const w = if (ctl == .no_bias) &nb else f.w;
    const part = 2 * T * latent * 4;
    if (alone) try x.r.zero(sp.alone, 2 * part);
    var b: [2]fam.forward.MoeBufs = undefined;
    for (rk, &b, 0..) |r, *bi, i| bi.* = moeBufs(r, dd, if (alone) sp.alone + i * part else sp.halves, sp.shalves);
    for (rk, b, 0..) |r, bi, i| {
        try x.mhc.pre(s, dd.x, dd.fnw, dd.sc, dd.base, dd.hcw, r.post, r.comb, r.h, .{ .rows = T }, ref.params);
        try fam.forward.moeShared(f.k, f.x, s, f.c, w, bi, r.h, T);
        try fam.forward.moeRank(f.k, f.x, s, f.c, w, bi, i, T);
    }
    for (rk, b, 0..) |r, bi, i| {
        if (ctl == .norm_first) {
            try util.addHalves(x.r, x.lane, bi.halves, r.rsum, T * latent);
            try x.norms.rms(s, r.rsum, .bf16, dd.ln_w, r.ln, .bf16, T, latent, ref.eps);
            try x.mm(r.ln, latent, w.fc2, sp.fhalves + i * T * hidden * 4, .f32);
        } else try fam.forward.moeBack(f.k, s, f.c, w, bi, T);
        try fam.forward.moeSharedRank(f.k, s, f.c, w, bi, r.h, i, T);
    }
    for (rk, b) |r, bi| {
        if (ctl == .norm_first) try util.addHalves(x.r, x.lane, sp.fhalves, r.pair, T * hidden);
        try fam.forward.moeFinish(f.k, f.x, s, f.c, bi, r.ffn, T);
        try post(x, dd, r);
    }
}

/// Each virtual rank finishing its own rows (moe_local), the exchange a copy; `wrong` sends each the other's rows.
fn rowPass(x: Device, f: Fam, dd: anytype, rk: []const Rank, sp: anytype, wrong: bool) !void {
    const s = x.r.s;
    var b: [2]fam.forward.MoeBufs = undefined;
    var w: [2]fam.moe_local.Wire = undefined;
    for (rk, &b, &w, 0..) |r, *bi, *wi, i| {
        bi.* = moeBufs(r, dd, sp.alone + i * 2 * T * latent * 4, sp.shalves);
        wi.* = .{ .rank = i, .world = 2, .rows = T / 2, .total = T, .latent = latent };
        try x.mhc.pre(s, dd.x, dd.fnw, dd.sc, dd.base, dd.hcw, r.post, r.comb, r.h, .{ .rows = T }, ref.params);
        try fam.forward.moeShared(f.k, f.x, s, f.c, f.w, bi.*, r.h, T);
        try fam.moe_local.parts(f.x, s, f.c, f.w, bi.*, wi.*);
    }
    const len = w[0].count() * 4;
    for (0..2) |i| {
        const o = 1 - i;
        const from = if (wrong) w[o].own(b[o].halves, o) else w[o].out(b[o].halves, i);
        try f.k.copy2d(s, from, len, w[i].own(b[i].halves, o), len, len, 1);
    }
    for (rk, b, 0..) |r, bi, i| {
        const p = try fam.hca_rows.plan(T, fam.hca_cuda.hca.window, i);
        try fam.moe_local.finish(f.k, f.x, s, f.c, f.w, bi, r.h, r.ffn, p);
    }
    try s.synchronize();
}

/// The bf16 of both ranks' own rows after rowPass that differ from the unsplit run's `full`.
fn rowDiff(x: Device, full: []const u8, rk: []const Rank) !usize {
    var n: usize = 0;
    const len = full.len / 2;
    for (rk, 0..) |r, i| n += diffElems(full[i * len ..][0..len], try x.r.bytes(r.ffn + i * len, len), 2);
    return n;
}

/// Elements of `size` bytes that differ between a and b.
fn diffElems(a: []const u8, b: []const u8, size: usize) usize {
    var n: usize = 0;
    var k: usize = 0;
    while (k < a.len) : (k += size) n += @intFromBool(!std.mem.eql(u8, a[k..][0..size], b[k..][0..size]));
    return n;
}

/// Elements of rank i's owned pair rows (`width` of `size` bytes) that differ from the unsplit run's.
fn diffPairs(full: []const u8, part: []const u8, ids: []const i32, i: usize, width: usize, size: usize) usize {
    var n: usize = 0;
    for (ids, 0..) |e, p| if (owner(e) == i) {
        const at = p * width * size;
        n += diffElems(full[at..][0 .. width * size], part[at..][0 .. width * size], size);
    };
    return n;
}

/// The device buffers of the 512 experts: up codes and scales ([E][2][NI][..], gate first), down codes and scales.
const Bank = struct {
    b: [4]cuda.DeviceBuffer,

    /// Every expert filled by name one matrix at a time, its scales checked, uploaded at its place.
    fn make(d: *const cuda.Driver, a: std.mem.Allocator) !Bank {
        const sizes = [4]usize{ experts * 2 * ref.mat_codes, experts * 2 * ref.mat_scales, experts * ref.mat_codes, experts * ref.mat_scales };
        var x: Bank = .{ .b = undefined };
        var made: usize = 0;
        errdefer for (x.b[0..made]) |*b| b.free();
        for (&x.b, sizes) |*b, n| {
            b.* = try cuda.DeviceBuffer.alloc(d, n);
            made += 1;
        }
        const codes = try a.alloc(u8, ref.mat_codes);
        defer a.free(codes);
        const scales = try a.alloc(u8, ref.mat_scales);
        defer a.free(scales);
        for (0..experts) |e| for ([3]ref.Mat{ .w1, .w3, .w2 }, [3]usize{ 2 * e, 2 * e + 1, e }, [3]usize{ 0, 0, 2 }) |m, at, bi| {
            try ref.expertFill(e, m, codes, scales);
            try ex_.Mxfp4Experts.checkScales(scales);
            try x.b[bi].upload(at * ref.mat_codes, codes);
            try x.b[bi + 1].upload(at * ref.mat_scales, scales);
        };
        return x;
    }

    fn free(x: *Bank) void {
        for (&x.b) |*b| b.free();
    }
};

/// A plan's scratch over `count` experts (the wide path: more than 1,024 pairs).
fn planOf(rig: *rig_.Rig, count: usize) !grouped.Plan {
    const bound = grouped.maxItems(pairs, count, tile);
    return .{ .members = try rig.scratch(pairs * 4), .items = try rig.scratch(bound * 12), .counts = try rig.scratch(8), .rank = try rig.scratch(pairs * 4), .hist = try rig.scratch((pairs + 1023) / 1024 * count * 4) };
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
    var mk = try mhc_.Mhc.load(gpu.d);
    defer mk.unload();
    var moe = try moe_.Moe.load(gpu.d);
    defer moe.unload();
    var glue = try cuda.moe_glue.MoeGlue.load(gpu.d);
    defer glue.unload();
    var act = try cuda.act_rows.ActRows.load(gpu.d);
    defer act.unload();
    var mx = try ex_.Mxfp4Experts.load(gpu.d, @intCast(try gpu.ctx.attribute(.multiprocessor_count)));
    defer mx.unload();
    var emod = try cuda.Module.load(gpu.d, cuda.kernels.experts);
    defer emod.unload();
    // the family's kernels take MLA and HCA's modules; the MoE half launches neither
    var mla = try cuda.mla.Mla.load(gpu.d);
    defer mla.unload();
    var hk = try fam.hca_cuda.Hca.load(gpu.d);
    defer hk.unload();
    var bank = try Bank.make(gpu.d, gpu.gpa);
    defer bank.free();

    const w = try ref.Weights.make(a);
    var prng = std.Random.DefaultPrng.init(0x4c33_4d4f);
    const xs = try a.alloc(u16, T * wide);
    for (xs) |*v| v.* = c.toBf16((prng.random().float(f32) * 2 - 1) * std.math.sqrt(3.0)); // unit variance
    const f32s = struct {
        fn of(al: std.mem.Allocator, v: []const u16) ![]f32 {
            const out = try al.alloc(f32, v.len);
            for (out, v) |*o, b| o.* = c.fromBf16(b);
            return out;
        }
    };

    // weights on the device: a rank's shared gate and up keep the unsplit weight's K slices, as the DSA test's q_b
    const s_gate = try w.s_gate.upload(&rig, a, 0, inter, 0, hidden);
    const s_up = try w.s_up.upload(&rig, a, 0, inter, 0, hidden);
    var s_down: [2]cuda.qmmf.Weight = undefined; // rank r's inputs: columns half r ..
    var r_gate: [2]cuda.qmmf.Weight = undefined;
    var r_up: [2]cuda.qmmf.Weight = undefined;
    for (0..2) |i| {
        s_down[i] = try w.s_down.upload(&rig, a, 0, hidden, i * half, half);
        r_gate[i] = try cuda.qmmf.pinned(try w.s_gate.upload(&rig, a, i * half, half, 0, hidden), cuda.qmmf.slices(s_gate));
        r_up[i] = try cuda.qmmf.pinned(try w.s_up.upload(&rig, a, i * half, half, 0, hidden), cuda.qmmf.slices(s_up));
    }
    const ww = .{
        .router = try util.bf16Weight(&rig, a, w.router, 2 * experts, hidden),
        .fc1 = try w.fc1.upload(&rig, a, 0, latent, 0, hidden),
        .fc2 = try w.fc2.upload(&rig, a, 0, hidden, 0, latent),
        .s_gate = s_gate,
        .s_up = s_up,
        .s_down = s_down,
        .r_gate = r_gate,
        .r_up = r_up,
    };
    const zeros: [experts]f32 = @splat(0);
    const ones = [2]f32{ 1, 1 };
    const d = .{
        .x = try rig.input(std.mem.sliceAsBytes(xs)),
        .fnw = try rig.input(std.mem.sliceAsBytes(w.fnw)),
        .sc = try rig.input(std.mem.sliceAsBytes(&w.scale)),
        .base = try rig.input(std.mem.sliceAsBytes(&w.base)),
        .hcw = try rig.input(std.mem.sliceAsBytes(w.hc_norm)),
        .bias = try rig.input(std.mem.sliceAsBytes(w.bias)),
        .zbias = try rig.input(std.mem.sliceAsBytes(&zeros)),
        .rscale = try rig.input(std.mem.sliceAsBytes(w.rscale)),
        .ln_w = try rig.input(std.mem.sliceAsBytes(try f32s.of(a, w.latent_norm))),
        .ones = try rig.input(std.mem.sliceAsBytes(&ones)),
        .post = try rig.output(T * 4 * 4),
        .comb = try rig.output(T * 16 * 4),
        .h = try rig.output(T * hidden * 2),
        .logits = try rig.output(T * 2 * experts * 4),
        .ids = try rig.output(pairs * 4),
        .wts = try rig.output(pairs * 4),
        .lat = try rig.output(T * latent * 2),
        .own = try rig.scratch(pairs * 4),
        .up = try rig.output(pairs * inter * 2),
        .y = try rig.output(pairs * latent * 4),
        .wm = try rig.scratch(2 * pairs * 4),
        .halves = try rig.output(2 * T * latent * 4),
        .rsum = try rig.output(T * latent * 2),
        .ln = try rig.output(T * latent * 2),
        .pair = try rig.output(2 * T * hidden * 2),
        .sg = try rig.output(T * inter * 2),
        .su = try rig.output(T * inter * 2),
        .sa = try rig.output(T * inter * 2),
        .shalves = try rig.output(2 * T * hidden * 4),
        .ffn = try rig.output(T * hidden * 2),
        .out = try rig.output(T * wide * 2),
        .plan = try planOf(&rig, experts),
    };
    // the split run's buffers, apart from the unsplit run's and all 0xff (an element it does not write reads as NaN)
    var rk: [2]Rank = undefined;
    for (&rk) |*r| {
        r.* = .{
            .post = try rig.output(T * 4 * 4),
            .comb = try rig.output(T * 16 * 4),
            .h = try rig.output(T * hidden * 2),
            .logits = try rig.output(T * 2 * experts * 4),
            .ids = try rig.output(pairs * 4),
            .wts = try rig.output(pairs * 4),
            .lat = try rig.output(T * latent * 2),
            .own = try rig.output(pairs * 4),
            .up = try rig.output(pairs * inter * 2),
            .y = try rig.output(pairs * latent * 4),
            .rsum = try rig.output(T * latent * 2),
            .ln = try rig.output(T * latent * 2),
            .pair = try rig.output(2 * T * hidden * 2),
            .sg = try rig.output(T * half * 2),
            .su = try rig.output(T * half * 2),
            .sa = try rig.output(T * half * 2),
            .ffn = try rig.output(T * hidden * 2),
            .out = try rig.output(T * wide * 2),
            .plan = try planOf(&rig, own),
        };
    }
    const sp = .{ .halves = try rig.output(2 * T * latent * 4), .shalves = try rig.output(2 * T * hidden * 4), .fhalves = try rig.output(2 * T * hidden * 4), .alone = try rig.output(2 * 2 * T * latent * 4) };
    var most: usize = 0;
    for ([_]cuda.qmmf.Weight{ ww.router, ww.fc1, ww.fc2, s_gate, s_up, s_down[0], r_gate[0], r_up[0] }) |x| most = @max(most, lane.partBytes(T, x));
    const dev: Device = .{ .r = &rig, .lane = &lane, .norms = &norms, .mhc = &mk, .part = if (most == 0) 0 else try rig.scratch(most) };
    var problem: fam.config.Problem = .{};
    const cfg = try fam.config.parse(a, fam.load.config_edit.release_json, &problem);
    const mo = cfg.moe;
    try check.expect(mo.experts == experts and mo.topk == topk and mo.latent == latent and mo.inter == inter and cfg.hidden == hidden and cfg.situ_beta == ref.beta and cfg.situ_linear_beta == ref.lin and @as(f32, @floatCast(cfg.eps)) == ref.eps, "ernie5_5-layer-moe: the release config's MoE is not the gate's", .{});
    const fw: fam.weights.Moe = .{ .router = ww.router, .bias = d.bias, .rscale = d.rscale, .fc1 = ww.fc1, .fc2 = ww.fc2, .latent_norm = d.ln_w, .s_gate = s_gate, .s_up = s_up, .s_down = s_down, .s_gate_ranks = r_gate, .s_up_ranks = r_up, .experts = .{ bank.b[0].ptr, bank.b[1].ptr, bank.b[2].ptr, bank.b[3].ptr } };
    const f: Fam = .{ .k = .{ .d = gpu.d, .lane = &lane, .norms = &norms, .mla = &mla, .act = &act, .mhc = &mk, .hca = &hk, .part = dev.part }, .x = .{ .moe = &moe, .glue = &glue, .ex = .{ .mxfp4 = &mx }, .plan = try grouped.Router.resolve(emod) }, .c = &cfg, .w = &fw };

    // the unsplit pass twice: the same bytes, all finite
    try pass(dev, f, d);
    const first = try a.dupe(u8, try rig.bytes(d.out, T * wide * 2));
    try pass(dev, f, d);
    try check.expect(std.mem.eql(u8, first, try rig.bytes(d.out, T * wide * 2)), "ernie5_5-layer-moe: two passes differ", .{});
    const out = std.mem.bytesAsSlice(u16, first);
    var nonfinite: usize = 0;
    for (out) |v| nonfinite += @intFromBool(!std.math.isFinite(ref.bf(v)));
    for ([_]struct { []const u8, u64, usize, usize }{
        .{ "h", d.h, hidden, T * hidden },            .{ "fc1", d.lat, latent, T * latent },  .{ "routed sum", d.rsum, latent, T * latent },
        .{ "latent norm", d.ln, latent, T * latent }, .{ "fc2", d.pair, hidden, T * hidden }, .{ "shared", d.pair + T * hidden * 2, hidden, T * hidden },
        .{ "sum", d.ffn, hidden, T * hidden },
    }) |x| {
        const st = util.rowRms(std.mem.bytesAsSlice(u16, try a.dupe(u8, try rig.bytes(x[1], x[3] * 2))), x[2]);
        std.debug.print("rows' RMS {s}: min {e:.3} mean {e:.3} max {e:.3}\n", .{ x[0], st[0], st[1], st[2] });
    }
    const m = util.rowRms(out, hidden);
    std.debug.print("rows' RMS out (a stream): min {e:.3} mean {e:.3} max {e:.3}; {d} non-finite of {d}\n", .{ m[0], m[1], m[2], nonfinite, out.len });
    try check.expect(nonfinite == 0, "ernie5_5-layer-moe: {d} non-finite outputs", .{nonfinite});
    // the picks over the ranks: both own some, and how many rows reach both
    const ids = try i32s(a, try rig.bytes(d.ids, pairs * 4));
    var per: [2]usize = .{ 0, 0 };
    var both: usize = 0;
    for (0..T) |t| {
        var seen: [2]bool = .{ false, false };
        for (ids[t * topk ..][0..topk]) |e| {
            per[owner(e)] += 1;
            seen[owner(e)] = true;
        }
        both += @intFromBool(seen[0] and seen[1]);
    }
    std.debug.print("picks: rank 0 owns {d}, rank 1 {d} of {d}; {d} of {d} rows reach both\n", .{ per[0], per[1], pairs, both, T });
    try check.expect(per[0] > 0 and per[1] > 0, "ernie5_5-layer-moe: a rank owns no picks ({d}, {d})", .{ per[0], per[1] });

    // the split run on two virtual ranks against the unsplit run, by stage, then its planted controls
    var same_sk = true;
    for (0..2) |i| same_sk = same_sk and cuda.qmmf.slices(r_gate[i]) == cuda.qmmf.slices(s_gate) and cuda.qmmf.slices(r_up[i]) == cuda.qmmf.slices(s_up);
    try check.expect(same_sk, "ernie5_5-layer-moe: a rank's shared gate or up slices K unlike the unsplit weight", .{});
    try splitPass(dev, f, d, &rk, sp, .none);
    var stage_diff: usize = 0;
    inline for (.{
        .{ "post", "post", T * 4, 4 },                    .{ "comb", "comb", T * 16, 4 },           .{ "logits", "logits", T * 2 * experts, 4 },
        .{ "picks", "ids", pairs, 4 },                    .{ "weights", "wts", pairs, 4 },          .{ "h", "h", T * hidden, 2 },
        .{ "fc1", "lat", T * latent, 2 },                 .{ "routed sum", "rsum", T * latent, 2 }, .{ "latent norm", "ln", T * latent, 2 },
        .{ "fc2 and shared", "pair", 2 * T * hidden, 2 }, .{ "sum", "ffn", T * hidden, 2 },         .{ "mHC post", "out", T * wide, 2 },
    }) |st| {
        const full = try a.dupe(u8, try rig.bytes(@field(d, st[1]), st[2] * st[3]));
        var n: usize = 0;
        for (rk) |r| n += diffElems(full, try rig.bytes(@field(r, st[1]), st[2] * st[3]), st[3]);
        std.debug.print("split {s}: {d} of {d} values (both ranks) differ from the unsplit run\n", .{ st[0], n, 2 * st[2] });
        stage_diff += n;
    }
    inline for (.{ .{ "experts' up", "up", inter, 2 }, .{ "experts' down", "y", latent, 4 } }) |st| {
        const full = try a.dupe(u8, try rig.bytes(@field(d, st[1]), pairs * st[2] * st[3]));
        var n: usize = 0;
        for (rk, 0..) |r, i| n += diffPairs(full, try rig.bytes(@field(r, st[1]), pairs * st[2] * st[3]), ids, i, st[2], st[3]);
        std.debug.print("split {s}: {d} of {d} values of the owned pairs differ from the unsplit run\n", .{ st[0], n, pairs * st[2] });
        stage_diff += n;
    }
    inline for (.{ .{ "shared gate", "sg" }, .{ "shared up", "su" }, .{ "shared SiTU", "sa" } }) |st| {
        const full = try a.dupe(u8, try rig.bytes(@field(d, st[1]), T * inter * 2));
        var n: usize = 0;
        for (rk, 0..) |r, i| n += util.diffCols(full, try rig.bytes(@field(r, st[1]), T * half * 2), T, inter, half, i);
        std.debug.print("split {s}: {d} of {d} bf16 differ from the unsplit run\n", .{ st[0], n, T * inter });
        stage_diff += n;
    }
    var out_diff: usize = 0;
    for (rk) |r| out_diff += util.diffCols(first, try rig.bytes(r.out, T * wide * 2), T, wide, wide, 0);
    std.debug.print("split out: {d} of {d} bf16 (both ranks) differ from the unsplit run\n", .{ out_diff, 2 * T * wide });
    try check.expect(out_diff == 0 and stage_diff == 0, "ernie5_5-layer-moe: the split run differs: out {d}, stages {d}", .{ out_diff, stage_diff });
    // each rank finishing its own half of the rows from the partials the two trade
    const ffn = try a.dupe(u8, try rig.bytes(d.ffn, T * hidden * 2));
    try rowPass(dev, f, d, &rk, sp, false);
    const row_diff = try rowDiff(dev, ffn, &rk);
    std.debug.print("rows split: {d} of {d} bf16 differ from the unsplit run\n", .{ row_diff, T * hidden });
    try check.expect(row_diff == 0, "ernie5_5-layer-moe: the rows' split differs: {d}", .{row_diff});
    try rowPass(dev, f, d, &rk, sp, true);
    try check.expect(try rowDiff(dev, ffn, &rk) > 0, "ernie5_5-layer-moe: the control (the other rank's rows sent) matched the unsplit run", .{});
    const names = [_][]const u8{ "", "each rank's routed partial alone (no all-reduce)", "the latent norm and fc2 on each partial, then summed", "the router's top-k without the bias" };
    var ctl: [3]usize = undefined;
    for ([_]Ctl{ .no_reduce, .norm_first, .no_bias }, &ctl) |k, *n| {
        try splitPass(dev, f, d, &rk, sp, k);
        n.* = util.diffCols(first, try rig.bytes(rk[0].out, T * wide * 2), T, wide, wide, 0);
        std.debug.print("control, {s}: {d} of {d} bf16 outputs of rank 0 differ\n", .{ names[@backingInt(k)], n.*, T * wide });
        try check.expect(n.* > 0, "ernie5_5-layer-moe: the control ({s}) matched the unsplit run", .{names[@backingInt(k)]});
    }

    // float64 at the chosen rows: the outputs, and each row's picks against float64's choice
    const want = try ref.reference(a, &w, xs);
    var same: usize = 0;
    var worst: f64 = 0;
    var sum: f64 = 0;
    var picks_same: usize = 0;
    for (ref.rows, 0..) |r, j| {
        const wr = want.out[j * wide ..][0..wide];
        var sq: f64 = 0;
        for (wr) |v| sq += v * v;
        const rr = @sqrt(sq / wide);
        for (out[r * wide ..][0..wide], wr) |g, v| {
            same += @intFromBool(c.toBf16(@floatCast(v)) == g);
            const e = @abs(ref.bf(g) - v) / rr;
            worst = @max(worst, e);
            sum += e;
        }
        var eq = true;
        for (ids[r * topk ..][0..topk], want.ids[j * topk ..][0..topk]) |g, e| eq = eq and g == @as(i32, @intCast(e));
        picks_same += @intFromBool(eq);
        if (!eq) std.debug.print("float64 row {d}: picks differ; float64's last pick ranks {e:.3} above its best unpicked\n", .{ r, want.margin[j] });
    }
    const total = ref.rows.len * wide;
    std.debug.print("float64 at {d} rows: {d} of {d} rows' picks equal float64's choice\n", .{ ref.rows.len, picks_same, ref.rows.len });
    try stages.run(a, &w, &rig, d, xs);

    check.pass("ernie5_5-layer-moe: {d} tokens, two passes byte-identical, all finite; split on two virtual ranks (experts by owner, {d} and {d} picks; shared expert by columns) byte-identical in out and 17 stages, its controls (no all-reduce, norm before the sum, no router bias) off in {d}, {d}, {d} outputs; against float64 at the vendor's roundings at {d} rows, {d} of {d} bf16 outputs equal, |error| / row RMS mean {e:.3} max {e:.3}, {d} of {d} rows' picks equal", .{ T, per[0], per[1], ctl[0], ctl[1], ctl[2], ref.rows.len, same, total, sum / @as(f64, @floatFromInt(total)), worst, picks_same, ref.rows.len });
}
