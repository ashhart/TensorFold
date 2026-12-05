//! `ernie5_5-layer-moe`: a latent MoE half with mHC on 260 tokens, unsplit and on two ranks (bit for bit), vs float64.
const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");
const mhc_ = @import("ernie5_5_mhc_cuda");
const moe_ = @import("ernie5_5_moe_cuda");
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

/// The kernels the half runs, on the rig's stream.
const Device = struct {
    r: *rig_.Rig,
    lane: *const cuda.qmmf.Lane,
    norms: *const cuda.norms.Norms,
    mhc: *const mhc_.Mhc,
    moe: *const moe_.Moe,
    glue: *const cuda.moe_glue.MoeGlue,
    act: *const cuda.act_rows.ActRows,
    ex: ex_.Grouped,
    plan: grouped.Router,
    part: u64,

    fn mm(x: Device, in: u64, ldx: usize, w: cuda.qmmf.Weight, y: u64, out: cuda.qmmf.Out) !void {
        try x.lane.matmulOut(x.r.s, in, ldx, T, w, y, out, x.part);
    }

    /// The plan over l's experts from `picks` (ids outside skipped), the up (SiTU) and the fp32 down into y.
    fn routed(x: Device, picks: u64, l: ex_.Layer, pl: grouped.Plan, lat: u64, up: u64, y: u64) !void {
        const items = grouped.maxItems(pairs, l.experts, tile);
        try x.plan.route(x.r.s, picks, pairs, l.experts, tile, pl);
        try x.ex.prompt(x.r.s, .up, .{ .x = lat, .stride = latent, .slots = topk }, l, pl, up, items, pairs, tile, -1);
        try x.ex.prompt(x.r.s, .down_f32, .{ .x = up, .stride = inter }, l, pl, y, items, pairs, tile, -1);
    }

    /// The shared expert's halves added into o.pair's slot 1, fc2 (slot 0) and it added in bf16, then mHC post.
    fn finish(x: Device, dd: anytype, o: anytype, shalves: u64) !void {
        try util.addHalves(x.r, x.lane, shalves, o.pair + T * hidden * 2, T * hidden);
        // the two slots weighted 1 in fp32, rounded once: torch's bf16 add of the routed and shared outputs
        try x.glue.combine(x.r.s, o.pair, .bf16, dd.ones, o.ffn, .bf16, 1, 2, T * hidden);
        try x.mhc.postSide(x.r.s, o.ffn, dd.x, o.post, o.comb, o.out, .{ .rows = T });
        try x.r.s.synchronize();
    }
};

/// mHC pre, the router's picks (scored with `bias`) and fc1 into o's buffers: the half's replicated head.
fn front(x: Device, dd: anytype, ww: anytype, o: anytype, bias: u64) !void {
    const s = x.r.s;
    try x.mhc.pre(s, dd.x, dd.fnw, dd.sc, dd.base, dd.hcw, o.post, o.comb, o.h, .{ .rows = T }, ref.params);
    try x.mm(o.h, hidden, ww.router, o.logits, .f32);
    try x.moe.picks(s, o.logits, bias, dd.rscale, o.ids, o.wts, .{ .rows = T });
    try x.mm(o.h, hidden, ww.fc1, o.lat, .bf16);
}

fn owner(e: i32) usize {
    return @intCast(@divTrunc(e, own));
}

/// Device int32 values, copied into an aligned slice.
fn i32s(a: std.mem.Allocator, bytes: []const u8) ![]i32 {
    const out = try a.alloc(i32, bytes.len / 4);
    @memcpy(std.mem.sliceAsBytes(out), bytes);
    return out;
}

/// Host bytes into a device buffer of the rig's, after the stream drains.
fn put(r: *rig_.Rig, ptr: u64, data: []const u8) !void {
    try r.s.synchronize();
    const b: cuda.DeviceBuffer = .{ .d = r.gpu.d, .ptr = ptr, .len = data.len, .borrowed = true };
    try b.upload(0, data);
}

/// The unsplit pass: every expert in one plan on the global picks, then each rank's slots summed (the rest weighted 0).
fn pass(x: Device, dd: anytype, ww: anytype) !void {
    const s = x.r.s;
    const gpa = x.r.gpu.gpa;
    try front(x, dd, ww, dd, dd.bias);
    try x.routed(dd.ids, ww.all, dd.plan, dd.lat, dd.up, dd.y);
    const ids = try i32s(gpa, try x.r.bytes(dd.ids, pairs * 4));
    defer gpa.free(ids);
    const wm = try gpa.alloc(f32, 2 * pairs);
    defer gpa.free(wm);
    @memcpy(std.mem.sliceAsBytes(wm[0..pairs]), try x.r.bytes(dd.wts, pairs * 4));
    for (ids, 0..) |e, p| {
        wm[pairs + p] = if (owner(e) == 1) wm[p] else 0;
        if (owner(e) != 0) wm[p] = 0;
    }
    try put(x.r, dd.wm, std.mem.sliceAsBytes(wm));
    for (0..2) |i| try x.glue.combine(s, dd.y, .f32, dd.wm + i * pairs * 4, dd.halves + i * T * latent * 4, .f32, T, topk, latent);
    try util.addHalves(x.r, x.lane, dd.halves, dd.rsum, T * latent);
    try x.norms.rms(s, dd.rsum, .bf16, dd.ln_w, dd.ln, .bf16, T, latent, ref.eps);
    try x.mm(dd.ln, latent, ww.fc2, dd.pair, .bf16);
    // the shared expert: every column at once, its down as the ranks' two input halves in fp32
    try x.mm(dd.h, hidden, ww.s_gate, dd.sg, .bf16);
    try x.mm(dd.h, hidden, ww.s_up, dd.su, .bf16);
    try x.act.situ(s, dd.sg, inter, dd.su, inter, dd.sa, null, T, inter, ref.beta, ref.lin);
    for (ww.s_down, 0..) |wd, i| try x.mm(dd.sa + i * half * 2, inter, wd, dd.shalves + i * T * hidden * 4, .f32);
    try x.finish(dd, dd, dd.shalves);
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

/// The decided split at world 2: experts by owner, shared expert by columns, the rest replicated; `ctl` plants one.
fn splitPass(x: Device, dd: anytype, ww: anytype, rk: []const Rank, sp: anytype, ctl: Ctl) !void {
    const s = x.r.s;
    const gpa = x.r.gpu.gpa;
    const alone = ctl == .no_reduce or ctl == .norm_first;
    for (rk, 0..) |r, i| {
        try front(x, dd, ww, r, if (ctl == .no_bias) dd.zbias else dd.bias);
        // its picks as its experts' ids (others -1), its pairs' y from 0, all ten slots summed (the rest add 0)
        const ids = try i32s(gpa, try x.r.bytes(r.ids, pairs * 4));
        defer gpa.free(ids);
        for (ids) |*e| e.* = if (owner(e.*) == i) e.* - @as(i32, @intCast(i * own)) else -1;
        try put(x.r, r.own, std.mem.sliceAsBytes(ids));
        try x.r.zero(r.y, pairs * latent * 4);
        try x.routed(r.own, ww.view[i], r.plan, r.lat, r.up, r.y);
        if (alone) try x.glue.combine(s, r.y, .f32, r.wts, r.rsum, .bf16, T, topk, latent) // its own partial, rounded
        else try x.glue.combine(s, r.y, .f32, r.wts, sp.halves + i * T * latent * 4, .f32, T, topk, latent);
    }
    for (rk, 0..) |r, i| {
        if (!alone) try util.addHalves(x.r, x.lane, sp.halves, r.rsum, T * latent);
        try x.norms.rms(s, r.rsum, .bf16, dd.ln_w, r.ln, .bf16, T, latent, ref.eps);
        try x.mm(r.ln, latent, ww.fc2, if (ctl == .norm_first) sp.fhalves + i * T * hidden * 4 else r.pair, if (ctl == .norm_first) .f32 else .bf16);
        try x.mm(r.h, hidden, ww.r_gate[i], r.sg, .bf16);
        try x.mm(r.h, hidden, ww.r_up[i], r.su, .bf16);
        try x.act.situ(s, r.sg, half, r.su, half, r.sa, null, T, half, ref.beta, ref.lin);
        try x.mm(r.sa, half, ww.s_down[i], sp.shalves + i * T * hidden * 4, .f32);
    }
    for (rk) |r| {
        if (ctl == .norm_first) try util.addHalves(x.r, x.lane, sp.fhalves, r.pair, T * hidden);
        try x.finish(dd, r, sp.shalves);
    }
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

    /// The layer view of experts [first, first + count): pointers offset to them, ids 0 .. count - 1.
    fn view(x: Bank, first: usize, count: usize) ex_.Layer {
        return .{ .format = .mxfp4, .up = x.b[0].ptr + first * 2 * ref.mat_codes, .up_scale = x.b[1].ptr + first * 2 * ref.mat_scales, .down = x.b[2].ptr + first * ref.mat_codes, .down_scale = x.b[3].ptr + first * ref.mat_scales, .width = inter, .dims = latent, .experts = count, .situ = .{ ref.beta, ref.lin } };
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
        .all = bank.view(0, experts),
        .view = [2]ex_.Layer{ bank.view(0, own), bank.view(own, own) },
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
    const sp = .{ .halves = try rig.output(2 * T * latent * 4), .shalves = try rig.output(2 * T * hidden * 4), .fhalves = try rig.output(2 * T * hidden * 4) };
    var most: usize = 0;
    for ([_]cuda.qmmf.Weight{ ww.router, ww.fc1, ww.fc2, s_gate, s_up, s_down[0], r_gate[0], r_up[0] }) |x| most = @max(most, lane.partBytes(T, x));
    const dev: Device = .{ .r = &rig, .lane = &lane, .norms = &norms, .mhc = &mk, .moe = &moe, .glue = &glue, .act = &act, .ex = .{ .mxfp4 = &mx }, .plan = try grouped.Router.resolve(emod), .part = if (most == 0) 0 else try rig.scratch(most) };

    // the unsplit pass twice: the same bytes, all finite
    try pass(dev, d, ww);
    const first = try a.dupe(u8, try rig.bytes(d.out, T * wide * 2));
    try pass(dev, d, ww);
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
    try splitPass(dev, d, ww, &rk, sp, .none);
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
    const names = [_][]const u8{ "", "each rank's routed partial alone (no all-reduce)", "the latent norm and fc2 on each partial, then summed", "the router's top-k without the bias" };
    var ctl: [3]usize = undefined;
    for ([_]Ctl{ .no_reduce, .norm_first, .no_bias }, &ctl) |k, *n| {
        try splitPass(dev, d, ww, &rk, sp, k);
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
