//! One GPU as either rank: MoE's fc2 and shared expert, and a dense layer, on all rows against each rank's own rows.
const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");
const fam = @import("ernie5_5");
const fw = fam.forward;
const ref = @import("ernie5_5_layer_moe_ref.zig");
const check = @import("check.zig");
const Rig = @import("contract_rig.zig").Rig;
const rows = fam.hca_rows;
const Weight = cuda.qmmf.Weight;
const bf = core.contract.spec.toBf16;
const hidden = ref.hidden;
const latent = ref.latent;
const inter = ref.inter;
const half = inter / 2;
const row = hidden * 2;
const iterations = 12;
const Fault = enum { none, first_rows, first_parts };

/// The weights past the routed experts, a rank's shared columns sliced in K as the whole's.
fn upload(r: *Rig, a: std.mem.Allocator, src: ref.Weights) !fam.weights.Moe {
    var w = std.mem.zeroes(fam.weights.Moe);
    w.fc2 = try src.fc2.upload(r, a, 0, hidden, 0, latent);
    w.s_gate = try src.s_gate.upload(r, a, 0, inter, 0, hidden);
    w.s_up = try src.s_up.upload(r, a, 0, inter, 0, hidden);
    for (0..2) |i| {
        const g = try src.s_gate.upload(r, a, i * half, half, 0, hidden);
        const u = try src.s_up.upload(r, a, i * half, half, 0, hidden);
        w.s_gate_ranks[i] = try cuda.qmmf.pinned(g, cuda.qmmf.slices(w.s_gate));
        w.s_up_ranks[i] = try cuda.qmmf.pinned(u, cuda.qmmf.slices(w.s_up));
        w.s_down[i] = try src.s_down.upload(r, a, 0, hidden, i * half, half);
    }
    const norm = try a.alloc(f32, src.latent_norm.len);
    for (norm, src.latent_norm) |*f, h| f.* = core.contract.spec.fromBf16(h);
    w.latent_norm = try r.input(std.mem.sliceAsBytes(norm));
    return w;
}

fn work(r: *Rig, n: usize, m: usize, halves: u64, ones: u64) !fw.MoeBufs {
    var b: fw.MoeBufs = undefined;
    b.halves = halves;
    b.ones = ones;
    inline for (.{ "rsum", "ln" }) |name| @field(b, name) = try r.output(n * latent * 2);
    b.pair = try r.output(2 * m * row);
    inline for (.{ "sg", "su", "sa" }) |name| @field(b, name) = try r.scratch(m * half * 2);
    b.shalves = try r.output(2 * m * hidden * 4);
    return b;
}

const Bench = struct {
    rig: *Rig,
    k: fw.Kernels,
    x: fw.MoeKernels,
    cfg: *const fam.config.Config,
    w: *const fam.weights.Moe,
    h: u64,
    n: usize,
    old: fw.MoeBufs,
    new: fw.MoeBufs,
    baseline: u64,
    joined: u64,
    plans: [2]rows.Plan,
    /// Each rank's rows of both partials as moe_local's exchange leaves them.
    own: [2]u64,

    /// Both peers' shared halves once; each timed rank then reads the other's unchanged half.
    fn reference(b: *Bench) !void {
        for (0..2) |i| try fw.moeSharedRank(b.k, b.rig.s, b.cfg, b.w, b.old, b.h, i, b.n);
    }

    fn original(b: *Bench, rank: usize) !void {
        try fw.moeBack(b.k, b.rig.s, b.cfg, b.w, b.old, b.n);
        try fw.moeSharedRank(b.k, b.rig.s, b.cfg, b.w, b.old, b.h, rank, b.n);
        try fw.moeFinish(b.k, b.x, b.rig.s, b.cfg, b.old, b.baseline, b.n);
    }

    fn candidate(b: *Bench, rank: usize, fault: Fault) !void {
        const p = b.plans[rank];
        const h = if (fault == .first_rows) b.h - p.x else b.h;
        var new = b.new;
        new.halves = b.own[if (fault == .first_parts) 0 else rank];
        try fam.moe_local.finish(b.k, b.x, b.rig.s, b.cfg, b.w, new, h, b.joined, p);
    }

    fn compare(b: *Bench, label: []const u8, actual: u64, want: u64, len: usize) !void {
        const a = b.rig.gpu.gpa;
        const expected = try a.dupe(u8, try b.rig.bytes(want, len));
        defer a.free(expected);
        try check.sameBytes(label, try b.rig.bytes(actual, len), expected);
    }

    fn stages(b: *Bench, rank: usize) !void {
        const p = b.plans[rank];
        const len = p.count * row;
        const slot = p.slot * row;
        try b.compare("fc2", b.new.pair, b.old.pair + p.x, len);
        try b.compare("shared", b.new.pair + slot, b.old.pair + b.n * row + p.x, len);
        for (0..2) |i| {
            const want = b.old.shalves + (i * b.n + p.first) * hidden * 4;
            try b.compare("shared half", b.new.shalves + i * slot * 2, want, len * 2);
        }
    }

    fn verify(b: *Bench, expected: []const u8) !void {
        for (0..2) |rank| {
            try b.candidate(rank, .none);
            try b.stages(rank);
        }
        try check.sameBytes("joined x", try b.rig.bytes(b.joined, expected.len), expected);
        for ([_]Fault{ .first_rows, .first_parts }) |fault| {
            try b.candidate(1, fault);
            const at = b.plans[1].x;
            const actual = try b.rig.bytes(b.joined + at, expected.len - at);
            try check.expect(!std.mem.eql(u8, actual, expected[at..]), "control {s} missed", .{@tagName(fault)});
        }
        try b.candidate(1, .none);
    }

    fn measure(b: *Bench, rank: usize, local: bool) !f64 {
        var start = try cuda.Event.init(b.rig.gpu.d, true);
        defer start.deinit();
        var end = try cuda.Event.init(b.rig.gpu.d, true);
        defer end.deinit();
        try start.record(b.rig.s);
        for (0..iterations) |_| {
            if (local) try b.candidate(rank, .none) else try b.original(rank);
        }
        try end.record(b.rig.s);
        try end.synchronize();
        const ms = try start.elapsedMs(end);
        if (!std.math.isFinite(ms) or ms <= 0) return error.BadTiming;
        return @as(f64, ms) / iterations;
    }

    /// The shared expert's weights as a dense layer: both halves on every row, then each rank on its own rows.
    fn dense(b: *Bench) !void {
        var c = b.cfg.*;
        c.moe.dense_inter = inter;
        const w: fam.weights.Dense = .{ .gate = b.w.s_gate, .up = b.w.s_up, .down = b.w.s_down, .gate_ranks = b.w.s_gate_ranks, .up_ranks = b.w.s_up_ranks };
        const r: fw.DenseRankBufs = .{ .g = b.old.sg, .u = b.old.su, .a = b.old.sa };
        const s = b.rig.s;
        const all: fw.SplitBufs = .{ .zparts = 0, .zsum = 0, .halves = b.old.shalves };
        for (0..2) |i| try fw.denseRank(b.k, s, &c, &w, r, all, b.h, i, b.n);
        try fw.addRanks(b.k, s, &c, all, b.baseline, b.n);
        const own: fw.SplitBufs = .{ .zparts = 0, .zsum = 0, .halves = b.new.shalves };
        for (b.plans) |p| try fam.moe_local.dense(b.k, s, &c, &w, r, own, b.h, b.joined, p);
        try b.compare("dense rows", b.joined, b.baseline, b.n * row);
        const p = b.plans[1];
        try fam.moe_local.dense(b.k, s, &c, &w, r, own, b.h - p.x, b.joined, p);
        const a = b.rig.gpu.gpa;
        const want = try a.dupe(u8, try b.rig.bytes(b.baseline + p.x, p.count * row));
        defer a.free(want);
        const got = try b.rig.bytes(b.joined + p.x, want.len);
        try check.expect(!std.mem.eql(u8, got, want), "control dense missed", .{});
    }

    fn runCase(b: *Bench) !void {
        try b.dense(); // before the MoE rows: it writes over their buffers
        try b.reference();
        for (0..2) |rank| try b.original(rank);
        const a = b.rig.gpu.gpa;
        const expected = try a.dupe(u8, try b.rig.bytes(b.baseline, b.n * row));
        defer a.free(expected);
        for (0..expected.len / 2) |i| {
            const bits = std.mem.readInt(u16, expected[i * 2 ..][0..2], .little);
            if (bits & 0x7f80 == 0x7f80) return error.NonFiniteOutput;
        }
        try b.verify(expected);
        // the two orders of old and new, a sample each per rank and round; the first round warms up
        for (0..5) |round| {
            var ms: [2][2]f64 = undefined;
            for (0..2) |rank| for (0..2) |side| {
                const local = (side ^ rank ^ (round & 1)) == 1;
                ms[@intFromBool(local)][rank] = try b.measure(rank, local);
            };
            if (round == 0) continue;
            const old = @max(ms[0][0], ms[0][1]);
            const new = @max(ms[1][0], ms[1][1]);
            std.debug.print("RESULT ernie5_5-moe-rows rows={d} round={d} reps={d} old0_ms={d:.4} old1_ms={d:.4} " ++
                "new0_ms={d:.4} new1_ms={d:.4} extra_ms={d:.4} bytes=equal controls=3/3\n", .{
                b.n, round, iterations, ms[0][0], ms[0][1], ms[1][0], ms[1][1], new - old,
            });
        }
        try check.sameBytes("timed original", try b.rig.bytes(b.baseline, expected.len), expected);
        try check.sameBytes("timed joined", try b.rig.bytes(b.joined, expected.len), expected);
        try check.expect(try b.rig.intact(), "MoE row scratch guard overwritten", .{});
    }
};

const Inputs = struct { h: u64, halves: u64, own: [2]u64 };

/// The hidden rows and the routed partials: unit variance, signed zeros, large pairs that cancel, NaN padding.
fn inputs(r: *Rig, a: std.mem.Allocator, n: usize) !Inputs {
    var rng = std.Random.DefaultPrng.init(0x4d6f_4552);
    const h = try a.alloc(u16, (n + n % 2) * hidden);
    @memset(h, 0x7fff);
    for (h[0 .. n * hidden]) |*v| v.* = bf((rng.random().float(f32) * 2 - 1) * 1.73);
    const parts = try a.alloc(f32, 2 * n * latent);
    for (parts) |*v| v.* = rng.random().floatNorm(f32);
    for (0..n) |i| {
        const x = h[i * hidden ..][0..hidden];
        x[0], x[1] = .{ 0, 0x8000 };
        x[2] = if (i % 17 == 0) bf(256) else bf(1);
        x[3] = x[2] ^ 0x8000;
        const y = parts[i * latent ..][0..latent];
        const z = parts[(n + i) * latent ..][0..latent];
        y[0], z[0] = .{ -0.0, -0.0 };
        y[1], z[1] = .{ 4096, -4096 };
        if (i % 251 == 1) @memset(z, 0);
    }
    var own: [2]u64 = undefined;
    const slot = (n + 1) / 2;
    const two = try a.alloc(f32, 2 * slot * latent);
    for (&own, 0..) |*o, rank| {
        @memset(two, std.math.nan(f32));
        const len = (if (rank == 0) slot else n - slot) * latent;
        for (0..2) |i| @memcpy(two[i * slot * latent ..][0..len], parts[(i * n + rank * slot) * latent ..][0..len]);
        o.* = try r.input(std.mem.sliceAsBytes(two));
    }
    return .{ .h = try r.input(std.mem.sliceAsBytes(h)), .halves = try r.input(std.mem.sliceAsBytes(parts)), .own = own };
}

fn runShape(gpu: check.Gpu, s: cuda.Stream, kernels: fw.Kernels, x: fw.MoeKernels, cfg: *const fam.config.Config, w: *const fam.weights.Moe, n: usize) !void {
    var arena = std.heap.ArenaAllocator.init(gpu.gpa);
    defer arena.deinit();
    var rig: Rig = .{ .gpu = gpu, .s = s };
    defer rig.deinit();
    var k = kernels;
    var most: usize = 0;
    for ([_]Weight{ w.fc2, w.s_gate_ranks[0], w.s_up_ranks[0], w.s_down[0] }) |weight| most = @max(most, k.lane.partBytes(n, weight));
    k.part = if (most == 0) 0 else try rig.scratch(most);
    const in = try inputs(&rig, arena.allocator(), n);
    const ones = try rig.input(std.mem.sliceAsBytes(&[2]f32{ 1, 1 }));
    const width = (fam.state.Store{ .positions = 40960, .chunk = @intCast(n) }).width();
    var plans: [2]rows.Plan = undefined;
    for (&plans, 0..) |*p, rank| {
        p.* = (try fam.hca_local.choose(cfg, n, 2048, width, .prompt, true, rank)) orelse return error.InvalidShape;
    }
    var bench: Bench = .{
        .rig = &rig,
        .k = k,
        .x = x,
        .cfg = cfg,
        .w = w,
        .h = in.h,
        .n = n,
        .old = try work(&rig, n, n, in.halves, ones),
        .new = try work(&rig, plans[0].slot, plans[0].slot, in.own[0], ones),
        .baseline = try rig.output(n * row),
        .joined = try rig.output(2 * plans[0].slot * row),
        .plans = plans,
        .own = in.own,
    };
    try bench.runCase();
}

pub fn run(gpu: check.Gpu) !void {
    var arena = std.heap.ArenaAllocator.init(gpu.gpa);
    defer arena.deinit();
    const a = arena.allocator();
    var problem: fam.config.Problem = .{};
    const cfg = try fam.config.parse(a, fam.load.config_edit.release_json, &problem);
    var s = try cuda.Stream.init(gpu.d, false);
    defer s.deinit();
    var lane = try cuda.qmmf.Lane.load(gpu.d, (try gpu.ctx.capability()) / 10);
    defer lane.unload();
    const prompt = try fam.qmmf_bf16.load(&lane, gpu.d);
    const bulk = try fam.qmmf_bulk.Bulk.load(&lane, gpu.ctx);
    var norms = try cuda.norms.Norms.load(gpu.d);
    defer norms.unload();
    var mla = try cuda.mla.Mla.load(gpu.d);
    defer mla.unload();
    var hk = try fam.hca_cuda.Hca.load(gpu.d);
    defer hk.unload();
    var act = try cuda.act_rows.ActRows.load(gpu.d);
    defer act.unload();
    var glue = try cuda.moe_glue.MoeGlue.load(gpu.d);
    defer glue.unload();
    var weights: Rig = .{ .gpu = gpu, .s = s };
    defer weights.deinit();
    const w = try upload(&weights, a, try ref.Weights.make(a));
    const k: fw.Kernels = .{
        .d = gpu.d,
        .lane = &lane,
        .bf16_prompt = &prompt,
        .bulk = &bulk,
        .norms = &norms,
        .mla = &mla,
        .act = &act,
        .hca = &hk,
        .part = 0,
    };
    // the routed kernels are not launched here: the partials are inputs
    const x: fw.MoeKernels = .{ .moe = undefined, .glue = &glue, .ex = undefined, .plan = undefined };
    const shapes = [_]usize{ 512, 513, 1024, 1280, 1856, 2001, 2047, 2048 };
    for (shapes) |n| try runShape(gpu, s, k, x, &cfg, &w, n);
    try check.expect(try weights.intact(), "MoE weight guards", .{});
    check.pass("ernie5_5-moe-rows: MoE and dense, {d} row counts byte-identical, 3 controls red at each", .{shapes.len});
}
