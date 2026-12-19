//! Single-device HCA experiment: compare a head split with two locally completed row ranges.
const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");
const fam = @import("ernie5_5");
const fw = fam.forward;
const ref = @import("ernie5_5_layer_hca_ref.zig");
const check = @import("check.zig");
const Rig = @import("contract_rig.zig").Rig;
const rows = fam.hca_rows;
const Weight = cuda.qmmf.Weight;
const bf = core.contract.spec.toBf16;
const hidden = ref.hidden;
const hd = ref.hd;
const ql = ref.q_lora;
const rh = ref.heads / 2;
const groups = ref.groups;
const ol = ref.o_lora;
const vr = fam.synth.vha_rank;
const warm_position = 6144;
const iterations = 6;
const Fault = enum { none, stale_position, overwrite_o };

fn upload(r: *Rig, a: std.mem.Allocator, src: ref.Weights, wa: []Weight) !fam.weights.Hca {
    var w = std.mem.zeroes(fam.weights.Hca);
    w.wa = wa;
    w.q_down = try src.q_down.upload(r, a, 0, ql, 0, hidden);
    w.kv = try src.kv.upload(r, a, 0, hd, 0, hidden);
    w.q_up = try src.q_up.upload(r, a, 0, ref.heads * hd, 0, ql);
    w.gate = try src.gate.upload(r, a, 0, groups * ol, 0, ql);
    for (wa, 0..) |*g, i| g.* = try src.wa.upload(r, a, i * ol, ol, 0, ref.heads / groups * hd);
    for (0..2) |i| {
        const half = groups / 2 * ol;
        const q = try src.q_up.upload(r, a, i * rh * hd, rh * hd, 0, ql);
        const g = try src.gate.upload(r, a, i * half, half, 0, ql);
        w.q_up_ranks[i] = try cuda.qmmf.pinned(q, cuda.qmmf.slices(w.q_up));
        w.gate_ranks[i] = try cuda.qmmf.pinned(g, cuda.qmmf.slices(w.gate));
        w.wb[i] = try src.wb.upload(r, a, 0, hidden, i * half, half);
    }
    const packed_n = cuda.fp8.padded(2 * hd);
    const codes = try a.alloc(u16, packed_n * hidden);
    cuda.qmmf.packBf16(codes, src.c_kv, 2 * hd, hidden);
    w.ckv = .{
        .mode = .bf16,
        .codes = try r.input(std.mem.sliceAsBytes(codes)),
        .scales = 0,
        .n = 2 * hd,
        .k = hidden,
        .npad = @intCast(packed_n),
    };
    inline for (.{ "q_norm", "kv_norm" }) |name| {
        const v = @field(src, name);
        const floats = try a.alloc(f32, v.len);
        for (floats, v) |*f, h| f.* = core.contract.spec.fromBf16(h);
        @field(w, name) = try r.input(std.mem.sliceAsBytes(floats));
    }
    inline for (.{ "u", "v", "sinks", "c_norm", "ape" }) |name| {
        @field(w, name) = try r.input(std.mem.sliceAsBytes(@field(src, name)));
    }
    return w;
}

fn rankScratch(r: *Rig, n: usize) !fw.HcaRankBufs {
    var b: fw.HcaRankBufs = undefined;
    inline for (.{ "q", "qn", "o", "ov", "oi" }) |name| @field(b, name) = try r.output(n * rh * hd * 2);
    b.zt = try r.scratch(n * ol * 2);
    inline for (.{ "z", "g", "y" }) |name| @field(b, name) = try r.scratch(n * (groups / 2) * ol * 2);
    b.parts = .{
        .po = try r.scratch(n * rh * hd * 4),
        .pm = try r.scratch(n * rh * 4),
        .pl = try r.scratch(n * rh * 4),
    };
    return b;
}

fn slots(r: *Rig, n: usize) !fw.SplitBufs {
    return .{
        .zparts = try r.output(2 * n * hd * vr * 4),
        .zsum = 0,
        .halves = try r.output(2 * n * hidden * 4),
    };
}

/// Both paths see the same history, including compressed blocks and wrapped window keys.
fn history(r: *Rig, a: std.mem.Allocator, k: fw.Kernels, cfg: *const fam.config.Config, w: *const fam.weights.Hca, n: usize, start: usize) !fw.HcaBufs {
    const store: fam.state.Store = .{ .positions = 40960, .chunk = @intCast(n) };
    const pos = try a.alloc(i32, start + n);
    for (pos, 0..) |*v, i| v.* = @intCast(i);
    const posv = try r.input(std.mem.sliceAsBytes(pos));
    const freq = core.rope_yarn.yarn(160000, 16, 65536).freq;
    const tok = try a.alloc(i32, n * store.width());
    const cnt = try a.alloc(i32, n);
    try store.lists(start, n, store.width(), tok, cnt);
    var b = std.mem.zeroes(fw.HcaBufs);
    b.store = try r.output(store.rows() * hd * 2);
    b.st = try r.output(store.stRing() * hd * 8);
    b.st_wrap = try r.scratch(n * hd * 8);
    b.freq = try r.input(std.mem.sliceAsBytes(&freq));
    b.tok = try r.input(std.mem.sliceAsBytes(tok));
    b.cnt = try r.input(std.mem.sliceAsBytes(cnt));
    b.qr = try r.scratch(n * ql * 2);
    b.qrn = try r.output(n * ql * 2);
    b.kv = try r.scratch(n * hd * 2);
    b.kvn = try r.scratch(n * hd * 2);
    const h = try a.alloc(u16, n * hidden);
    var rng = std.Random.DefaultPrng.init(0x485241);
    var at: usize = 0;
    while (at <= start) : (at += n) {
        for (h) |*v| v.* = bf((rng.random().float(f32) * 2 - 1) * 1.73);
        for (0..n) |row| {
            const x = h[row * hidden ..][0..hidden];
            x[0] = 0;
            x[1] = 0x8000;
            x[2] = if (row % 17 == 0) bf(256) else bf(1);
            x[3] = x[2] ^ 0x8000;
            if (row % 251 == 1) {
                for (0..hidden / 2) |j| x[2 * j + 1] = x[2 * j] ^ 0x8000;
            }
        }
        b.pos = posv + at * 4;
        b.block_pos = b.pos;
        const input = try r.input(std.mem.sliceAsBytes(h));
        try fw.hcaShared(k, r.s, cfg, w, store, b, input, at, n);
        try r.s.synchronize();
    }
    return b;
}

const Bench = struct {
    rig: *Rig,
    k: fw.Kernels,
    sk: fw.SplitKernels,
    cfg: *const fam.config.Config,
    w: *const fam.weights.Hca,
    b: fw.HcaBufs,
    n: usize,
    list: fw.Lists,
    old: [2]fw.HcaRankBufs,
    full: fw.SplitBufs,
    baseline: u64,
    scratch: fw.HcaRankBufs,
    half: fw.SplitBufs,
    joined: u64,
    plans: [2]rows.Plan,

    fn front(x: *Bench, i: usize) !void {
        try fw.hcaRankFront(x.k, x.sk, x.rig.s, x.cfg, x.w, x.b, x.old[i], x.full, i, x.n, x.list);
    }

    fn back(x: *Bench, i: usize) !void {
        try fw.hcaRankBack(x.k, x.sk, x.rig.s, x.cfg, x.w, x.b, x.old[i], x.full, null, i, x.n);
    }

    /// Populate both peer slots once; each timed rank then reads the other rank's unchanged partials.
    fn reference(x: *Bench) !void {
        for (0..2) |i| try x.front(i);
        for (0..2) |i| try x.back(i);
        try fw.addRanks(x.k, x.rig.s, x.cfg, x.full, x.baseline, x.n);
    }

    fn original(x: *Bench, rank: usize, probe: ?*Probe) !void {
        try x.front(rank);
        if (probe) |p| try p.front_end.record(x.rig.s);
        try x.back(rank);
        if (probe) |p| try p.back_end.record(x.rig.s);
        try fw.addRanks(x.k, x.rig.s, x.cfg, x.full, x.baseline, x.n);
    }

    /// Keep both o ranges live; q, the attention partials and each projection's scratch can be reused.
    fn candidate(x: *Bench, rank: usize, fault: Fault, probe: ?*Probe) !void {
        const p = x.plans[rank];
        var b = x.b;
        b.qrn += p.qrn;
        if (fault != .stale_position) {
            b.pos += p.pos;
            b.tok += p.tok;
            b.cnt += p.cnt;
        }
        var pair = [_]fw.HcaRankBufs{ x.scratch, x.scratch };
        for (&pair, 0..) |*work, i| {
            if (fault != .overwrite_o) work.o += p.o[i];
            try fw.hcaRankFront(x.k, x.sk, x.rig.s, x.cfg, x.w, b, work.*, x.half, i, p.count, x.list);
        }
        if (probe) |clock| try clock.front_end.record(x.rig.s);
        for (pair, 0..) |work, i| {
            try fw.hcaRankBack(x.k, x.sk, x.rig.s, x.cfg, x.w, b, work, x.half, null, i, p.count);
        }
        if (probe) |clock| try clock.back_end.record(x.rig.s);
        try fw.addRanks(x.k, x.rig.s, x.cfg, x.half, x.joined + p.x, p.count);
    }

    fn compare(x: *Bench, label: []const u8, actual: u64, want: u64, len: usize) !void {
        const a = x.rig.gpu.gpa;
        const expected = try a.dupe(u8, try x.rig.bytes(want, len));
        defer a.free(expected);
        try check.sameBytes(label, try x.rig.bytes(actual, len), expected);
    }

    /// Replay the gathered epilogue without rotation to expose the intermediate rounded BF16.
    fn beforeTurn(x: *Bench, i: usize, o: u64, z: u64, dest: u64, n: usize) !void {
        const v = x.w.v + i * rh * vr * 2;
        try fam.hca_cuda.gatheredWith(x.sk.gathered, x.rig.s, o, v, z, dest, n, hd, rh, null);
    }

    fn stages(x: *Bench, rank: usize) !void {
        const p = x.plans[rank];
        const head_row = rh * hd * 2;
        const bytes = p.count * head_row;
        for (0..2) |i| {
            const o = x.scratch.o + p.o[i];
            const take = i * x.n + p.first;
            try x.compare("o", o, x.old[i].o + p.first * head_row, bytes);
            const z = x.full.zparts + take * hd * vr * 4;
            try x.compare("z", x.half.zparts + i * p.z_stride, z, p.z_stride);
            const wb = x.full.halves + take * hidden * 4;
            try x.compare("wb", x.half.halves + i * p.wb_stride, wb, p.wb_stride);
            try x.beforeTurn(i, x.old[i].o, x.full.zparts, x.old[i].ov, x.n);
            try x.beforeTurn(i, o, x.half.zparts, x.scratch.ov, p.count);
            try x.compare("before-turn", x.scratch.ov, x.old[i].ov + p.first * head_row, bytes);
        }
    }

    fn verify(x: *Bench, expected: []const u8) !void {
        for (0..2) |rank| {
            try x.candidate(rank, .none, null);
            try x.stages(rank);
        }
        try check.sameBytes("joined x", try x.rig.bytes(x.joined, expected.len), expected);
        for ([_]Fault{ .stale_position, .overwrite_o }) |fault| {
            try x.candidate(1, fault, null);
            const off = x.plans[1].x;
            const actual = try x.rig.bytes(x.joined + off, expected.len - off);
            try check.expect(!std.mem.eql(u8, actual, expected[off..]), "control {s} missed", .{@tagName(fault)});
            std.debug.print("CONTROL ernie5_5-hca-rows {s}=red\n", .{@tagName(fault)});
        }
    }

    const Probe = struct { front_end: cuda.Event, back_end: cuda.Event };

    /// Separate event-instrumented replay after a miss. The markers never enter the acceptance samples.
    fn diagnose(x: *Bench, position: usize, rank: usize, local: bool) !void {
        const d = x.rig.gpu.d;
        var begin = try cuda.Event.init(d, true);
        defer begin.deinit();
        var end = try cuda.Event.init(d, true);
        defer end.deinit();
        var probe: Probe = undefined;
        probe.front_end = try cuda.Event.init(d, true);
        defer probe.front_end.deinit();
        probe.back_end = try cuda.Event.init(d, true);
        defer probe.back_end.deinit();
        var front_ms: f64 = 0;
        var back_ms: f64 = 0;
        var sum_ms: f64 = 0;
        for (0..iterations) |_| {
            try begin.record(x.rig.s);
            if (local) try x.candidate(rank, .none, &probe) else try x.original(rank, &probe);
            try end.record(x.rig.s);
            try end.synchronize();
            front_ms += try begin.elapsedMs(probe.front_end);
            back_ms += try probe.front_end.elapsedMs(probe.back_end);
            sum_ms += try probe.back_end.elapsedMs(end);
        }
        std.debug.print("DIAG ernie5_5-hca-rows rows={d} p0={d} rank={d} local={} " ++
            "front_ms={d:.6} back_ms={d:.6} add_ms={d:.6}\n", .{
            x.n, position, rank, local, front_ms / iterations, back_ms / iterations, sum_ms / iterations,
        });
    }

    fn measure(x: *Bench, rank: usize, local: bool) !f64 {
        var start = try cuda.Event.init(x.rig.gpu.d, true);
        defer start.deinit();
        var end = try cuda.Event.init(x.rig.gpu.d, true);
        defer end.deinit();
        try start.record(x.rig.s);
        for (0..iterations) |_| {
            if (local) try x.candidate(rank, .none, null) else try x.original(rank, null);
        }
        try end.record(x.rig.s);
        try end.synchronize();
        const ms = try start.elapsedMs(end);
        if (!std.math.isFinite(ms) or ms <= 0) return error.BadTiming;
        return @as(f64, ms) / iterations;
    }

    fn runCase(x: *Bench, start: usize) !bool {
        try x.reference();
        const a = x.rig.gpu.gpa;
        const expected = try a.dupe(u8, try x.rig.bytes(x.baseline, x.n * hidden * 2));
        defer a.free(expected);
        var nonzero = false;
        for (0..expected.len / 2) |i| {
            const bits = std.mem.readInt(u16, expected[i * 2 ..][0..2], .little);
            if (bits & 0x7f80 == 0x7f80) return error.NonFiniteOutput;
            nonzero = nonzero or bits & 0x7fff != 0;
        }
        try check.expect(nonzero, "empty HCA output", .{});
        try x.verify(expected);
        var orig: [2]f64 = undefined;
        var local: [2]f64 = undefined;
        for (0..2) |round| {
            for (0..2) |i| {
                const rank = i ^ round;
                if (rank == 0) {
                    orig[rank] = try x.measure(rank, false);
                    local[rank] = try x.measure(rank, true);
                } else {
                    local[rank] = try x.measure(rank, true);
                    orig[rank] = try x.measure(rank, false);
                }
            }
            try check.sameBytes("timed original", try x.rig.bytes(x.baseline, expected.len), expected);
            try check.sameBytes("timed joined", try x.rig.bytes(x.joined, expected.len), expected);
        }
        const old_ms = @max(orig[0], orig[1]);
        const new_ms = @max(local[0], local[1]);
        const extra = new_ms - old_ms;
        const limit: f64 = if (x.n == 2048) 2.4 else 1.1;
        std.debug.print("RESULT ernie5_5-hca-rows rows={d} p0={d} round=2 reps={d} " ++
            "old0_ms={d:.6} old1_ms={d:.6} new0_ms={d:.6} new1_ms={d:.6} " ++
            "old_ms={d:.6} new_ms={d:.6} extra_ms={d:.6} limit_ms={d:.1} bytes=equal controls=2/2 ok={}\n", .{
            x.n, start, iterations, orig[0], orig[1], local[0], local[1], old_ms, new_ms, extra, limit, extra <= limit,
        });
        if (extra > limit) {
            for (0..2) |rank| {
                try x.diagnose(start, rank, false);
                try x.diagnose(start, rank, true);
            }
            try check.sameBytes("probe original", try x.rig.bytes(x.baseline, expected.len), expected);
            try check.sameBytes("probe joined", try x.rig.bytes(x.joined, expected.len), expected);
        }
        try check.expect(try x.rig.intact(), "HCA row scratch guard overwritten", .{});
        return extra <= limit;
    }
};

fn runShape(gpu: check.Gpu, s: cuda.Stream, kernels: fw.Kernels, cfg: *const fam.config.Config, w: *const fam.weights.Hca, n: usize, start: usize) !bool {
    var arena = std.heap.ArenaAllocator.init(gpu.gpa);
    defer arena.deinit();
    var rig: Rig = .{ .gpu = gpu, .s = s };
    defer rig.deinit();
    const store: fam.state.Store = .{ .positions = 40960, .chunk = @intCast(n) };
    const width: usize = store.width();
    const nch = (width + fam.hca_cuda.hca.chunk - 1) / fam.hca_cuda.hca.chunk;
    if (nch != 1 or start % n != 0) return error.InvalidShape;
    var k = kernels;
    var most: usize = 0;
    for ([_]Weight{ w.q_down, w.kv, w.ckv, w.q_up_ranks[0], w.gate_ranks[0], w.wa[0], w.wb[0] }) |weight| {
        most = @max(most, k.lane.partBytes(n, weight), k.lane.partBytes(n / 2, weight));
    }
    k.part = if (most == 0) 0 else try rig.scratch(most);
    var bench: Bench = .{
        .rig = &rig,
        .k = k,
        .sk = try fw.splitKernels(k.hca),
        .cfg = cfg,
        .w = w,
        .b = try history(&rig, arena.allocator(), k, cfg, w, n, start),
        .n = n,
        .list = .{ .w = width, .nch = nch },
        .old = .{ try rankScratch(&rig, n), try rankScratch(&rig, n) },
        .full = try slots(&rig, n),
        .baseline = try rig.output(n * hidden * 2),
        .scratch = try rankScratch(&rig, n),
        .half = try slots(&rig, n / 2),
        .joined = try rig.output(n * hidden * 2),
        .plans = .{ try rows.plan(n, width, 0), try rows.plan(n, width, 1) },
    };
    for (bench.plans, 0..) |p, rank| {
        try p.validate(n, width, rank);
        if (!p.local) return error.InvalidShape;
    }
    return bench.runCase(start);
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
    var norms = try cuda.norms.Norms.load(gpu.d);
    defer norms.unload();
    var mla = try cuda.mla.Mla.load(gpu.d);
    defer mla.unload();
    var attn = try fam.hca_cuda.Attn.load(gpu.d);
    defer attn.unload();
    var hk = try fam.hca_cuda.Hca.load(gpu.d);
    defer hk.unload();
    var weights: Rig = .{ .gpu = gpu, .s = s };
    defer weights.deinit();
    var wa: [groups]Weight = undefined;
    const w = try upload(&weights, a, try ref.Weights.make(a), &wa);
    const k: fw.Kernels = .{
        .d = gpu.d,
        .lane = &lane,
        .norms = &norms,
        .mla = &mla,
        .attn = &attn,
        .hca = &hk,
        .part = 0,
    };
    var passed: usize = 0;
    for ([_]usize{ 1024, 2048 }) |n| {
        for ([_]usize{ 0, warm_position }) |start| {
            if (try runShape(gpu, s, k, &cfg, &w, n, start)) passed += 1;
        }
    }
    try check.expect(try weights.intact(), "HCA weight guards", .{});
    std.debug.print("SUMMARY ernie5_5-hca-rows bytes=4/4 controls=8/8 timing={d}/4 ok={}\n", .{ passed, passed == 4 });
    try check.expect(passed == 4, "HCA row timing over limit", .{});
    check.pass("ernie5_5-hca-rows", .{});
}
