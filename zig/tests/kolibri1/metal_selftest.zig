//! tf-kolibri-metal selftest: Kolibri-1's Metal forward against float64: diagnostics, then the exact gate.
const std = @import("std");
const mtl = @import("metal");
const core = @import("core");
const k1 = @import("kolibri1_metal");
const exact = @import("metal_exact.zig");
const vs = @import("metal_against.zig");

const fwd = k1.forward;

const usage =
    \\usage: tf-kolibri-metal selftest [DIR] [--plant BLOCK:N] [--shape parity|wide]
    \\  DIR    holds the seeded checkpoint (written when DIR has no config.json; default kolibri1-selftest)
    \\  plant  a planted fault: glue:1-3, rows:1-3 or moe:1-3 in the kernels; swap:1 or route:1 on a copy of
    \\         Metal's outputs for the exact gate (one row's token, one row's route); the run must fail (exit 1)
    \\       tf-kolibri-metal against DUMP --rev SHA [--dir BASE] [--plant BLOCK:N]
    \\  DUMP   a CUDA `kolibri-fixture` dump: its checkpoints rewritten under BASE (default kolibri1-against) and
    \\         refused unless its manifest names SHA (the full CUDA head, required); each checkpoint dir must be fresh
    \\         matched by sha256; every token and route must equal CUDA's on the -exact cases (others: info);
    \\         plant glue/rows/moe as above, fp4:1-3 (NVFP4 ties away, reciprocal, none), kv:1 (a 1.1 reader on the
    \\         layer before its source), sel:1-5 (selection: Q not rounded, heads reversed, ties to the higher ID,
    \\         bf16 keys, a pick short), policy:1-3 (a local key short, a sink short, local and sink swapped),
    \\         token:1 / route:1 on the copy of CUDA's dump, or cache:1 (a K bit flipped by each call past
    \\         position 0, so only B's calls carry it: Metal A == B must fail)
    \\         a CUDA `kolibri-layer` dump instead: its repacked real layer DUMP/real, matched by sha256, gated
    \\         only with --layer N --model-rev SHA naming the layer and the release revision it must be (from outside):
    \\         Metal's A and B against float64 within bound.zig's bound (as CUDA's), Metal vs CUDA as info;
    \\         plant f64:logit or f64:route puts one error just past that bound
    \\Exit 0: every gate passed; 1: a gate failed; 2: usage or setup.
    \\
;

const tokens_n = 640; // past one 576-key ring of 16-row calls, so a sliding layer wraps; rows 511..513 see 512..514
const prefix = 320;
/// The diagnostics' numerical bounds; the qualification is the exact gate (metal_exact.zig), which has none.
const gates = struct {
    const cosine = 0.9999; // every row's logits and each tap row against float64
    const rel = 0.02; // a tap row's relative L2 error
};

const Stats = struct { worst_cos: f64 = 1, worst_rel: f64 = 0, swaps: usize = 0, rows: usize = 0, ok: bool = true };

fn compare(st: *Stats, got: []const f32, want: []const f64, width: usize, logits: bool) void {
    for (0..want.len / width) |r| {
        const g = got[r * width ..][0..width];
        const w = want[r * width ..][0..width];
        var dot: f64 = 0;
        var gg: f64 = 0;
        var ww: f64 = 0;
        var err: f64 = 0;
        for (g, w) |a, b| {
            dot += a * b;
            gg += @as(f64, a) * a;
            ww += b * b;
            err += (a - b) * (a - b);
        }
        const cos = dot / @sqrt(gg * ww);
        const rel = @sqrt(err / ww);
        st.worst_cos = @min(st.worst_cos, cos);
        st.worst_rel = @max(st.worst_rel, rel);
        st.rows += 1;
        if (!(cos >= gates.cosine)) st.ok = false;
        if (!logits and !(rel <= gates.rel)) st.ok = false;
        if (logits and std.mem.indexOfMax(f64, w) != std.mem.indexOfMax(f32, g)) st.swaps += 1; // reported, not gated
    }
}

fn report(name: []const u8, st: Stats) void {
    std.debug.print("{s} {s}: {d} rows, worst cosine {d:.7}, worst rel {e:.3} (info: top-1 differs on {d})\n", .{ if (st.ok) "PASS" else "FAIL", name, st.rows, st.worst_cos, st.worst_rel, st.swaps });
}

fn sameBytes(name: []const u8, a: []const f32, b: []const f32) bool {
    const ok = std.mem.eql(u8, std.mem.sliceAsBytes(a), std.mem.sliceAsBytes(b));
    std.debug.print("{s} {s}: {d} values byte for byte\n", .{ if (ok) "PASS" else "FAIL", name, a.len });
    return ok;
}

/// Diagnostics: the reference run on the device's routes (valid ones only), its own choice per layer reported.
fn forced(a: std.mem.Allocator, map: *const k1.names.Map, c: k1.config.Config, ids: []const u32, got: []const u32, name: []const u8, ok: *bool) !k1.ref.Out {
    const slots = c.top_k + 1;
    const n = ids.len;
    const own = try a.alloc([]u32, c.layers);
    const keys = try a.alloc([]f64, c.layers);
    const force = try a.alloc([]const u32, c.layers);
    for (own, keys, force, 0..) |*o, *k, *f, l| {
        o.* = try a.alloc(u32, n * slots);
        k.* = try a.alloc(f64, n * c.experts);
        f.* = got[l * n * slots ..][0 .. n * slots];
    }
    for (force, 0..) |f, l| for (0..n) |r| if (!valid(c, f[r * slots ..][0..slots])) {
        std.debug.print("FAIL {s} layer {d} row {d}: device route {any} is not a route (ids, repeats or shared slot)\n", .{ name, l, r, f[r * slots ..][0..slots] });
        ok.* = false;
        return error.InvalidRoute;
    };
    const out = try k1.ref.runWith(a, map, c, ids, .{ .picks = own, .keys = keys, .force = force });
    for (0..c.layers) |l| routes(try std.fmt.allocPrint(a, "{s} layer {d} routes", .{ name, l }), c, own[l], force[l]);
    return out;
}

/// A device route's every routed id below E, unique, the shared slot last; false: nothing may be forced from it.
fn valid(c: k1.config.Config, got: []const u32) bool {
    const k = c.top_k;
    for (got[0..k], 0..) |e, i| if (e >= c.experts or std.mem.indexOfScalar(u32, got[0..i], e) != null) return false;
    return got[k] == c.experts;
}

/// Info: rows whose device route differs from the reference's own choice at that layer.
fn routes(name: []const u8, c: k1.config.Config, own: []const u32, got: []const u32) void {
    const slots = c.top_k + 1;
    var differ: usize = 0;
    for (0..own.len / slots) |r| {
        if (!std.mem.eql(u32, own[r * slots ..][0..slots], got[r * slots ..][0..slots])) differ += 1;
    }
    std.debug.print("info {s}: {d} of {d} rows route differently\n", .{ name, differ, own.len / slots });
}

/// Each layer's MoE half on the host from Metal's attention residual, and its picks against Metal's.
fn local(a: std.mem.Allocator, map: *const k1.names.Map, c: k1.config.Config, tapped: []const f32, picks: []const u32) !bool {
    const d = c.hidden;
    const slots = c.top_k + 1;
    var ok = true;
    for (0..c.layers) |l| {
        const res = try a.alloc(f64, tokens_n * d);
        for (res, tapped[l * 2 * tokens_n * d ..][0 .. tokens_n * d]) |*o, v| o.* = v;
        const hp = try a.alloc(u32, tokens_n * slots);
        const keys = try a.alloc(f64, tokens_n * c.experts);
        try k1.ref.moeHalf(a, map, c, l, res, hp, keys);
        var st: Stats = .{};
        compare(&st, tapped[(l * 2 + 1) * tokens_n * d ..][0 .. tokens_n * d], res, d, false);
        report(try std.fmt.allocPrint(a, "A layer {d} MoE alone (from Metal's attention residual)", .{l}), st);
        ok = ok and st.ok;
        routes(try std.fmt.allocPrint(a, "A layer {d} MoE alone, picks", .{l}), c, hp, picks[l * tokens_n * slots ..][0 .. tokens_n * slots]);
    }
    return ok;
}

const Plant = struct { ctl: fwd.Ctl = .{}, host: exact.Plant = .none };

fn plant(text: []const u8) !Plant {
    const colon = std.mem.indexOfScalar(u8, text, ':') orelse return error.Usage;
    const n = try std.fmt.parseInt(u8, text[colon + 1 ..], 10);
    const block = text[0..colon];
    if (std.mem.eql(u8, block, "sel") and n >= 1 and n <= 5) return .{ .ctl = .{ .sel = n } };
    if (n == 0 or n > 3) return error.Usage;
    if (std.mem.eql(u8, block, "policy")) return .{ .ctl = .{ .policy = n } };
    if (std.mem.eql(u8, block, "glue")) return .{ .ctl = .{ .glue = n } };
    if (std.mem.eql(u8, block, "rows")) return .{ .ctl = .{ .rows = n } };
    if (std.mem.eql(u8, block, "moe")) return .{ .ctl = .{ .moe = n } };
    if (std.mem.eql(u8, block, "fp4")) return .{ .ctl = .{ .fp4 = n } };
    if (std.mem.eql(u8, block, "kv") and n == 1) return .{ .ctl = .{ .kv = n } };
    if (std.mem.eql(u8, block, "swap") and n == 1) return .{ .host = .swap };
    if (std.mem.eql(u8, block, "route") and n == 1) return .{ .host = .route };
    return error.Usage;
}

fn against(init: std.process.Init, args: []const [:0]const u8) !u8 {
    var base: []const u8 = "kolibri1-against";
    var ctl: fwd.Ctl = .{};
    var host: vs.Plant = .none;
    var expect: ?[]const u8 = null;
    var want: vs.Want = .{ .layer = null, .model = null };
    var i: usize = 1;
    while (i + 1 < args.len) : (i += 2) {
        if (std.mem.eql(u8, args[i], "--dir")) {
            base = args[i + 1];
        } else if (std.mem.eql(u8, args[i], "--rev")) {
            expect = args[i + 1];
        } else if (std.mem.eql(u8, args[i], "--layer")) {
            want.layer = std.fmt.parseInt(usize, args[i + 1], 10) catch return usageExit();
        } else if (std.mem.eql(u8, args[i], "--model-rev")) {
            want.model = args[i + 1];
        } else if (std.mem.eql(u8, args[i], "--plant")) {
            if (std.meta.stringToEnum(vs.Plant, args[i + 1])) |h| {
                if (h == .none) return usageExit();
                host = h;
            } else {
                const p = plant(args[i + 1]) catch return usageExit();
                if (p.host != .none) return usageExit();
                ctl = p.ctl;
            }
        } else return usageExit();
    }
    if (i != args.len or expect == null) return usageExit();
    var arena: std.heap.ArenaAllocator = .init(init.gpa);
    defer arena.deinit();
    const ok = try vs.run(arena.allocator(), init.gpa, init.io, args[0], expect.?, want, base, ctl, host);
    const planted = ctl.glue + ctl.rows + ctl.moe + ctl.fp4 + ctl.kv + ctl.sel + ctl.policy != 0 or host != .none;
    std.debug.print("{s} kolibri1 metal against cuda{s}\n", .{ if (ok) "PASS" else "FAIL", if (planted) " (planted)" else "" });
    return if (ok) 0 else 1;
}

fn usageExit() u8 {
    std.debug.print("{s}", .{usage});
    return 2;
}

pub fn main(init: std.process.Init) !u8 {
    const gpa = init.gpa;
    const io = init.io;
    const args = try init.minimal.args.toSlice(init.arena.allocator());
    if (args.len >= 3 and std.mem.eql(u8, args[1], "against")) return against(init, args[2..]);
    if (args.len < 2 or !std.mem.eql(u8, args[1], "selftest")) {
        std.debug.print("{s}", .{usage});
        return 2;
    }
    var dir_path: []const u8 = "kolibri1-selftest";
    var planted: Plant = .{};
    var shape = k1.fixture.parity;
    var i: usize = 2;
    while (i < args.len) : (i += 1) {
        if (std.mem.eql(u8, args[i], "--plant") and i + 1 < args.len) {
            i += 1;
            planted = plant(args[i]) catch {
                std.debug.print("{s}", .{usage});
                return 2;
            };
        } else if (std.mem.eql(u8, args[i], "--shape") and i + 1 < args.len) {
            i += 1;
            shape = if (std.mem.eql(u8, args[i], "wide")) k1.fixture.wide else k1.fixture.parity;
        } else dir_path = args[i];
    }
    const ctl = planted.ctl;
    var arena: std.heap.ArenaAllocator = .init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    try std.Io.Dir.cwd().createDirPath(io, dir_path);
    var dir = try std.Io.Dir.cwd().openDir(io, dir_path, .{});
    defer dir.close(io);
    if (dir.access(io, "config.json", .{})) |_| {} else |_| {
        std.debug.print("writing the seeded checkpoint to {s}\n", .{dir_path});
        try k1.fixture.write(gpa, io, dir, shape);
    }
    const device = try mtl.Device.init();
    defer device.deinit();
    var w = try k1.weights.load(gpa, io, device, dir_path);
    defer w.deinit();
    const c = w.config;
    var prng = std.Random.DefaultPrng.init(k1.fixture.prompt_seed);
    const ids = try a.alloc(u32, tokens_n);
    k1.fixture.prompt(prng.random(), ids, c.vocab);
    const other = try a.dupe(u32, ids);
    for (other[prefix..]) |*t| t.* = prng.random().uintLessThan(u32, @intCast(c.vocab));

    var ck = try core.checkpoint.Checkpoint.openModel(gpa, io, dir_path);
    defer ck.close();
    var map = try k1.names.map(gpa, &ck, c);
    defer map.deinit();
    std.debug.print("float64 reference over {d} rows\n", .{ids.len});
    const slots = c.top_k + 1;

    var ok = true;
    // A (diagnostics): the whole prompt in one call, with taps; twice, byte for byte; float64 on Metal's routes
    var big = try fwd.Model.init(gpa, device, &w, tokens_n, tokens_n, ctl);
    defer big.deinit();
    const taps_buf = try device.buffer(c.layers * 2 * tokens_n * c.hidden * 4, mtl.ResourceOptions.shared);
    defer taps_buf.deinit();
    const picks_buf = try device.buffer(c.layers * tokens_n * slots * 4, mtl.ResourceOptions.shared);
    defer picks_buf.deinit();
    const t0 = std.Io.Clock.awake.now(io);
    const one = try exact.run(a, &big, ids, tokens_n, tokens_n, taps_buf, picks_buf, null);
    const ms = @as(f64, @floatFromInt(t0.durationTo(std.Io.Clock.awake.now(io)).toNanoseconds())) / 1e6;
    std.debug.print("info A forward: {d} rows in one call, {d:.1} ms wall (first call, with taps)\n", .{ tokens_n, ms });
    const got = try a.dupe(u32, picks_buf.slice(u32, c.layers * tokens_n * slots));
    const want = try forced(a, &map, c, ids, got, "A", &ok);
    var st: Stats = .{};
    compare(&st, one, want.logits, c.vocab, true);
    report("A one call: logits", st);
    ok = ok and st.ok;
    const tapped = taps_buf.slice(f32, c.layers * 2 * tokens_n * c.hidden);
    for (0..c.layers) |l| for (0..2) |h| {
        var ts: Stats = .{};
        compare(&ts, tapped[(l * 2 + h) * tokens_n * c.hidden ..][0 .. tokens_n * c.hidden], if (h == 0) want.attn[l] else want.moe[l], c.hidden, false);
        report(try std.fmt.allocPrint(a, "A layer {d} {s} residual", .{ l, if (h == 0) "attention" else "MoE" }), ts);
        ok = ok and ts.ok;
    };
    ok = try local(a, &map, c, tapped, got) and ok;
    try big.rewind(0);
    ok = sameBytes("A again", one, try exact.run(a, &big, ids, tokens_n, tokens_n, null, null, null)) and ok;

    // B: 16-row calls, then one row at a time past the ring's wrap, against the reference on B's own routes
    var small = try fwd.Model.init(gpa, device, &w, tokens_n, 16, ctl);
    defer small.deinit();
    const chunked = try exact.run(a, &small, ids, 16, 592, null, picks_buf, null);
    const want_b = try forced(a, &map, c, ids, picks_buf.slice(u32, c.layers * tokens_n * slots), "B", &ok);
    st = .{};
    compare(&st, chunked, want_b.logits, c.vocab, true);
    report(try std.fmt.allocPrint(a, "B 16-row calls, 1-row from 592 (ring {d})", .{small.ring}), st);
    ok = ok and st.ok;

    // C: 64 rows past a shared prefix, back to the prefix: the same rows again, then another suffix, == fresh
    var fork = try fwd.Model.init(gpa, device, &w, tokens_n, 16, ctl);
    defer fork.deinit();
    const first = try exact.run(a, &fork, ids[0 .. prefix + 64], 16, prefix + 64, null, null, null);
    try fork.rewind(prefix);
    ok = sameBytes("C same suffix resumed == first", try exact.run(a, &fork, ids[prefix..][0..64], 16, 64, null, null, null), first[prefix * c.vocab ..]) and ok;
    try fork.rewind(prefix);
    const forked = try exact.run(a, &fork, other[prefix..], 16, tokens_n - prefix, null, null, null);
    var fresh = try fwd.Model.init(gpa, device, &w, tokens_n, 16, ctl);
    defer fresh.deinit();
    const other_fresh = try exact.run(a, &fresh, other, 16, tokens_n, null, null, null);
    ok = sameBytes("C other suffix resumed == fresh", forked, other_fresh[prefix * c.vocab ..]) and ok;
    const refused = if (fork.rewind(prefix)) |_| false else |e| e == error.RingOverwritten;
    std.debug.print("{s} C a resume whose window the ring overwrote is refused\n", .{if (refused) "PASS" else "FAIL"});
    ok = ok and refused;
    // consecutive rewinds: 640 -> 576 keeps keys 64..575; on to 512 needs keys 0..63, which 576..639 overwrote
    const again = if (fork.rewind(576)) |_| (if (fork.rewind(512)) |_| false else |e| e == error.RingOverwritten) else |_| false;
    std.debug.print("{s} C 640 -> 576 resumes, then 576 -> 512 is refused\n", .{if (again) "PASS" else "FAIL"});
    ok = ok and again;
    // the start of a context, before any wrap: back to 1 keeps key 0, and resumes as a fresh run that stopped at 1
    var start = try fwd.Model.init(gpa, device, &w, tokens_n, 16, ctl);
    defer start.deinit();
    _ = try exact.run(a, &start, ids[0..100], 16, 100, null, null, null);
    try start.rewind(1);
    const resumed = try a.dupe(f32, try start.forward(ids[1..17], true, null));
    var stop = try fwd.Model.init(gpa, device, &w, tokens_n, 16, ctl);
    defer stop.deinit();
    _ = try stop.forward(ids[0..1], true, null);
    ok = sameBytes("C 100 -> 1 before a wrap resumes == a run stopped at 1", resumed, try stop.forward(ids[1..17], true, null)) and ok;

    // D: a late failure gives back everything: a buffer error injected at the first, a middle and the last buffer
    const base = fwd.live;
    for ([_]usize{ 1, 2 * c.layers + 1, 2 * c.layers + 22 }) |at| {
        var plain = ctl;
        plain.fail_after = at;
        const refused_init = if (fwd.Model.init(gpa, device, &w, tokens_n, 16, plain)) |m| blk: {
            var mm = m;
            mm.deinit();
            break :blk false;
        } else |e| e == error.Injected;
        const back = fwd.live == base;
        std.debug.print("{s} D init failing at buffer {d}: refused {}, model buffers alive {d} (before {d})\n", .{ if (refused_init and back) "PASS" else "FAIL", at, refused_init, fwd.live, base });
        ok = ok and refused_init and back;
    }
    // and a checkpoint whose expert spans two shards is refused by name after earlier layers made their tables
    const split_path = try std.fmt.allocPrint(a, "{s}-split", .{dir_path});
    try std.Io.Dir.cwd().createDirPath(io, split_path);
    var split_dir = try std.Io.Dir.cwd().openDir(io, split_path, .{});
    defer split_dir.close(io);
    try k1.fixture.write(gpa, io, split_dir, k1.fixture.split);
    const wbase = k1.weights.live;
    const split_refused = if (k1.weights.load(gpa, io, device, split_path)) |ws| blk: {
        var x = ws;
        x.deinit();
        break :blk false;
    } else |e| e == error.ExpertsAcrossShards;
    std.debug.print("{s} D a split expert is refused (ExpertsAcrossShards {}), weight buffers alive {d} (before {d})\n", .{ if (split_refused and k1.weights.live == wbase) "PASS" else "FAIL", split_refused, k1.weights.live, wbase });
    ok = ok and split_refused and k1.weights.live == wbase;

    // E, the qualification: a decisive checkpoint of the same geometry, every token and route exactly the reference's
    ok = try exact.gate(a, gpa, io, device, dir_path, shape, ids, ctl, planted.host) and ok;

    std.debug.print("{s} kolibri1 metal selftest{s}\n", .{ if (ok) "PASS" else "FAIL", if (ctl.glue + ctl.rows + ctl.moe != 0 or planted.host != .none) " (planted)" else "" });
    return if (ok) 0 else 1;
}
