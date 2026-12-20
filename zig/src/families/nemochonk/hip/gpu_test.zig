//! NemoChonk's GPU checks on the real 3.12 bpw quant (TF_NEMOCHONK_EXL3): a MoE layer in float64, the forward.
const std = @import("std");
const hip = @import("hip");
const core = @import("core");
const config_hf = @import("../config_hf.zig");
const config = @import("../config.zig");
const weights = @import("weights.zig");
const ffn = @import("ffn.zig");
const forward = @import("forward.zig");
const state = @import("state.zig");
const probe = @import("probe.zig");
const project = @import("project.zig").project;

const rig = @import("gpu_rig_test.zig");
const Gpu = rig.Gpu;
const Dense = rig.Dense;
const checkpointDir = rig.checkpointDir;
const act = rig.act;
const relu2 = rig.relu2;
const rmsNorm = rig.rmsNorm;
const floats = rig.floats;
const rel = rig.rel;
const nc = hip.launches.nemochonk;
const gpa = std.testing.allocator;
const io = std.testing.io;

test "NemoChonk decode projections equal the generic ones (K-split EXL3 z, down, shared w2; fp16 decay, beta, gate)" {
    const dir = checkpointDir() orelse return error.SkipZigTest;
    const c = try config_hf.loadFromDir(gpa, io, dir);
    var ck = try core.checkpoint.Checkpoint.openModel(gpa, io, dir);
    defer ck.close();
    var first: usize = 0;
    while (c.blocks()[first].ffn != .moe) first += 1;
    const g = try Gpu.open(256 << 20);
    defer g.close();
    var w = try weights.load(gpa, &g.r, &ck, &c, .{ .resident = 0, .blocks = first + 1 });
    defer w.deinit();
    const m = w.layers[first].ffn.moe;
    const cases = [_]weights.Projection{ w.layers[0].mixer.gdp.z, m.down, m.shared_w2, w.layers[0].mixer.gdp.decay, w.layers[0].mixer.gdp.beta, m.gate };
    const o = g.ops();
    // fp32 or bf16 input, fp32 output or the input's kind: bf16 rounding of the output allows one step a value
    const forms = [_]struct { kind: hip.ops.Kind, f32_out: bool, limit: f64 }{
        .{ .kind = .f32, .f32_out = true, .limit = 1e-5 },
        .{ .kind = .bf16, .f32_out = true, .limit = 1e-5 },
        .{ .kind = .bf16, .f32_out = false, .limit = 4e-3 },
    };
    for (cases) |p| for ([_]usize{ 1, 2, 3, 5, 8 }) |rows| for (forms) |f| {
        const bits: u32 = if (p.exl3) |h| h.halves / 2 else 16;
        const sk: usize = if (p.exl3) |h| nc.slices(h.halves, rows, p.k, p.n) else 0;
        if (rows <= 2) try std.testing.expect(if (p.exl3 != null) sk > 1 else nc.gemvFits(rows, p.n, p.k));
        const x = try gpa.alloc(f32, rows * p.k);
        defer gpa.free(x);
        for (x, 0..) |*v, i| v.* = @sin(@as(f32, @floatFromInt(i)) * 0.37) * 0.5;
        const xb = try gpa.alloc(u16, rows * p.k);
        defer gpa.free(xb);
        for (xb, x) |*u, v| u.* = @truncate(@as(u32, @bitCast(v)) >> 16);
        var dx = if (f.kind == .f32) try g.upload(x) else try g.upload(xb);
        defer dx.free();
        g.arena.reset();
        const xt: hip.ops.Tensor = .{ .ptr = @intFromPtr(dx.ptr), .kind = f.kind };
        const one = try o.project(xt, p, rows, f.f32_out);
        const split = try project(o, xt, p, rows, f.f32_out);
        try std.testing.expectEqual(one.kind, split.kind);
        try g.stream.synchronize();
        const a1 = try values(g, one, rows * p.n);
        defer gpa.free(a1);
        const a2 = try values(g, split, rows * p.n);
        defer gpa.free(a2);
        var d2: f64 = 0;
        var n2: f64 = 0;
        for (a1, a2) |u, v| {
            d2 += (u - v) * (u - v);
            n2 += u * u;
        }
        const r = @sqrt(d2 / n2);
        std.debug.print("  nemochonk decode projection {d}x{d} ({d} bits, {d} rows, {d} slices, {s} in, {s} out): relative rms {e:.3}\n", .{ p.k, p.n, bits, rows, sk, @tagName(f.kind), @tagName(one.kind), r });
        try std.testing.expect(r < f.limit);
    };
}

/// `t`'s first `n` values as f64, fp32 or bf16 on the device.
fn values(g: *Gpu, t: hip.ops.Tensor, n: usize) ![]f64 {
    const out = try gpa.alloc(f64, n);
    errdefer gpa.free(out);
    if (t.kind == .f32) {
        const h = try g.download(f32, t.ptr, n);
        defer gpa.free(h);
        for (out, h) |*v, u| v.* = u;
    } else {
        const h = try g.download(u16, t.ptr, n);
        defer gpa.free(h);
        for (out, h) |*v, u| v.* = act(u, true);
    }
    return out;
}

test "NemoChonk MoE layer: routed (VRAM and host tiers) and shared experts equal the float64 formula" {
    const dir = checkpointDir() orelse return error.SkipZigTest;
    const c = try config_hf.loadFromDir(gpa, io, dir);
    var ck = try core.checkpoint.Checkpoint.openModel(gpa, io, dir);
    defer ck.close();
    var first: usize = 0;
    while (c.blocks()[first].ffn != .moe) first += 1;
    const g = try Gpu.open(256 << 20);
    defer g.close();
    // half the experts on the device, half read from host memory
    var w = try weights.load(gpa, &g.r, &ck, &c, .{ .resident = c.experts / 2, .blocks = first + 1, .stage = 2 });
    defer w.deinit();
    const m = w.layers[first].ffn.moe;
    const sh = ffn.Shape.of(&c);
    const o = g.ops();
    const rows = 2;
    var rng = std.Random.DefaultPrng.init(0x4E43);
    const s = try gpa.alloc(u16, rows * weights.streams * sh.d);
    defer gpa.free(s);
    for (s) |*v| v.* = @truncate(@as(u32, @bitCast(rng.random().floatNorm(f32))) >> 16);
    const xf = try gpa.alloc(u16, rows * sh.d);
    defer gpa.free(xf);
    for (xf) |*v| v.* = @truncate(@as(u32, @bitCast(rng.random().floatNorm(f32))) >> 16);
    var ds = try g.upload(s);
    defer ds.free();
    var dxf = try g.upload(xf);
    defer dxf.free();
    const x_sc = try ffn.shortcut(o, m, sh, @intFromPtr(ds.ptr), forward.streamKind(o), rows);
    var route: ffn.Route = undefined;
    const u = try ffn.moe(o, m, sh, x_sc, .{ .ptr = @intFromPtr(dxf.ptr), .kind = x_sc.kind }, rows, &route, w.staging);
    try g.stream.synchronize();
    const bf = o.bf16;
    const xs = try g.download(u16, x_sc.ptr, rows * sh.d);
    defer gpa.free(xs);
    const pick = try g.download(i32, route.pick, rows * sh.top_k);
    defer gpa.free(pick);
    const wts = try g.download(f32, route.wts, rows * sh.top_k);
    defer gpa.free(wts);
    const got = try g.download(f32, u.ptr, rows * sh.d);
    defer gpa.free(got);

    var arena: std.heap.ArenaAllocator = .init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    var name_buf: [160]u8 = undefined;
    const stem = try std.fmt.bufPrint(&name_buf, "model.language_model.layers.{d}.ffn", .{c.blocks()[first].block_idx});
    const stem_len = stem.len;
    var nb: [192]u8 = undefined;
    const gate = try floats(a, &ck, try std.fmt.bufPrint(&nb, "{s}.gate.weight", .{stem}));
    const bias = try floats(a, &ck, try std.fmt.bufPrint(&nb, "{s}.router_biases", .{stem}));
    const lnorm = try floats(a, &ck, try std.fmt.bufPrint(&nb, "{s}.routed_expert_norm.weight", .{stem}));
    const x = try a.alloc([]f64, rows);
    const zsum = try a.alloc([]f64, rows);
    for (0..rows) |r| {
        x[r] = try a.alloc(f64, sh.d);
        for (x[r], xs[r * sh.d ..][0..sh.d]) |*v, b| v.* = act(b, bf);
        zsum[r] = try a.alloc(f64, sh.latent);
        @memset(zsum[r], 0);
        // the router in float64 against the device's picks and weights
        var score: [1024]f64 = undefined;
        var sum: f64 = 0;
        for (0..sh.experts) |e| {
            var l: f64 = 0;
            for (x[r], gate[e * sh.d ..][0..sh.d]) |xv, gv| l += xv * gv;
            score[e] = 1 / (1 + @exp(-l));
        }
        for (pick[r * sh.top_k ..][0..sh.top_k]) |p| sum += score[@intCast(p)];
        for (pick[r * sh.top_k ..][0..sh.top_k], wts[r * sh.top_k ..][0..sh.top_k], 0..) |p, wv, j| {
            try std.testing.expectApproxEqRel(score[@intCast(p)] / sum * sh.scale, @as(f64, wv), 1e-4);
            if (j > 0) try std.testing.expect(score[@intCast(pick[r * sh.top_k + j - 1])] + bias[@intCast(pick[r * sh.top_k + j - 1])] >= score[@intCast(p)] + bias[@intCast(p)] - 1e-6);
        }
    }
    const down = try Dense.of(a, &ck, try std.fmt.bufPrint(&nb, "{s}.routed_expert_down_proj", .{stem}));
    const z = try a.alloc([]f64, rows);
    for (0..rows) |r| z[r] = try down.apply(a, x[r]);
    for (0..rows) |r| for (0..sh.top_k) |j| {
        const e: usize = @intCast(pick[r * sh.top_k + j]);
        const w1 = try Dense.of(a, &ck, try std.fmt.bufPrint(&nb, "{s}.experts.{d}.w1", .{ stem[0..stem_len], e }));
        const h = try w1.apply(a, z[r]);
        relu2(h, sh.clamp);
        const w2 = try Dense.of(a, &ck, try std.fmt.bufPrint(&nb, "{s}.experts.{d}.w2", .{ stem[0..stem_len], e }));
        const y = try w2.apply(a, h);
        for (zsum[r], y) |*acc, v| acc.* += v * wts[r * sh.top_k + j];
        a.free(w1.w);
        a.free(w2.w);
    };
    const up = try Dense.of(a, &ck, try std.fmt.bufPrint(&nb, "{s}.routed_expert_up_proj", .{stem}));
    const s1 = try Dense.of(a, &ck, try std.fmt.bufPrint(&nb, "{s}.shared_w1", .{stem}));
    const s2 = try Dense.of(a, &ck, try std.fmt.bufPrint(&nb, "{s}.shared_w2", .{stem}));
    var worst_err: f64 = 0;
    var worst_cos: f64 = 1;
    for (0..rows) |r| {
        rmsNorm(zsum[r], lnorm, sh.eps);
        const want = try up.apply(a, zsum[r]);
        const xff = try a.alloc(f64, sh.d);
        for (xff, xf[r * sh.d ..][0..sh.d]) |*v, b| v.* = act(b, true);
        const hs = try s1.apply(a, xff);
        relu2(hs, sh.clamp);
        for (want, try s2.apply(a, hs)) |*v, add| v.* += add;
        const q = rel(want, got[r * sh.d ..][0..sh.d]);
        worst_err = @max(worst_err, q.err);
        worst_cos = @min(worst_cos, q.cos);
    }
    std.debug.print("  nemochonk MoE block {d}: worst relative rms error {e:.3}, worst cosine {d:.6}\n", .{ c.blocks()[first].block_idx, worst_err, worst_cos });
    // bf16 activations at z, the expert hidden, the routed sum and the latent norm: a few 1e-3
    try std.testing.expect(worst_err < 2e-2 and worst_cos > 0.9998);
}

/// The whole model on one device and a state: what the forward tests feed tokens through.
const Model = struct {
    g: *Gpu,
    c: config.Config,
    ck: core.checkpoint.Checkpoint,
    w: weights.Weights,
    st: state.State,
    resident: usize,
    s: hip.memory.DeviceBuffer,
    most: usize,

    fn open(dir: []const u8, capacity: usize, kv: c_int, most: usize) !*Model {
        const m = try gpa.create(Model);
        errdefer gpa.destroy(m);
        m.c = try config_hf.loadFromDir(gpa, io, dir);
        m.ck = try core.checkpoint.Checkpoint.openModel(gpa, io, dir);
        errdefer m.ck.close();
        m.g = try Gpu.open(1 << 30);
        errdefer m.g.close();
        var free: usize = 0;
        var total: usize = 0;
        try hip.runtime.check(m.g.r.api.hipMemGetInfo(&free, &total));
        // trunk, mixers, head and slack first, the rest split evenly over the MoE layers (2,378,760 bytes an expert)
        const room = free -| (8 << 30);
        m.resident = @min(m.c.experts, room / (2378760 * @as(usize, m.c.num_moe)));
        if (std.c.getenv("TF_NEMOCHONK_RESIDENT")) |r| m.resident = @min(m.resident, try std.fmt.parseInt(usize, std.mem.span(r), 10));
        m.w = try weights.load(gpa, &m.g.r, &m.ck, &m.c, .{ .resident = m.resident, .stage = most });
        errdefer m.w.deinit();
        m.st = try state.init(gpa, &m.g.r, &m.c, capacity, kv);
        errdefer m.st.deinit();
        m.most = most;
        m.s = try hip.memory.DeviceBuffer.alloc(&m.g.r, forward.streamBytes(most, m.c.hidden));
        return m;
    }

    fn close(m: *Model) void {
        m.s.free();
        m.st.deinit();
        m.w.deinit();
        m.g.close();
        m.ck.close();
        gpa.destroy(m);
    }

    /// `tokens` through every block at the state's position: the last row's logits (owned).
    fn feed(m: *Model, tokens: []const u32) ![]f32 {
        const d = m.c.hidden;
        const x = try gpa.alloc(f32, tokens.len * d);
        defer gpa.free(x);
        try forward.embedRows(&m.w, tokens, d, x);
        var dx = try m.g.upload(x);
        defer dx.free();
        m.g.arena.reset();
        const o = m.g.ops();
        const s = @intFromPtr(m.s.ptr);
        try forward.begin(o, s, @intFromPtr(dx.ptr), tokens.len, d);
        const lg = try forward.run(o, &m.w, &m.c, s, &m.st, tokens.len, 1);
        try m.g.stream.synchronize();
        return m.g.download(f32, lg.ptr, m.c.vocab);
    }
};

fn argmax(v: []const f32) u32 {
    var best: usize = 0;
    for (v, 0..) |x, i| if (x > v[best]) {
        best = i;
    };
    return @intCast(best);
}

fn cosine(a: []const f32, b: []const f32) f64 {
    var ab: f64 = 0;
    var aa: f64 = 0;
    var bb: f64 = 0;
    for (a, b) |x, y| {
        ab += @as(f64, x) * y;
        aa += @as(f64, x) * x;
        bb += @as(f64, y) * y;
    }
    return ab / @sqrt(aa * bb);
}

test "NemoChonk forward: a prompt in one call equals it token by token; greedy continuation" {
    const dir = checkpointDir() orelse return error.SkipZigTest;
    // "<s>The capital of France is Paris. The capital of Germany is" in Tekken ids
    const prompt = [_]u32{ 1, 2599, 9056, 1398, 10188, 1460, 13125, 1046, 1879, 9056, 1398, 26048, 1460 };
    const m = try Model.open(dir, 64, nc.kv_bf16, prompt.len);
    defer m.close();
    const whole = try m.feed(&prompt);
    defer gpa.free(whole);
    try m.st.reset();
    var steps: []f32 = &.{};
    defer gpa.free(steps);
    for (prompt) |t| {
        gpa.free(steps);
        steps = try m.feed(&.{t});
    }
    for (whole) |v| try std.testing.expect(std.math.isFinite(v));
    const cos = cosine(whole, steps);
    var out: [24]u32 = undefined;
    out[0] = argmax(steps);
    for (1..out.len) |i| {
        const lg = try m.feed(&.{out[i - 1]});
        defer gpa.free(lg);
        out[i] = argmax(lg);
    }
    std.debug.print("  nemochonk forward: {d} experts a layer resident; one call vs token by token: cosine {d:.6}, next {d} vs {d}\n", .{ m.resident, cos, argmax(whole), argmax(steps) });
    std.debug.print("  nemochonk greedy ids:", .{});
    for (out) |t| std.debug.print(" {d}", .{t});
    std.debug.print("\n", .{});
    try std.testing.expect(cos > 0.999 and argmax(whole) == argmax(steps));
}

/// Seconds of each block kind (mixer, then FFN) over one forward of `rows` tokens, each block synchronized.
fn profile(m: *Model, rows: usize, out: *[6]f64) !void {
    const d = m.c.hidden;
    const tokens = try gpa.alloc(u32, rows);
    defer gpa.free(tokens);
    for (tokens, 0..) |*t, i| t.* = @intCast(1000 + (i * 7919) % 100000);
    const x = try gpa.alloc(f32, rows * d);
    defer gpa.free(x);
    try forward.embedRows(&m.w, tokens, d, x);
    var dx = try m.g.upload(x);
    defer dx.free();
    m.g.arena.reset();
    const o = m.g.ops();
    const s = @intFromPtr(m.s.ptr);
    try forward.begin(o, s, @intFromPtr(dx.ptr), rows, d);
    for (m.w.layers) |l| {
        const t0 = std.Io.Clock.awake.now(io);
        const mark = o.arena.mark();
        try forward.block(o, l, &m.c, s, &m.st, rows, null, m.w.staging);
        o.arena.release(mark);
        try m.g.stream.synchronize();
        const dt: f64 = @floatFromInt(t0.durationTo(std.Io.Clock.awake.now(io)).toNanoseconds());
        const kind: usize = @as(usize, @intFromBool(l.mixer == .dsa)) * 3 + @backingInt(l.ffn);
        out[kind] += dt * 1e-9;
    }
    m.st.pos += rows;
    m.st.flip ^= 1;
}

test "NemoChonk profile: seconds a block kind takes, 256 prompt rows and one decode token (TF_NEMOCHONK_PROFILE)" {
    const dir = checkpointDir() orelse return error.SkipZigTest;
    if (std.c.getenv("TF_NEMOCHONK_PROFILE") == null) return error.SkipZigTest;
    const m = try Model.open(dir, 4096, nc.kv_fp8, 256);
    defer m.close();
    const names = [6][]const u8{ "gdp+none", "gdp+dense", "gdp+moe", "dsa+none", "dsa+dense", "dsa+moe" };
    for ([_]usize{ 256, 256, 1, 1, 1 }, 0..) |rows, pass| {
        var t: [6]f64 = @splat(0);
        try profile(m, rows, &t);
        if (pass == 0 or pass == 2) continue; // warm-ups
        var sum: f64 = 0;
        for (t) |v| sum += v;
        std.debug.print("  nemochonk profile {d} rows: {d:.4} s;", .{ rows, sum });
        for (names, t) |n, v| if (v > 0) std.debug.print(" {s} {d:.4}", .{ n, v });
        std.debug.print("\n", .{});
    }
}

/// GPU milliseconds of each probe label over one decode token, largest first.
fn breakdown(m: *Model, dx: u64) !void {
    var p: probe.Probe = .{ .stream = m.g.stream, .events = try gpa.alloc(hip.Event, 2048), .labels = try gpa.alloc([]const u8, 2048) };
    defer gpa.free(p.labels);
    defer gpa.free(p.events);
    for (p.events, 0..) |*e, i| e.* = hip.Event.init(&m.g.r, true) catch |err| {
        for (p.events[0..i]) |*x| x.deinit();
        return err;
    };
    defer for (p.events) |*e| e.deinit();
    probe.on = &p;
    defer probe.on = null;
    try decodeOnce(m, dx);
    probe.mark("head");
    try m.g.stream.synchronize();
    var names: std.StringArrayHashMapUnmanaged([2]f64) = .empty;
    defer names.deinit(gpa);
    var total: f64 = 0;
    for (1..p.n) |i| {
        const ms: f64 = try hip.Event.elapsedMs(p.events[i - 1], p.events[i]);
        total += ms;
        const e = try names.getOrPutValue(gpa, p.labels[i], .{ 0, 0 });
        e.value_ptr[0] += ms;
        e.value_ptr[1] += 1;
    }
    const Ctx = struct {
        v: [][2]f64,
        pub fn lessThan(c: @This(), a: usize, b: usize) bool {
            return c.v[a][0] > c.v[b][0];
        }
    };
    names.sort(Ctx{ .v = names.values() });
    std.debug.print("  nemochonk decode breakdown: {d:.2} ms GPU over {d} points\n", .{ total, p.n });
    for (names.keys(), names.values()) |k, v| std.debug.print("    {s:<20} {d:7.3} ms  x{d:<3} {d:6.1} us each\n", .{ k, v[0], v[1], v[0] / v[1] * 1e3 });
}

/// One decode token's forward from the device token embedding `dx`, its logits left on the device.
fn decodeOnce(m: *Model, dx: u64) !void {
    const o = m.g.ops();
    m.g.arena.reset();
    const s = @intFromPtr(m.s.ptr);
    try forward.begin(o, s, dx, 1, m.c.hidden);
    _ = try forward.run(o, &m.w, &m.c, s, &m.st, 1, 1);
}

test "NemoChonk decode graph: launches a token and direct vs replayed time (TF_NEMOCHONK_PROFILE)" {
    const dir = checkpointDir() orelse return error.SkipZigTest;
    if (std.c.getenv("TF_NEMOCHONK_PROFILE") == null) return error.SkipZigTest;
    const m = try Model.open(dir, 4096, nc.kv_fp8, 8);
    defer m.close();
    const x = try gpa.alloc(f32, m.c.hidden);
    defer gpa.free(x);
    try forward.embedRows(&m.w, &.{19639}, m.c.hidden, x);
    var dx = try m.g.upload(x);
    defer dx.free();
    const n = 32;
    for (0..4) |_| try decodeOnce(m, @intFromPtr(dx.ptr));
    try m.g.stream.synchronize();
    const t0 = std.Io.Clock.awake.now(io);
    for (0..n) |_| try decodeOnce(m, @intFromPtr(dx.ptr));
    try m.g.stream.synchronize();
    const direct: f64 = @floatFromInt(t0.durationTo(std.Io.Clock.awake.now(io)).toNanoseconds());
    try breakdown(m, @intFromPtr(dx.ptr));
    try hip.graph.beginCapture(m.g.stream, .thread_local);
    decodeOnce(m, @intFromPtr(dx.ptr)) catch |err| {
        if (hip.graph.endCapture(m.g.stream)) |g| {
            var gg = g;
            gg.deinit();
        } else |_| {}
        return err;
    };
    var g = try hip.graph.endCapture(m.g.stream);
    defer g.deinit();
    const nodes = try gpa.alloc(hip.graph.Node, 8192);
    defer gpa.free(nodes);
    const count = (try g.nodes(nodes)).len;
    var e = try g.instantiate();
    defer e.deinit();
    try e.upload(m.g.stream);
    try e.launchOn(m.g.stream);
    try m.g.stream.synchronize();
    const t1 = std.Io.Clock.awake.now(io);
    for (0..n) |_| try e.launchOn(m.g.stream);
    try m.g.stream.synchronize();
    const replay: f64 = @floatFromInt(t1.durationTo(std.Io.Clock.awake.now(io)).toNanoseconds());
    std.debug.print("  nemochonk decode: {d} nodes a token; direct {d:.2} ms, graph {d:.2} ms a token\n", .{ count, direct / n * 1e-6, replay / n * 1e-6 });
}

test "NemoChonk host expert copy: DMA vs a gather kernel from mapped host memory (TF_NEMOCHONK_PROFILE)" {
    if (std.c.getenv("TF_NEMOCHONK_PROFILE") == null) return error.SkipZigTest;
    const g = try Gpu.open(64 << 20);
    defer g.close();
    // a decode layer's host share: about 3 experts, w1 and w2 of 1,179,648 bytes each
    const piece: usize = 1179648;
    const pieces = 6;
    var host = try hip.memory.HostBuffer.allocMapped(&g.r, 32 * piece);
    defer host.free();
    @memset(host.bytes, 0x5a);
    const base = try host.device();
    var dst = try hip.memory.DeviceBuffer.alloc(&g.r, 32 * piece);
    defer dst.free();
    var srcs: [pieces]u64 = undefined;
    for (&srcs, 0..) |*a, i| a.* = base + (i * 5 % 32) * piece;
    var dsrcs = try g.upload(&srcs);
    defer dsrcs.free();
    var e0 = try hip.Event.init(&g.r, true);
    defer e0.deinit();
    var e1 = try hip.Event.init(&g.r, true);
    defer e1.deinit();
    const o = g.ops();
    const reps = 20;
    for (0..3) |mode| {
        for (0..2) |pass| {
            try e0.record(g.stream);
            for (0..reps) |_| switch (mode) {
                0 => for (srcs, 0..) |a, i| try dst.copyFromAsync(i * piece, a, piece, g.stream),
                1 => try hip.plan_ops.gather(o, @intFromPtr(dsrcs.ptr), @intFromPtr(dst.ptr), piece / 4, pieces),
                else => try dst.copyFromAsync(0, base, pieces * piece, g.stream),
            };
            try e1.record(g.stream);
            try e1.synchronize();
            if (pass == 0) continue;
            const ms: f64 = try hip.Event.elapsedMs(e0, e1);
            const names = [3][]const u8{ "DMA, 6 pieces", "gather kernel", "DMA, one copy" };
            std.debug.print("  nemochonk host copy {s}: {d:.1} us a layer, {d:.1} GB/s\n", .{ names[mode], ms * 1e3 / reps, @as(f64, pieces * piece * reps) / (ms * 1e-3) / 1e9 });
        }
    }
}

/// Adds each MoE layer's picks over `ids` (chunks of 256 rows from position 0) to `counts` [num_moe, experts].
fn routeCounts(m: *Model, ids: []const u32, counts: []u64) !void {
    const d = m.c.hidden;
    try m.st.reset();
    var at: usize = 0;
    while (at < ids.len) {
        const rows = @min(m.most, ids.len - at);
        const x = try gpa.alloc(f32, rows * d);
        defer gpa.free(x);
        try forward.embedRows(&m.w, ids[at..][0..rows], d, x);
        var dx = try m.g.upload(x);
        defer dx.free();
        m.g.arena.reset();
        const o = m.g.ops();
        const s = @intFromPtr(m.s.ptr);
        try forward.begin(o, s, @intFromPtr(dx.ptr), rows, d);
        var layer: usize = 0;
        for (m.w.layers) |l| {
            const mark = o.arena.mark();
            var route: ffn.Route = undefined;
            const moe = l.ffn == .moe;
            try forward.block(o, l, &m.c, s, &m.st, rows, if (moe) &route else null, m.w.staging);
            if (moe) {
                try m.g.stream.synchronize();
                const pick = try m.g.download(i32, route.pick, rows * m.c.topk);
                defer gpa.free(pick);
                for (pick) |e| counts[layer * m.c.experts + @as(usize, @intCast(e))] += 1;
                layer += 1;
            }
            o.arena.release(mark);
        }
        m.st.pos += rows;
        m.st.flip ^= 1;
        at += rows;
    }
}

/// The share of `counts`' picks outside each layer's VRAM set: `rank`'s first `resident` experts, or ids under it.
fn hostShare(counts: []const u64, rank: ?[]const u64, experts: usize, resident: usize) !f64 {
    var host: u64 = 0;
    var total: u64 = 0;
    const order = try gpa.alloc(u32, experts);
    defer gpa.free(order);
    for (0..counts.len / experts) |layer| {
        const c = counts[layer * experts ..][0..experts];
        for (order, 0..) |*e, i| e.* = @intCast(i);
        if (rank) |r| {
            const by = r[layer * experts ..][0..experts];
            std.mem.sort(u32, order, by, struct {
                fn more(v: []const u64, a: u32, b: u32) bool {
                    return v[a] > v[b] or (v[a] == v[b] and a < b);
                }
            }.more);
        }
        for (order, 0..) |e, i| {
            total += c[e];
            if (i >= resident) host += c[e];
        }
    }
    return @as(f64, @floatFromInt(host)) / @as(f64, @floatFromInt(total));
}

test "NemoChonk routing: host share by placement over texts (TF_NEMOCHONK_ROUTE_TEXTS, colon-separated paths)" {
    const dir = checkpointDir() orelse return error.SkipZigTest;
    const list = std.mem.span(std.c.getenv("TF_NEMOCHONK_ROUTE_TEXTS") orelse return error.SkipZigTest);
    const m = try Model.open(dir, 8192, nc.kv_fp8, 256);
    defer m.close();
    var tok = try core.tokenizer.loadTokenizer(io, gpa, dir);
    defer tok.deinit();
    const per = m.c.num_moe * m.c.experts;
    var texts: std.ArrayList([]u64) = .empty;
    defer {
        for (texts.items) |c| gpa.free(c);
        texts.deinit(gpa);
    }
    var it = std.mem.splitScalar(u8, list, ':');
    while (it.next()) |path| {
        const bytes = try std.Io.Dir.cwd().readFileAlloc(io, path, gpa, .limited(1 << 22));
        defer gpa.free(bytes);
        const ids = try tok.encode(gpa, bytes);
        defer gpa.free(ids);
        const counts = try gpa.alloc(u64, per);
        @memset(counts, 0);
        try texts.append(gpa, counts);
        try routeCounts(m, ids[0..@min(ids.len, 4096)], counts);
        std.debug.print("  nemochonk routing {s}: {d} tokens\n", .{ path, @min(ids.len, 4096) });
    }
    const all = try gpa.alloc(u64, per);
    defer gpa.free(all);
    @memset(all, 0);
    for (texts.items) |c| for (all, c) |*a, v| {
        a.* += v;
    };
    const others = try gpa.alloc(u64, per);
    defer gpa.free(others);
    for ([_]usize{ 362, 386 }) |r| for (texts.items, 0..) |c, i| {
        for (others, all, c) |*x, a, v| x.* = a - v;
        std.debug.print("  nemochonk routing text {d}, {d} resident: host share ids {d:.3}, own profile {d:.3}, other texts {d:.3}\n", .{ i, r, try hostShare(c, null, m.c.experts, r), try hostShare(c, c, m.c.experts, r), try hostShare(c, others, m.c.experts, r) });
    };
    const out = try std.Io.Dir.cwd().createFile(io, "nemochonk-route-counts.bin", .{});
    defer out.close(io);
    try out.writeStreamingAll(io, std.mem.sliceAsBytes(all));
}
