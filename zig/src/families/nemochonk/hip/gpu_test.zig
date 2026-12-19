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
    var w = try weights.load(gpa, &g.r, &ck, &c, .{ .resident = c.experts / 2, .blocks = first + 1, .stage = true });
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
        m.g = try Gpu.open(1 << 30);
        var free: usize = 0;
        var total: usize = 0;
        try hip.runtime.check(m.g.r.api.hipMemGetInfo(&free, &total));
        // trunk, mixers, head and slack first, the rest split evenly over the MoE layers (2,378,760 bytes an expert)
        const room = free -| (8 << 30);
        m.resident = @min(m.c.experts, room / (2378760 * @as(usize, m.c.num_moe)));
        if (std.c.getenv("TF_NEMOCHONK_RESIDENT")) |r| m.resident = @min(m.resident, try std.fmt.parseInt(usize, std.mem.span(r), 10));
        m.w = try weights.load(gpa, &m.g.r, &m.ck, &m.c, .{ .resident = m.resident, .stage = true });
        m.st = try state.init(gpa, &m.g.r, &m.c, capacity, kv);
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
