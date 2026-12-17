//! The cached reference against the uncached oracle, and the routing, gate and dense-layer rules checked by hand.
const std = @import("std");
const cfg = @import("config.zig");
const model = @import("model.zig");
const ops = @import("ops.zig");
const reference = @import("reference.zig");
const oracle = @import("oracle.zig");
const synthetic = @import("synthetic.zig");

const tokens = [_]u32{ 3, 17, 5, 39, 0, 22, 8, 17 };

/// Reference logits for every position of `toks`, one cached step at a time.
fn cached(a: std.mem.Allocator, w: *const model.Weights, toks: []const u32) ![]f64 {
    var s = try reference.State.init(a, w.c, toks.len);
    defer s.deinit();
    const out = try a.alloc(f64, toks.len * w.c.vocab);
    for (toks, 0..) |t, i| try reference.step(w, &s, t, out[i * w.c.vocab ..][0..w.c.vocab]);
    return out;
}

fn expectSameBits(want: []const f64, got: []const f64) !void {
    try std.testing.expectEqual(want.len, got.len);
    for (want, got, 0..) |x, y, i| if (@as(u64, @bitCast(x)) != @as(u64, @bitCast(y))) {
        std.debug.print("logit {d}: {e} vs {e}\n", .{ i, x, y });
        return error.TestLogitsDiffer;
    };
}

fn agree(c: cfg.Config, seed: u64) !void {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const w = try synthetic.weights(a, c, seed);
    const got = try cached(a, &w, &tokens);
    try expectSameBits(try oracle.forward(a, &w, &tokens), got);
    var spread: f64 = 0;
    for (got) |v| {
        try std.testing.expect(std.math.isFinite(v) and v == ops.bf16(v));
        spread = @max(spread, @abs(v - got[0]));
    }
    try std.testing.expect(spread > 0.01);
}

test "forward: the cached reference equals the uncached oracle bit for bit at every position, release flags" {
    try agree(synthetic.tiny(), 0x5c9a);
}

test "forward: the two agree with every flag flipped: ungated, tied, no dense layer, no shared expert, plain MHA, all experts" {
    var c = synthetic.tiny();
    c.gated = false;
    c.tie = true;
    c.dense_layers = 0;
    c.shared = 0;
    c.kv_heads = c.heads;
    c.top_k = c.experts;
    c.routed_scale = 1;
    try agree(c, 0x77);
    c = synthetic.tiny();
    c.dense_layers = c.layers;
    try agree(c, 0x78);
}

test "routing: sigmoid scores pick by score + bias but weigh by the unbiased scores, normalized then scaled by 3.66" {
    const logits = [_]f64{ 0, 1, -1, 2 };
    const r = ops.route(&logits, &.{ 0, -0.3, 0.5, 0 }, 2, 3.66);
    try std.testing.expectEqualSlices(u32, &.{ 3, 2 }, r.ids[0..2]);
    const s3: f32 = @floatCast(1 / (1 + @exp(@as(f64, -2))));
    const s2: f32 = @floatCast(1 / (1 + @exp(@as(f64, 1))));
    const sum: f32 = s3 + s2;
    const scale: f32 = 3.66;
    try std.testing.expectEqual(@as(f64, (s3 / sum) * scale), r.weights[0]);
    try std.testing.expectEqual(@as(f64, (s2 / sum) * scale), r.weights[1]);
    try std.testing.expectApproxEqAbs(@as(f64, 3.66), r.weights[0] + r.weights[1], 1e-6);
    const plain = ops.route(&logits, &.{ 0, 0, 0, 0 }, 2, 3.66);
    try std.testing.expectEqualSlices(u32, &.{ 3, 1 }, plain.ids[0..2]);
    const tie = ops.route(&.{ 1, 1, 0 }, &.{ 0, 0, 0 }, 1, 1);
    try std.testing.expectEqual(@as(u32, 0), tie.ids[0]);
    try std.testing.expectEqual(@as(f64, 1), tie.weights[0]);
}

test "routing: layer 0 runs the dense MLP, later layers their top k; an unpicked expert cannot move the logits, a picked one does" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const c = synthetic.tiny();
    const w = try synthetic.weights(a, c, 0x91);
    var s = try reference.State.init(a, c, 1);
    const base = try a.alloc(f64, c.vocab);
    try reference.step(&w, &s, 11, base);
    try std.testing.expectEqualSlices(bool, &.{ true, false, false }, s.trace.dense);
    const picks = s.trace.picks[2];
    try std.testing.expectEqual(@as(usize, 3), picks.len);
    var picked: [8]bool = @splat(false);
    for (picks.ids[0..3]) |id| picked[id] = true;
    const unpicked = std.mem.indexOfScalar(bool, &picked, false).?;
    for ([_]usize{ unpicked, picks.ids[0] }) |id| {
        const layers = try a.dupe(model.Layer, w.layers);
        const experts = try a.dupe(model.Mlp, layers[2].ffn.moe.experts);
        const down = try a.alloc(f64, experts[id].down.len);
        @memset(down, 0.5);
        experts[id].down = down;
        layers[2].ffn.moe.experts = experts;
        var w2 = w;
        w2.layers = layers;
        var s2 = try reference.State.init(a, c, 1);
        const got = try a.alloc(f64, c.vocab);
        try reference.step(&w2, &s2, 11, got);
        try std.testing.expectEqual(id == unpicked, std.mem.eql(f64, base, got));
    }
}

test "gated attention: zero gate rows halve each head's output, which an ungated model with o_proj halved reproduces exactly" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const c = synthetic.tiny();
    const w = try synthetic.weights(a, c, 0x3a);
    const d: usize = c.head_dim;
    const h: usize = c.hidden;
    var flat = c;
    flat.gated = false;
    const gated_layers = try a.dupe(model.Layer, w.layers);
    const flat_layers = try a.dupe(model.Layer, w.layers);
    for (gated_layers, flat_layers, w.layers) |*g, *f, src| {
        const q = try a.dupe(f64, src.q);
        const fq = try a.alloc(f64, c.heads * d * h);
        for (0..c.heads) |hd| {
            @memset(q[(hd * 2 * d + d) * h ..][0 .. d * h], 0);
            @memcpy(fq[hd * d * h ..][0 .. d * h], src.q[hd * 2 * d * h ..][0 .. d * h]);
        }
        const o = try a.dupe(f64, src.o);
        for (o) |*v| v.* *= 0.5;
        g.q = q;
        f.q = fq;
        f.o = o;
    }
    var wg = w;
    wg.layers = gated_layers;
    var wf = w;
    wf.c = flat;
    wf.layers = flat_layers;
    try expectSameBits(try cached(a, &wf, &tokens), try cached(a, &wg, &tokens));
    try expectSameBits(try oracle.forward(a, &wf, &tokens), try oracle.forward(a, &wg, &tokens));
}

test "shared expert: a shared MLP whose down projection is zero adds nothing, so it equals a model without one" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const c = synthetic.tiny();
    const w = try synthetic.weights(a, c, 0x44);
    const zeroed = try a.dupe(model.Layer, w.layers);
    const none = try a.dupe(model.Layer, w.layers);
    for (zeroed, none, 0..) |*z, *n, l| if (c.isMoe(l)) {
        var sh = z.ffn.moe.shared.?;
        const down = try a.alloc(f64, sh.down.len);
        @memset(down, 0);
        sh.down = down;
        z.ffn.moe.shared = sh;
        n.ffn.moe.shared = null;
    };
    var wz = w;
    wz.layers = zeroed;
    var wn = w;
    wn.layers = none;
    wn.c.shared = 0;
    const with = try cached(a, &wz, &tokens);
    try expectSameBits(try cached(a, &wn, &tokens), with);
    try std.testing.expect(!std.mem.eql(f64, with, try cached(a, &w, &tokens)));
}

test "reference state: a failed allocation at any of its 2 * layers + 4 sites frees the rest; a whole state runs unchanged" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const c = synthetic.tiny();
    const w = try synthetic.weights(arena.allocator(), c, 0x5eed);
    const sites = 2 * c.layers + 4;
    for (0..sites) |site| {
        var failing: std.testing.FailingAllocator = .init(std.testing.allocator, .{ .fail_index = site });
        try std.testing.expectError(error.OutOfMemory, reference.State.init(failing.allocator(), c, tokens.len));
        try std.testing.expectEqual(site, failing.allocations);
        try std.testing.expectEqual(failing.allocations, failing.deallocations);
        try std.testing.expectEqual(failing.allocated_bytes, failing.freed_bytes);
    }
    var counted: std.testing.FailingAllocator = .init(std.testing.allocator, .{ .fail_index = sites });
    var s = try reference.State.init(counted.allocator(), c, tokens.len);
    try std.testing.expectEqual(sites, counted.allocations);
    counted.fail_index = std.math.maxInt(usize); // each step allocates its own rows and frees them
    const got = try arena.allocator().alloc(f64, tokens.len * c.vocab);
    for (tokens, 0..) |t, i| try reference.step(&w, &s, t, got[i * c.vocab ..][0..c.vocab]);
    s.deinit();
    try std.testing.expectEqual(counted.allocated_bytes, counted.freed_bytes);
    try expectSameBits(try cached(arena.allocator(), &w, &tokens), got);
}
