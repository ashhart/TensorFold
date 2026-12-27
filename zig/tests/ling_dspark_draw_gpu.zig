//! Ling's drafter on this GPU: given the target's logits, every draft of a sampled stream is its token.
const std = @import("std");
const mtl = @import("metal");
const lanes = @import("lanes");
const ling = @import("ling");

const draw = ling.dspark_draw;
const Sampling = lanes.Sampling;
const depth = 5;
const rank = 256;

fn bf16(v: f32) u16 {
    return @truncate(@as(u32, @bitCast(v)) >> 16);
}

const Rig = struct {
    device: mtl.Device,
    queue: mtl.Queue,
    target: mtl.Pipeline,
    row_pipe: mtl.Pipeline,
    sampler: draw.Sampler,

    fn init() !Rig {
        const device = try mtl.Device.init();
        const target = try mtl.Library.fromSource(device, ling.sources.nemotron_sample, mtl.CompileOptions.mlx());
        defer target.deinit();
        const drafter = try mtl.Library.fromSource(device, ling.sources.dspark, .{ .math_functions = .precise });
        defer drafter.deinit();
        return .{
            .device = device,
            .queue = try device.queue(),
            .target = try mtl.Pipeline.init(device, target, "tf_sample_full", false),
            .row_pipe = try mtl.Pipeline.init(device, drafter, "tf_ling_dspark_markov_row", false),
            .sampler = try draw.Sampler.load(device),
        };
    }

    fn deinit(r: Rig) void {
        r.sampler.deinit();
        for ([_]mtl.Pipeline{ r.row_pipe, r.target }) |p| p.deinit();
        r.queue.deinit();
        r.device.deinit();
    }
};

/// Draws one block with the drafter at `from` and the target at `at` over the same logits; returns the equal rows.
fn block(rig: Rig, vocab: u32, s: Sampling, from: u64, at: u32, markov: bool) !u32 {
    const a = std.testing.allocator;
    const v_n: usize = vocab;
    var b: [8]mtl.Buffer = undefined;
    for (&b, [_]usize{ depth * v_n * 2, v_n * rank * 2, v_n * rank * 2, (depth + 1) * 4, v_n * 2, depth * 4, draw.top_bytes, draw.top_bytes }) |*x, len| x.* = try rig.device.buffer(len, mtl.ResourceOptions.shared);
    defer for (b) |x| x.deinit();
    const logits, const w1, const w2, const seq, const row, const tokens, const top_keys, const top_ids = b;
    var prng = std.Random.DefaultPrng.init(s.seed ^ from);
    const rng = prng.random();
    for (logits.slice(u16, depth * v_n)) |*x| x.* = bf16(@as(f32, @floatFromInt(rng.intRangeAtMost(i32, -80, 80))) / 8);
    // eighths and quarters: the Markov sum is exact in float whatever order it is added in
    for ([_]mtl.Buffer{ w1, w2 }) |w| for (w.slice(u16, v_n * rank)) |*x| {
        x.* = if (markov) bf16(@as(f32, @floatFromInt(rng.intRangeAtMost(i32, -2, 2))) / 8) else 0;
    };
    seq.slice(u32, 1)[0] = 7;

    var seeds: [2 * depth]u32 = undefined;
    var positions: [depth]u32 = undefined;
    var cfg: [4 * depth]f32 = undefined;
    var caps: [depth]u32 = undefined;
    const rule = lanes.gpu_rule.rule(s);
    for (0..depth) |i| {
        seeds[2 * i ..][0..2].* = rule.seedHalves();
        positions[i] = at + @as(u32, @intCast(i));
        cfg[4 * i ..][0..4].* = rule.cfg();
        caps[i] = rule.top_k;
    }
    const cb = rig.queue.commandBuffer();
    const e = cb.compute(.concurrent);
    const chain: draw.Chain = .{ .row_pipe = rig.row_pipe, .sampler = rig.sampler, .logits = .{ .buf = logits }, .w1 = .{ .buf = w1 }, .w2 = .{ .buf = w2 }, .seq = .{ .buf = seq }, .row = .{ .buf = row }, .top_keys = .{ .buf = top_keys }, .top_ids = .{ .buf = top_ids }, .vocab = vocab, .rank = rank };
    chain.encode(e, s, from, depth);
    e.setPipeline(rig.target);
    e.setBuffer(logits, 0, 0);
    e.setBytes(std.mem.asBytes(&seeds), 1);
    e.setBytes(std.mem.asBytes(&positions), 2);
    e.setBytes(std.mem.asBytes(&cfg), 3);
    e.setBytes(std.mem.asBytes(&caps), 4);
    e.setBuffer(tokens, 0, 5);
    e.setBuffer(tokens, 0, 6);
    e.setBytes(std.mem.asBytes(&vocab), 7);
    e.dispatchGroups(mtl.Size.of(depth, 1, 1), mtl.Size.of(1024, 1, 1));
    e.end();
    cb.commit();
    cb.wait();
    if (cb.failure() != null) return error.GpuFailed;

    const got = seq.slice(u32, depth + 1);
    if (!markov) {
        var same: u32 = 0;
        for (got[1..], tokens.slice(u32, depth)) |x, y| same += @intFromBool(x == y);
        return same;
    }
    const want = try a.alloc(f32, v_n);
    defer a.free(want);
    for (0..depth) |i| {
        const e_row = w1.slice(u16, v_n * rank)[got[i] * rank ..][0..rank];
        for (want, 0..) |*x, v| {
            x.* = wide(logits.slice(u16, depth * v_n)[i * v_n + v]);
            for (e_row, w2.slice(u16, v_n * rank)[v * rank ..][0..rank]) |p, q| x.* += wide(p) * wide(q);
            x.* = wide(nearest(x.*));
        }
        if (i + 1 == depth) for (want, row.slice(u16, v_n)) |x, y| try std.testing.expectEqual(x, wide(y));
        try std.testing.expectEqual(try lanes.gpu_full.sample(a, want, s, at + @as(u32, @intCast(i)), null), got[i + 1]);
    }
    return depth;
}

/// To the nearest BF16, ties to even.
fn nearest(v: f32) u16 {
    const b: u32 = @bitCast(v);
    return @truncate((b + 0x7fff + ((b >> 16) & 1)) >> 16);
}

fn wide(b: u16) f32 {
    return @bitCast(@as(u32, b) << 16);
}

const rules = [_]Sampling{
    .{ .temperature = 1.0, .top_p = 0.95, .top_k = 20, .seed = 1 },
    .{ .temperature = 0.7, .top_p = 1.0, .top_k = 0, .seed = 0x1234_5678_9abc_def0 },
    .{ .temperature = 1.3, .top_p = 0.9, .top_k = 0, .min_p = 0.05, .seed = 3 },
    .{ .temperature = 1.0, .top_p = 1.0, .top_k = 1, .seed = 4 },
    .{ .temperature = 1.0, .top_p = 0.95, .top_k = 20, .min_p = 0.05, .seed = 5 },
    .{ .temperature = 1.2, .top_p = 1.0, .top_k = 64, .seed = 6 },
    .{ .temperature = 1.2, .top_p = 1.0, .top_k = 65, .seed = 7 },
};

test "with the target's logits every sampled draft is the target's token, and one position off they are not" {
    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    const rig = try Rig.init();
    defer rig.deinit();
    for ([_]u32{ 1000, 4099, 157_184 }) |vocab| for (rules) |s| {
        try std.testing.expectEqual(@as(u32, depth), try block(rig, vocab, s, 170_000, 170_000, false));
    };
    var same: u32 = 0;
    for (0..8) |i| same += try block(rig, 4099, rules[1], 5000 + 50 * i, @intCast(5001 + 50 * i), false);
    try std.testing.expect(same < 4);
}

test "a chain's Markov rows and draws are the host's" {
    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    const rig = try Rig.init();
    defer rig.deinit();
    for ([_]u32{ 1000, 4099 }) |vocab| for (rules) |s| {
        _ = try block(rig, vocab, s, 31, 31, true);
    };
}
