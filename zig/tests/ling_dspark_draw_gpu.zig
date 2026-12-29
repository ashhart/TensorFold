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
        errdefer device.deinit();
        const queue = try device.queue();
        errdefer queue.deinit();
        const target = try mtl.Library.fromSource(device, ling.sources.nemotron_sample, mtl.CompileOptions.mlx());
        defer target.deinit();
        const drafter = try mtl.Library.fromSource(device, ling.sources.dspark, .{ .math_functions = .precise });
        defer drafter.deinit();
        const full = try mtl.Pipeline.init(device, target, "tf_sample_full", false);
        errdefer full.deinit();
        const row_pipe = try mtl.Pipeline.init(device, drafter, "tf_ling_dspark_markov_row", false);
        errdefer row_pipe.deinit();
        return .{ .device = device, .queue = queue, .target = full, .row_pipe = row_pipe, .sampler = try draw.Sampler.load(device) };
    }

    fn deinit(r: Rig) void {
        r.sampler.deinit();
        for ([_]mtl.Pipeline{ r.row_pipe, r.target }) |p| p.deinit();
        r.queue.deinit();
        r.device.deinit();
    }
};

/// Writes a row's special values over its random ones.
const Plant = *const fn ([]u16) void;

/// Draws one block with the drafter at `from` and the target at `at` over the same logits; returns the equal rows.
fn block(rig: Rig, vocab: u32, s: Sampling, from: u64, at: u32, markov: bool, plant: ?Plant) !u32 {
    const a = std.testing.allocator;
    const v_n: usize = vocab;
    var b: [8]mtl.Buffer = undefined;
    var made: usize = 0;
    defer for (b[0..made]) |x| x.deinit();
    for (&b, [_]usize{ depth * v_n * 2, v_n * rank * 2, v_n * rank * 2, (depth + 1) * 4, v_n * 2, depth * 4, draw.top_bytes, draw.top_bytes }) |*x, len| {
        x.* = try rig.device.buffer(len, mtl.ResourceOptions.shared);
        made += 1;
    }
    const logits, const w1, const w2, const seq, const row, const tokens, const top_keys, const top_ids = b;
    var prng = std.Random.DefaultPrng.init(s.seed ^ from);
    const rng = prng.random();
    for (logits.slice(u16, depth * v_n)) |*x| x.* = bf16(@as(f32, @floatFromInt(rng.intRangeAtMost(i32, -80, 80))) / 8);
    if (plant) |f| for (0..depth) |i| f(logits.slice(u16, depth * v_n)[i * v_n ..][0..v_n]);
    // eighths and quarters: the Markov sum is exact in float whatever order it is added in
    for ([_]mtl.Buffer{ w1, w2 }) |w| for (w.slice(u16, v_n * rank)) |*x| {
        x.* = if (markov) bf16(@as(f32, @floatFromInt(rng.intRangeAtMost(i32, -2, 2))) / 8) else 0;
    };
    seq.slice(u32, 1)[0] = @min(7, vocab - 1);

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
        try std.testing.expectEqual(@as(u32, depth), try block(rig, vocab, s, 170_000, 170_000, false, null));
    };
    var same: u32 = 0;
    for (0..8) |i| same += try block(rig, 4099, rules[1], 5000 + 50 * i, @intCast(5001 + 50 * i), false, null);
    try std.testing.expect(same < 4);
}

test "a chain's Markov rows and draws are the host's" {
    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    const rig = try Rig.init();
    defer rig.deinit();
    for ([_]u32{ 1000, 4099 }) |vocab| for (rules) |s| {
        _ = try block(rig, vocab, s, 31, 31, true, null);
    };
}

const nan: u16 = 0x7FC0;
const inf: u16 = 0x7F80;
const minus: u16 = 0x8000;

const plants = struct {
    pub fn oneNan(x: []u16) void {
        x[0] = nan;
    }
    pub fn lateNans(x: []u16) void {
        for (0..3) |i| x[x.len - 1 - i * (x.len / 4)] = nan;
    }
    pub fn hundredNans(x: []u16) void {
        for (x[0..@min(100, x.len - 1)]) |*v| v.* = nan;
    }
    pub fn onlyNans(x: []u16) void {
        @memset(x, nan);
    }
    pub fn negativeNans(x: []u16) void {
        @memset(x[1..], nan | minus);
    }
    pub fn bothNans(x: []u16) void {
        x[0] = nan | minus;
        x[x.len / 2] = nan;
    }
    pub fn nanOverFewNear(x: []u16) void {
        @memset(x, bf16(-100));
        x[0] = nan;
        for (x[1..@min(12, x.len)], 0..) |*v, i| v.* = bf16(-@as(f32, @floatFromInt(i)) / 4);
    }
    pub fn oneInf(x: []u16) void {
        x[x.len / 2] = inf;
    }
    pub fn infs(x: []u16) void {
        x[0] = inf | minus;
        x[1] = inf;
        x[x.len - 1] = inf;
    }
    pub fn nanAndInf(x: []u16) void {
        x[0] = nan;
        x[x.len - 1] = inf;
    }
    pub fn onlyMinusInf(x: []u16) void {
        @memset(x, inf | minus);
    }
    pub fn nanOverMinusInf(x: []u16) void {
        @memset(x, inf | minus);
        x[1] = nan;
    }
    pub fn zeros(x: []u16) void {
        for (x, 0..) |*v, i| v.* = if (i % 3 == 1) 0 else minus;
    }
};

test "rows with NaN, infinities or signed zeros draw the target's token on both ways" {
    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    const rig = try Rig.init();
    defer rig.deinit();
    const more = [_]Sampling{
        .{ .temperature = 1.0, .top_p = 1.0, .top_k = 2, .seed = 8 },
        .{ .temperature = 0.7, .top_p = 0.5, .top_k = 2, .seed = 9 },
        .{ .temperature = 1.0, .top_p = 0.3, .top_k = 40, .seed = 10 },
    };
    const names = @typeInfo(plants).@"struct".decl_names;
    try std.testing.expectEqual(13, names.len);
    inline for (names) |name| {
        for ([_]u32{ 3, 1000, 4099 }) |vocab| for (rules ++ more) |s| {
            const same = try block(rig, vocab, s, 900, 900, false, @field(plants, name));
            if (same != depth) std.debug.print("{s}, vocabulary {d}, top_k {d}, top_p {d}: {d}/{d}\n", .{ name, vocab, s.top_k, s.top_p, same, depth });
            try std.testing.expectEqual(@as(u32, depth), same);
        };
    }
}

fn reviewNan(x: []u16) void {
    x[0..3].* = .{ nan, bf16(1), bf16(-1) };
}

fn reviewZeros(x: []u16) void {
    x[0..3].* = .{ minus, 0, bf16(-1) };
}

test "a Markov row of zeros keeps -0 below +0, and a NaN never hides the largest number" {
    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    const rig = try Rig.init();
    defer rig.deinit();
    for ([_]Plant{ reviewNan, reviewZeros }, [_]u32{ 2, 1 }) |f, top_k| {
        const s: Sampling = .{ .temperature = 1.0, .top_p = 1.0, .top_k = top_k, .seed = 11 };
        try std.testing.expectEqual(@as(u32, depth), try block(rig, 3, s, 40, 40, false, f));
    }
}
