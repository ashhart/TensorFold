//! Full-vocabulary proposals cannot change reference choices or rank collective sequences.
const std = @import("std");
const tp = @import("tp");
const pipe = @import("sampling_pipe.zig");
const proposal = @import("sampling_proposal.zig");
const sampling = @import("dsv41_serve").sampling;
const t = std.testing;

const Mock = struct {
    host: pipe.HostDevice,
    calls: usize = 0,
    invalid: u2,

    fn device(m: *Mock, capable: bool, vt: *pipe.Device.VTable) pipe.Device {
        var dev = m.host.device();
        vt.* = dev.vtable.*;
        vt.gumbel = if (capable) gumbel else null;
        dev.vtable = vt;
        return dev;
    }

    fn gumbel(ptr: *anyopaque, _: u64, rows: usize, _: usize, id0: u32, _: u64, _: f64, out: u64) !void {
        const host: *pipe.HostDevice = @ptrCast(@alignCast(ptr));
        const m: *Mock = @fieldParentPtr("host", host);
        m.calls += 1;
        const words = @as([*]u64, @ptrFromInt(out))[0 .. rows * 2];
        for (0..rows) |r| {
            words[2 * r] = @bitCast(if (m.invalid == 3) std.math.nan(f64) else @as(f64, 100));
            words[2 * r + 1] = switch (m.invalid) {
                1 => 0,
                2 => proposal.key(1, std.math.maxInt(u32)),
                else => proposal.key(1, id0),
            };
        }
    }
};

const Case = struct {
    logits: []const f32,
    expected: []const u32,
    positions: []const u64,
    sampling: pipe.Sampling,
    vocab: u32,
    world: u32,
    mask: u32,
    invalid: u2,
    calls: [4]usize = @splat(0),
    corrections: [4]usize = @splat(0),
};

fn rank(comm: tp.collective.Collective, me: u32, c: *Case) !void {
    const a = t.allocator;
    const rows = c.positions.len;
    const part = try @import("partition.zig").share(c.vocab, me, c.world);
    const mine = try a.alloc(f32, rows * part.len);
    defer a.free(mine);
    for (0..rows) |r| @memcpy(mine[r * part.len ..][0..part.len], c.logits[r * c.vocab + part.lo ..][0..part.len]);
    var mock: Mock = .{ .host = .{ .gpa = a }, .invalid = c.invalid };
    defer mock.host.deinit();
    var vt: pipe.Device.VTable = undefined;
    const dev = mock.device(c.mask & (@as(u32, 1) << @intCast(me)) != 0, &vt);
    var p = try pipe.Pipe.initVocab(a, comm, c.vocab, 0);
    defer p.deinit();
    const got = try a.alloc(u32, rows);
    defer a.free(got);
    var config = c.sampling;
    if (me != 0) config.seed = 0;
    for (0..2) |_| {
        try p.choose(dev, @intFromPtr(mine.ptr), rows, config, if (me == 0) c.positions else null, got);
        try t.expectEqualSlices(u32, c.expected, got);
        for (got) |id| try t.expect(id < c.vocab);
    }
    c.calls[me] = mock.calls;
    c.corrections[me] = p.proposal_corrections;
}

test "sampling proposals: mixed images agree before branching and exact oracle handles exceptional rows" {
    const a = t.allocator;
    const vocab = 1280;
    const rows = 6;
    const logits = try a.alloc(f32, rows * vocab);
    defer a.free(logits);
    for (logits, 0..) |*v, i| v.* = @as(f32, @floatFromInt((i * 719) % 1024)) / 32 - 16;
    @memset(logits[vocab..][0..vocab], std.math.nan(f32));
    @memset(logits[2 * vocab ..][0..vocab], std.math.inf(f32));
    @memset(logits[3 * vocab ..][0..vocab], -std.math.inf(f32));
    logits[4 * vocab + 17] = std.math.nan(f32);
    @memset(logits[5 * vocab ..][0..vocab], 0);
    logits[5 * vocab] = -0.0;
    const positions = [_]u64{ 0, 7, 1001, 1 << 63, std.math.maxInt(u64) - 1, std.math.maxInt(u64) };
    var picker = try sampling.Picker.init(a, vocab);
    defer picker.deinit();
    const ids = try a.alloc(u32, vocab);
    defer a.free(ids);
    for (ids, 0..) |*id, i| id.* = @intCast(i);
    for ([_]u64{ 0, std.math.maxInt(u64) }) |seed| for ([_]f64{ 1e-300, 1e-6, 1, std.math.inf(f64) }) |temperature| {
        const config: pipe.Sampling = .{ .seed = seed, .temperature = temperature, .top_k = 0, .top_p = 1 };
        var expected: [rows]u32 = undefined;
        for (0..rows) |r| expected[r] = picker.pick(.{ .values = logits[r * vocab ..][0..vocab], .ids = ids }, positions[r], config).token;
        try t.expectEqual(@as(u32, 0), expected[1]);
        for ([_]u32{ 1, 2, 3 }) |world| {
            const all = (@as(u32, 1) << @intCast(world)) - 1;
            for ([_]u32{ 0, 1, all }) |mask| for ([_]u2{ 0, 1, 2, 3 }) |invalid| {
                var c: Case = .{ .logits = logits, .expected = &expected, .positions = &positions, .sampling = config, .vocab = vocab, .world = world, .mask = mask, .invalid = invalid };
                try tp.host.run(world, &c, rank);
                for (0..world) |me| {
                    const active = mask == all and std.math.isFinite(temperature);
                    try t.expectEqual(@as(usize, if (active) 2 else 0), c.calls[me]);
                    if (active) try t.expect(c.corrections[me] > 0);
                }
            };
        }
    };
}

test "sampling proposals: ties keep original logit order then id, invalid scores never initialize" {
    const inf = std.math.inf(f64);
    try t.expect(proposal.better(inf, proposal.key(2, 7), inf, proposal.key(1, 0)));
    try t.expect(!proposal.better(inf, proposal.key(1, 0), inf, proposal.key(2, 7)));
    try t.expect(proposal.better(5, proposal.key(1, 2), 5, proposal.key(1, 8)));
    try t.expect(!proposal.better(std.math.nan(f64), proposal.key(1, 0), -inf, 0));
    try t.expect(proposal.better(-inf, proposal.key(-1, 0), -inf, 0));
}

test "sampling proposals: nonpositive and NaN temperatures retain the existing sampled dispatch" {
    for ([_]f64{ 0, -1, -std.math.inf(f64), std.math.nan(f64) }) |temperature| {
        try t.expect(!pipe.sampled(.{ .seed = 0, .temperature = temperature }));
    }
    try t.expect(!pipe.sampled(null));
    try t.expect(pipe.sampled(.{ .seed = 0, .temperature = 1e-300 }));
}
