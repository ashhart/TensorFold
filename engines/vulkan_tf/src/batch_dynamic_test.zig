const std = @import("std");
const host = @import("batch_host.zig");
const batch = @import("batch.zig");
const wave = @import("batch_wave.zig");
const samp = @import("sampler.zig");

const FakeConfig = struct {
    pub fn isEos(_: FakeConfig, token: u32) bool {
        return token == 0;
    }
};
const FakeModel = struct {
    c: FakeConfig = .{},
    pos: u32 = 0,
    max_rows: u32 = 16,
    last: [16]u64 = @splat(0),
    rows: usize = 0,
    resets: usize = 0,
    pub fn reset(self: *@This()) !void {
        self.pos = 0;
        self.resets += 1;
    }
    pub fn prefill(self: *@This(), tokens: []const u32) !u32 {
        self.pos = @intCast(tokens.len);
        return 19;
    }
    pub fn sampleRow(self: *@This(), row: usize, _: samp.SamplingParams, rng: *samp.Rng) !u32 {
        if (row >= self.rows) return error.LogitsRowMismatch;
        return @intCast((self.last[row] ^ rng.nextU64()) % 100000 + 1);
    }
    pub fn sampleLogits(_: *@This(), _: samp.SamplingParams, _: *samp.Rng, _: ?*anyopaque) !u32 {
        return 19;
    }
};
const Fake = struct {
    a: std.mem.Allocator,
    m: *FakeModel,
    capacity_streams: usize,
    max_suffix: u32 = 128,
    values: []u64,
    calls: usize = 0,
    pub fn timeMs(_: *const @This()) f64 {
        return 0;
    }
    pub fn forkGdnState(self: *@This(), n: usize) !void {
        @memset(self.values[0..n], 0);
    }
    pub fn prefillStreamDelta(self: *@This(), sid: usize, _: u32, delta: []const u32, _: samp.SamplingParams, rng: *samp.Rng) !u32 {
        self.values[sid] = delta[0];
        return @intCast((delta[0] ^ rng.nextU64()) % 100000 + 1);
    }
    pub fn stepBatch(self: *@This(), _: u32, sids: []const u32, tokens: []const u32, positions: []const u32) !void {
        if (sids.len > self.m.max_rows or sids.len > 16) return error.TileOverflow;
        self.m.rows = sids.len;
        self.calls += 1;
        if (self.calls > self.capacity_streams * 16 + 16) return error.StalledScheduler;
        for (sids, tokens, positions, 0..) |sid, token, pos, row| {
            self.values[sid] = self.values[sid] *% 33 +% token +% pos;
            self.m.last[row] = self.values[sid];
        }
    }
    pub const forwardBatch = stepBatch;
    pub fn sampleRow(self: *@This(), row: usize, p: samp.SamplingParams, rng: *samp.Rng) !u32 {
        return self.m.sampleRow(row, p, rng);
    }
};

fn exercise(a: std.mem.Allocator, n: usize, rows: u32) !void {
    const specs = try a.alloc(batch.StreamSpec, n);
    defer a.free(specs);
    const deltas = try a.alloc(u32, n);
    defer a.free(deltas);
    const values = try a.alloc(u64, n);
    defer a.free(values);
    const outputs = try a.alloc(std.ArrayList(u32), n);
    @memset(outputs, .empty);
    defer {
        for (outputs) |*o| o.deinit(a);
        a.free(outputs);
    }
    for (specs, 0..) |*spec, sid| {
        deltas[sid] = @intCast(sid + 23);
        spec.* = .{ .delta_tokens = deltas[sid..][0..1], .max_tokens = @intCast(if (sid % 7 == 0) 0 else 2 + sid % 5), .sampling = .{ .temperature = 0.7, .seed = 42 + sid } };
    }
    var model: FakeModel = .{ .max_rows = rows };
    var fake = Fake{ .a = a, .m = &model, .capacity_streams = n, .values = values };
    var stats = try wave.runWave(&fake, &.{ 1, 2 }, specs, outputs, a, null, null);
    defer stats.deinit(a);
    try std.testing.expectEqual(n, stats.per_stream_tokens.len);
    try std.testing.expectEqual(@as(usize, 2 * (n - 1)), stats.cached_tokens);
    var total: usize = 0;
    for (specs, 0..) |spec, sid| {
        var rng = samp.Rng.init(spec.sampling.seed);
        var value: u64 = deltas[sid];
        var token: u32 = @intCast((value ^ rng.nextU64()) % 100000 + 1);
        try std.testing.expectEqual(spec.max_tokens, outputs[sid].items.len);
        try std.testing.expectEqual(spec.max_tokens, stats.per_stream_tokens[sid]);
        for (outputs[sid].items, 0..) |actual, index| {
            try std.testing.expectEqual(token, actual);
            if (index + 1 < outputs[sid].items.len) {
                value = value *% 33 +% token +% (index + 1);
                token = @intCast((value ^ rng.nextU64()) % 100000 + 1);
            }
        }
        try std.testing.expectEqual(if (spec.max_tokens == 0) @as(u64, 0) else value, values[sid]);
        total += outputs[sid].items.len;
    }
    try std.testing.expectEqual(total, stats.total_generated);
}

test "dynamic streams: a sampled stream uses the same seed alone and after another stream" {
    const a = std.testing.allocator;
    var model: FakeModel = .{};
    var values: [2]u64 = undefined;
    var fake = Fake{ .a = a, .m = &model, .capacity_streams = 2, .values = &values };
    const specs = [_]batch.StreamSpec{
        .{ .delta_tokens = &.{23}, .max_tokens = 1, .sampling = .{ .temperature = 0.7, .seed = 42 } },
        .{ .delta_tokens = &.{23}, .max_tokens = 4, .sampling = .{ .temperature = 0.7, .seed = 43 } },
    };
    var paired: [2]std.ArrayList(u32) = @splat(.empty);
    defer for (&paired) |*o| o.deinit(a);
    var solo: [1]std.ArrayList(u32) = .{.empty};
    defer solo[0].deinit(a);

    var both = try wave.runWave(&fake, &.{ 1, 2 }, &specs, &paired, a, null, null);
    defer both.deinit(a);
    var one = try wave.runWave(&fake, &.{ 1, 2 }, specs[1..], &solo, a, null, null);
    defer one.deinit(a);
    try std.testing.expectEqual(specs[1].max_tokens, solo[0].items.len);
    try std.testing.expect(paired[0].items[0] != solo[0].items[0]);
    try std.testing.expectEqualSlices(u32, solo[0].items, paired[1].items);
}

test "dynamic streams: real scheduler matches scalar token and state reference across chunk boundaries" {
    for ([_]usize{ 1, 16, 17, 31, 32, 33, 64, 65, 128 }) |n| {
        try exercise(std.testing.allocator, n, 16);
        try exercise(std.testing.allocator, n, 1);
        try exercise(std.testing.allocator, n, 7);
    }
}

test "dynamic streams: all allocation failures release every partial owner" {
    try std.testing.checkAllAllocationFailures(std.testing.allocator, exercise, .{ @as(usize, 32), @as(u32, 16) });
}

test "dynamic streams: auto admission accepts every representable width and explicit limits refuse" {
    for ([_][]const u8{ "auto", "unlimited", "0" }) |text| try std.testing.expectEqual(@as(usize, 0), try host.parseLimit(text));
    for ([_]usize{ 1, 16, 32, 64, 128, std.math.maxInt(u32) }) |n| {
        try host.admit(0, n);
        try host.admit(n, n);
    }
    try std.testing.expectEqual(@as(usize, 128), try host.parseLimit("128"));
    for ([_][]const u8{ "-1", "4294967296", "x", "" }) |text| try std.testing.expectError(error.InvalidMaxStreams, host.parseLimit(text));
    try std.testing.expectError(error.InvalidStreamCount, host.admit(0, 0));
    try std.testing.expectError(error.MaxStreamsExceeded, host.admit(16, 17));
    try std.testing.expectError(error.StreamMemoryBudgetExceeded, host.bytes(std.math.maxInt(usize), 2));
    try std.testing.expectError(error.StreamMemoryBudgetExceeded, host.aligned(std.math.maxInt(usize)));
}

test "dynamic streams: zero rows and capacity excess refuse before model mutation" {
    var model: FakeModel = .{ .max_rows = 0 };
    var values: [1]u64 = .{99};
    var fake = Fake{ .a = std.testing.allocator, .m = &model, .capacity_streams = 1, .values = &values };
    const specs = [_]batch.StreamSpec{.{ .delta_tokens = &.{23} }};
    try std.testing.expectError(error.InvalidBatchSize, wave.runWave(&fake, &.{1}, &specs, null, std.testing.allocator, null, null));
    model.max_rows = 16;
    fake.capacity_streams = 0;
    try std.testing.expectError(error.InvalidBatchSize, wave.runWave(&fake, &.{1}, &specs, null, std.testing.allocator, null, null));
    try std.testing.expectEqual(@as(usize, 0), model.resets);
    try std.testing.expectEqual(@as(u64, 99), values[0]);
}

fn admissionFailure(a: std.mem.Allocator) !void {
    var model: FakeModel = .{};
    var values: [32]u64 = @splat(99);
    var fake = Fake{ .a = a, .m = &model, .capacity_streams = 32, .values = &values };
    const specs: [32]batch.StreamSpec = @splat(.{ .delta_tokens = &.{23}, .max_tokens = 0 });
    var stats = wave.runWave(&fake, &.{1}, &specs, null, a, null, null) catch |err| {
        try std.testing.expectEqual(@as(usize, 0), model.resets);
        for (values) |v| try std.testing.expectEqual(@as(u64, 99), v);
        return err;
    };
    defer stats.deinit(a);
}

test "dynamic streams: metadata admission failure leaves prior model state untouched" {
    try std.testing.checkAllAllocationFailures(std.testing.allocator, admissionFailure, .{});
}

test "dynamic streams: suffix KV and output geometry refuse before model mutation" {
    var model: FakeModel = .{};
    var values: [1]u64 = .{99};
    var fake = Fake{ .a = std.testing.allocator, .m = &model, .capacity_streams = 1, .values = &values, .max_suffix = 1 };
    const specs = [_]batch.StreamSpec{.{ .delta_tokens = &.{23} }};
    try std.testing.expectError(error.StreamKvBudgetExceeded, wave.runWave(&fake, &.{1}, &specs, null, std.testing.allocator, null, null));
    fake.max_suffix = 128;
    var empty: [0]std.ArrayList(u32) = .{};
    try std.testing.expectError(error.InvalidBatchSize, wave.runWave(&fake, &.{1}, &specs, &empty, std.testing.allocator, null, null));
    try std.testing.expectEqual(@as(usize, 0), model.resets);
}

test "dynamic streams: cancellation isolates later chunks and wave reuse" {
    const a = std.testing.allocator;
    var model: FakeModel = .{};
    var values: [32]u64 = undefined;
    var fake = Fake{ .a = a, .m = &model, .capacity_streams = 32, .values = &values };
    const specs: [32]batch.StreamSpec = @splat(.{ .delta_tokens = &.{23}, .max_tokens = 3 });
    const Emit = struct {
        counts: [32]usize = @splat(0),
        fn token(raw: ?*anyopaque, sid: usize, _: u32) bool {
            const self: *@This() = @ptrCast(@alignCast(raw.?));
            self.counts[sid] += 1;
            return sid != 17;
        }
    };
    var emit: Emit = .{};
    var stats = try wave.runWave(&fake, &.{1}, &specs, null, a, Emit.token, &emit);
    defer stats.deinit(a);
    for (emit.counts, 0..) |v, sid| try std.testing.expectEqual(if (sid == 17) @as(usize, 1) else 3, v);
    try std.testing.expectEqual(@as(usize, 0), stats.per_stream_tokens[17]);
    var again = try wave.runWave(&fake, &.{1}, &specs, null, a, null, null);
    defer again.deinit(a);
    for (again.per_stream_tokens) |count| try std.testing.expectEqual(@as(usize, 3), count);
}

test "dynamic streams: unchanged legacy scheduler agrees exactly at one and sixteen streams" {
    const a = std.testing.allocator;
    for ([_]usize{ 1, 16 }) |n| {
        var old_model: FakeModel = .{};
        var new_model: FakeModel = .{};
        var old_values: [16]u64 = undefined;
        var new_values: [16]u64 = undefined;
        var old_fake = Fake{ .a = a, .m = &old_model, .capacity_streams = n, .values = old_values[0..n] };
        var new_fake = Fake{ .a = a, .m = &new_model, .capacity_streams = n, .values = new_values[0..n] };
        var specs: [16]batch.StreamSpec = undefined;
        var deltas: [16]u32 = undefined;
        var old_outputs: [16]std.ArrayList(u32) = @splat(.empty);
        var new_outputs: [16]std.ArrayList(u32) = @splat(.empty);
        defer for (&old_outputs) |*o| o.deinit(a);
        defer for (&new_outputs) |*o| o.deinit(a);
        for (specs[0..n], 0..) |*spec, sid| {
            deltas[sid] = @intCast(sid + 23);
            spec.* = .{ .delta_tokens = deltas[sid..][0..1], .max_tokens = @intCast(2 + sid % 5), .sampling = .{ .temperature = 0.7, .seed = 42 } };
        }
        const old = try @import("batch_legacy_test.zig").runWave(&old_fake, &.{ 1, 2 }, specs[0..n], old_outputs[0..n], a, null, null);
        // The legacy runner takes a base seed. The HTTP and C callers supply a seed per stream.
        for (specs[0..n], 0..) |*spec, sid| spec.sampling.seed +%= sid;
        var new = try wave.runWave(&new_fake, &.{ 1, 2 }, specs[0..n], new_outputs[0..n], a, null, null);
        defer new.deinit(a);
        try std.testing.expectEqualSlices(usize, old.per_stream_tokens[0..n], new.per_stream_tokens);
        try std.testing.expectEqual(old.cached_tokens, new.cached_tokens);
        try std.testing.expectEqual(old.total_generated, new.total_generated);
        try std.testing.expectEqual(old.decode_steps, new.decode_steps);
        try std.testing.expectEqualSlices(u64, old_values[0..n], new_values[0..n]);
        for (0..n) |sid| try std.testing.expectEqualSlices(u32, old_outputs[sid].items, new_outputs[sid].items);
    }
}

test "dynamic streams: C stats ABI checks u32 max, max+1 cached boundary, and total-generated overflow" {
    const max_u32: usize = std.math.maxInt(u32);
    // Exact u32 max cached tokens: 65535 * (65538 - 1) = 4294967295
    try host.checkCStatsBudget(65535, 65538, &[_]batch.StreamSpec{.{ .delta_tokens = &.{}, .max_tokens = 0 }});
    try host.checkCStatsBudget(1, 2, &[_]batch.StreamSpec{
        .{ .delta_tokens = &.{}, .max_tokens = std.math.maxInt(u32) - 1 },
        .{ .delta_tokens = &.{}, .max_tokens = 1 },
    });
    const exact = try host.checkedCStatsCounts(.{
        .prefix_tokens = max_u32,
        .cached_tokens = max_u32,
        .total_generated = max_u32,
        .decode_steps = max_u32,
    });
    try std.testing.expectEqual(std.math.maxInt(u32), exact.prompt_tokens);
    try std.testing.expectEqual(std.math.maxInt(u32), exact.cached_tokens);
    try std.testing.expectEqual(std.math.maxInt(u32), exact.completion_tokens);
    try std.testing.expectEqual(std.math.maxInt(u32), exact.rounds);

    // One past u32 max cached tokens: 262144 * (16385 - 1) = 4294967296
    try std.testing.expectError(error.WaveStatsOverflow, host.checkCStatsBudget(262144, 16385, &[_]batch.StreamSpec{.{ .delta_tokens = &.{}, .max_tokens = 0 }}));
    try std.testing.expectError(error.WaveStatsOverflow, host.checkedCachedTokens(std.math.maxInt(usize), 3));
    try std.testing.expectError(error.WaveStatsOverflow, host.checkCStatsBudget(1, 2, &[_]batch.StreamSpec{
        .{ .delta_tokens = &.{}, .max_tokens = std.math.maxInt(u32) },
        .{ .delta_tokens = &.{}, .max_tokens = 1 },
    }));
    try std.testing.expectError(error.WaveStatsOverflow, host.checkCStatsBudget(max_u32 + 1, 1, &[_]batch.StreamSpec{.{ .delta_tokens = &.{}, .max_tokens = 0 }}));
    try std.testing.expectError(error.WaveStatsOverflow, host.checkedCStatsCounts(.{ .cached_tokens = max_u32 + 1 }));
    try std.testing.expectError(error.WaveStatsOverflow, host.checkedCStatsCounts(.{ .total_generated = max_u32 + 1 }));
    try std.testing.expectError(error.WaveStatsOverflow, host.checkedCStatsCounts(.{ .prefix_tokens = max_u32 + 1 }));
    try std.testing.expectError(error.WaveStatsOverflow, host.checkedCStatsCounts(.{ .decode_steps = max_u32 + 1 }));

    const c_src = @embedFile("c_api_parallel.zig");
    const pre = std.mem.indexOf(u8, c_src, "checkCStatsBudget(").?;
    const init = std.mem.indexOf(u8, c_src, "WaveRunner.init(").?;
    try std.testing.expect(pre < init);
    try std.testing.expect(std.mem.indexOf(u8, c_src, "checkedCStatsCounts(wstats)") != null);
    try std.testing.expect(std.mem.indexOf(u8, c_src, "@intCast(wstats.cached_tokens)") == null);
    try std.testing.expect(std.mem.indexOf(u8, c_src, "@intCast(wstats.total_generated)") == null);
}
