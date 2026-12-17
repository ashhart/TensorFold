const std = @import("std");
const api = @import("root.zig");
const p = api.probe;
const t = api.telemetry;
const testing = std.testing;

fn specFor(weights: []const f32, bias: []const f32, hidden_dim: u32, normalize: bool) !api.ProbeSpec {
    var spec: api.ProbeSpec = .{
        .layer_index = 7,
        .hidden_dim = hidden_dim,
        .num_classes = @intCast(bias.len),
        .content_sha256 = undefined,
        .weights = weights,
        .bias = bias,
        .normalize_l2 = normalize,
    };
    spec.content_sha256 = try api.contentDigest(spec);
    return spec;
}

fn fixture() !api.ProbeSpec {
    return specFor(&.{ 1, 2, -1, 3 }, &.{ 0.5, -0.25 }, 2, false);
}

fn expectBits(expected: f64, actual: f64) !void {
    try testing.expectEqual(@as(u64, @bitCast(expected)), @as(u64, @bitCast(actual)));
}

test "null observer leaves invalid activations and output bytes untouched" {
    var hidden = [_]f32{ std.math.nan(f32), std.math.inf(f32), -0.0 };
    const before = hidden;
    var scores = [_]f64{ 17, -0.0 };
    const output_before = scores;
    const optional: api.OptionalProbe = null;
    try testing.expectEqual(null, try api.observe(optional, &hidden, &scores));
    try testing.expectEqual(null, try api.observe(optional, &.{}, &.{}));
    try testing.expectEqualSlices(u8, std.mem.asBytes(&before), std.mem.asBytes(&hidden));
    try testing.expectEqualSlices(u8, std.mem.asBytes(&output_before), std.mem.asBytes(&scores));
}

test "canonical serialized probe bytes have independently pinned SHA256" {
    var spec = try fixture();
    const hex = std.fmt.bytesToHex(spec.content_sha256, .lower);
    try testing.expectEqualStrings("9a7ee79139b6e84d96aa6ab279675a4e294e5cae9d46d3eb47d4bd4ef6cf4f75", &hex);
    try api.validate(spec);
    spec.content_sha256[31] ^= 1;
    try testing.expectError(error.DigestMismatch, api.validate(spec));
    spec = try fixture();
    spec.layer_index += 1;
    try testing.expectError(error.DigestMismatch, api.validate(spec));
    spec = try fixture();
    spec.normalize_l2 = true;
    try testing.expectError(error.DigestMismatch, api.validate(spec));
    spec = try fixture();
    spec.weights = &.{ 1, 2, -1, 4 };
    try testing.expectError(error.DigestMismatch, api.validate(spec));
    spec = try fixture();
    spec.bias = &.{ 0.5, 1 };
    try testing.expectError(error.DigestMismatch, api.validate(spec));
}

test "validation refuses unsupported modes dimensions lengths and budgets" {
    var spec = try fixture();
    for ([_]api.Mode{ .steering, .mutation, @fromBackingInt(@intCast(255)) }) |mode| {
        spec.mode = mode;
        try testing.expectError(error.UnsupportedMode, api.validate(spec));
        try testing.expectError(error.UnsupportedMode, api.Probe.init(testing.failing_allocator, spec));
    }
    spec = try fixture();
    spec.hidden_dim = 0;
    try testing.expectError(error.ZeroDimension, api.validate(spec));
    spec = try fixture();
    spec.num_classes = 0;
    try testing.expectError(error.ZeroDimension, api.validate(spec));
    spec = try fixture();
    spec.hidden_dim = p.max_hidden_dim + 1;
    try testing.expectError(error.CapacityExceeded, api.validate(spec));
    spec = try fixture();
    spec.num_classes = p.max_classes + 1;
    try testing.expectError(error.CapacityExceeded, api.validate(spec));
    spec.hidden_dim = p.max_hidden_dim;
    spec.num_classes = p.max_classes;
    try testing.expectError(error.CapacityExceeded, api.validate(spec));
    spec.hidden_dim = std.math.maxInt(u32);
    spec.num_classes = std.math.maxInt(u32);
    try testing.expectError(error.CapacityExceeded, api.validate(spec));
    spec = try fixture();
    spec.weights = &.{ 1, 2, 3 };
    try testing.expectError(error.ShapeMismatch, api.validate(spec));
    spec.weights = &.{ 1, 2, 3, 4, 5 };
    try testing.expectError(error.ShapeMismatch, api.validate(spec));
    spec = try fixture();
    spec.bias = &.{0};
    try testing.expectError(error.ShapeMismatch, api.validate(spec));
    spec.bias = &.{ 0, 1, 2 };
    try testing.expectError(error.ShapeMismatch, api.validate(spec));
}

test "all nonfinite descriptor and activation inputs fail before output writes" {
    for ([_]f32{ std.math.nan(f32), std.math.inf(f32), -std.math.inf(f32) }) |invalid| {
        var spec = try fixture();
        spec.weights = &.{ 1, 2, 3, invalid };
        try testing.expectError(error.NonFinite, api.validate(spec));
        spec = try fixture();
        spec.bias = &.{ 1, invalid };
        try testing.expectError(error.NonFinite, api.validate(spec));
        var probe = try api.Probe.init(testing.allocator, try fixture());
        defer probe.deinit();
        var scores = [_]f64{ 123, 456 };
        const before = scores;
        try testing.expectError(error.NonFinite, probe.evaluateReadout(&.{ 1, invalid }, &scores));
        try testing.expectEqualSlices(f64, &before, &scores);
    }
}

test "enabled readout returns exact FP64 reference and preserves all input bytes" {
    @setFloatMode(.strict);
    const weights = [_]f32{ 16777216, 1, -16777216, 0.5, 0.25, -0.75 };
    const bias = [_]f32{ 0.25, -2 };
    var probe = try api.Probe.init(testing.allocator, try specFor(&weights, &bias, 3, false));
    defer probe.deinit();
    var hidden = [_]f32{ 1, 1, 1 };
    const before = hidden;
    const weights_before = weights;
    const bias_before = bias;
    var scores: [2]f64 = undefined;
    const result = (try api.observe(&probe, &hidden, &scores)).?;
    for (0..2) |c| {
        var expected: f64 = 0;
        for (0..3) |i| expected += @as(f64, hidden[i]) * @as(f64, weights[c * 3 + i]);
        expected += @as(f64, bias[c]);
        try expectBits(expected, result.scores[c]);
    }
    try expectBits(1.25, scores[0]);
    try testing.expectEqual(@as(u32, 0), result.top_class);
    const scores_before = scores;
    _ = try probe.evaluateReadout(&hidden, &scores);
    try testing.expectEqualSlices(u8, std.mem.asBytes(&scores_before), std.mem.asBytes(&scores));
    try testing.expectEqualSlices(u8, std.mem.asBytes(&before), std.mem.asBytes(&hidden));
    try testing.expectEqualSlices(u8, std.mem.asBytes(&weights_before), std.mem.asBytes(&weights));
    try testing.expectEqualSlices(u8, std.mem.asBytes(&bias_before), std.mem.asBytes(&bias));
}

test "FP64 left-to-right reduction differs from reassociation and bias-first addition" {
    const weights = [_]f32{ 0x1p60, 1, -0x1p60, 1, -0x1p60, 1 };
    var probe = try api.Probe.init(testing.allocator, try specFor(&weights, &.{ 1, 0x1p60 }, 3, false));
    defer probe.deinit();
    var scores: [2]f64 = undefined;
    _ = try probe.evaluateReadout(&.{ 1, 1, 1 }, &scores);
    try expectBits(1, scores[0]);
    try expectBits(0, scores[1]);
}

test "normalization divides each input in FP64 with zero norm guarded and lowest ties" {
    @setFloatMode(.strict);
    var probe = try api.Probe.init(testing.allocator, try specFor(&.{ 2, 3, 2, 3 }, &.{ 0.25, 0.25 }, 2, true));
    defer probe.deinit();
    var scores: [2]f64 = undefined;
    const hidden = [_]f32{ 1, 2 };
    const norm = @sqrt(@as(f64, hidden[0]) * hidden[0] + @as(f64, hidden[1]) * hidden[1]);
    const expected = (@as(f64, hidden[0]) / norm * 2 + @as(f64, hidden[1]) / norm * 3) + 0.25;
    const result = try probe.evaluateReadout(&hidden, &scores);
    try expectBits(expected, scores[0]);
    try expectBits(expected, scores[1]);
    try testing.expectEqual(@as(u32, 0), result.top_class);
    const zero = try probe.evaluateReadout(&.{ 0, -0.0 }, &scores);
    try expectBits(0.25, scores[0]);
    try testing.expectEqual(@as(u32, 0), zero.top_class);
}

test "finite f32 extremes normalize and accumulate without FP32 overflow or underflow" {
    for ([_]f32{ std.math.floatMax(f32), 0x1p-149 }) |value| {
        var probe = try api.Probe.init(testing.allocator, try specFor(&.{ 1, -1 }, &.{ 0, 0 }, 1, true));
        defer probe.deinit();
        var scores: [2]f64 = undefined;
        const result = try probe.evaluateReadout(&.{-value}, &scores);
        try expectBits(-1, scores[0]);
        try expectBits(1, scores[1]);
        try testing.expectEqual(@as(u32, 1), result.top_class);
    }
}

test "argmax chooses the first maximum even when every score is negative" {
    var probe = try api.Probe.init(testing.allocator, try specFor(&.{ 0, 0, 0 }, &.{ -5, -2, -2 }, 1, false));
    defer probe.deinit();
    var scores: [3]f64 = undefined;
    const result = try probe.evaluateReadout(&.{1}, &scores);
    try testing.expectEqual(@as(u32, 1), result.top_class);
    try testing.expectEqualSlices(f64, &.{ -5, -2, -2 }, result.scores);
    probe.spec.mode = .steering;
    try testing.expectError(error.UnsupportedMode, probe.evaluateReadout(&.{1}, &scores));
    probe.spec.mode = .readout_only;
    probe.spec.content_sha256[0] ^= 1;
    try testing.expectError(error.DigestMismatch, probe.evaluateReadout(&.{1}, &scores));
    try testing.expectEqualSlices(f64, &.{ -5, -2, -2 }, &scores);
}

test "shape and alias errors preserve output and probe owns a descriptor snapshot" {
    var weights = [_]f32{ 1, 2, -1, 3 };
    var bias = [_]f32{ 0.5, -0.25 };
    var probe = try api.Probe.init(testing.allocator, try specFor(&weights, &bias, 2, false));
    defer probe.deinit();
    weights[0] = std.math.nan(f32);
    bias[0] = std.math.inf(f32);
    var scores = [_]f64{ 17, 18 };
    try testing.expectError(error.ShapeMismatch, probe.evaluateReadout(&.{1}, &scores));
    try testing.expectError(error.ShapeMismatch, probe.evaluateReadout(&.{ 1, 2 }, scores[0..1]));
    try testing.expectEqualSlices(f64, &.{ 17, 18 }, &scores);
    _ = try probe.evaluateReadout(&.{ 1, 2 }, &scores);
    try expectBits(5.5, scores[0]);
    var aliased: [2]f64 = .{ 1, 2 };
    const aliased_before = aliased;
    const hidden: [*]const f32 = @ptrCast(&aliased);
    try testing.expectError(error.AliasedOutput, probe.evaluateReadout(hidden[0..2], &aliased));
    try testing.expectError(error.AliasedOutput, probe.evaluateReadout(hidden[1..3], &aliased));
    try testing.expectEqualSlices(u8, std.mem.asBytes(&aliased_before), std.mem.asBytes(&aliased));
    const weight_scores: [*]f64 = @ptrCast(@alignCast(@constCast(probe.spec.weights.ptr)));
    try testing.expectError(error.AliasedOutput, probe.evaluateReadout(&.{ 1, 2 }, weight_scores[0..2]));
}

test "JSONL scratch bound holds for maximum integers and finite FP64 extremes" {
    var record = event(std.math.maxInt(u64), -std.math.floatMax(f64));
    record.layer_idx = std.math.maxInt(u32);
    record.top_class = std.math.maxInt(u32);
    var buffer: [t.max_line_bytes]u8 = undefined;
    const line = try t.formatRecord(record, &buffer);
    try testing.expect(line.len <= t.max_line_bytes);
    try testing.expectEqual(@as(u8, '\n'), line[line.len - 1]);
    try testing.expectError(error.BufferTooSmall, t.formatRecord(record, buffer[0..1]));
}

fn event(step: u64, score: f64) t.Record {
    return .{ .step_idx = step, .layer_idx = 7, .score_f64 = score, .top_class = 1, .probe_sha256 = @splat(0xab) };
}

test "JSONL bytes parse as exact FP64 and receipt seals the complete append stream" {
    var ring = try t.Ring.init(testing.allocator, 2);
    defer ring.deinit();
    const empty = ring.receiptDigest();
    var reference = std.crypto.hash.sha2.Sha256.init(.{});
    var empty_reference = reference;
    try testing.expectEqualSlices(u8, &empty_reference.finalResult(), &empty);
    var buffer: [t.max_line_bytes]u8 = undefined;
    const line = try t.formatRecord(event(0, 1.25), &buffer);
    try testing.expectEqualStrings(
        "{\"step_idx\":0,\"layer_idx\":7,\"score_f64\":1.25e0,\"top_class\":1,\"probe_sha256\":\"" ++
            "abababababababababababababababababababababababababababababababab\"}\n",
        line,
    );
    for ([_]f64{ 1.25, -0.0, std.math.floatMax(f64), 0x1p-1074, -123.456 }, 0..) |score, step| {
        const record = event(step, score);
        const bytes = try t.formatRecord(record, &buffer);
        const parsed = try std.json.parseFromSlice(struct {
            step_idx: u64,
            layer_idx: u32,
            score_f64: f64,
            top_class: u32,
            probe_sha256: []const u8,
        }, testing.allocator, bytes, .{});
        defer parsed.deinit();
        try expectBits(score, parsed.value.score_f64);
        try ring.append(record);
        reference.update(bytes);
        const actual = ring.receiptDigest();
        var snapshot = reference;
        try testing.expectEqualSlices(u8, &snapshot.finalResult(), &actual);
        const output = try ring.allocJsonl(testing.allocator);
        defer testing.allocator.free(output);
        try testing.expectEqualStrings(bytes, output);
        try testing.expectEqual(step, ring.pop().?.step_idx);
    }
    try testing.expectEqual(null, ring.pop());
}

test "ring refuses overflow and invalid scores without changing records or digest" {
    try testing.expectError(error.CapacityExceeded, t.Ring.init(testing.failing_allocator, 0));
    try testing.expectError(error.CapacityExceeded, t.Ring.init(testing.failing_allocator, t.max_records + 1));
    var ring = try t.Ring.init(testing.allocator, 2);
    defer ring.deinit();
    try ring.append(event(0, 0));
    try ring.append(event(1, 1));
    const before = ring.receiptDigest();
    try testing.expectError(error.CapacityExceeded, ring.append(event(2, 2)));
    for ([_]f64{ std.math.nan(f64), std.math.inf(f64), -std.math.inf(f64) }) |invalid| {
        try testing.expectError(error.NonFinite, ring.append(event(2, invalid)));
    }
    try testing.expectEqualSlices(u8, &before, &ring.receiptDigest());
    var small: [5]u8 = @splat(42);
    try testing.expectError(error.BufferTooSmall, ring.writeJsonl(&small));
    try testing.expectEqualSlices(u8, &.{ 42, 42, 42, 42, 42 }, &small);
    try testing.expectEqual(@as(u64, 0), ring.pop().?.step_idx);
    try ring.append(event(2, 2));
    const output = try ring.allocJsonl(testing.allocator);
    defer testing.allocator.free(output);
    var expected: [2 * t.max_line_bytes]u8 = undefined;
    const first = try t.formatRecord(event(1, 1), expected[0..]);
    const second = try t.formatRecord(event(2, 2), expected[first.len..]);
    try testing.expectEqualStrings(expected[0 .. first.len + second.len], output);
    try testing.expectEqual(@as(u64, 1), ring.pop().?.step_idx);
    try testing.expectEqual(@as(u64, 2), ring.pop().?.step_idx);
}

fn allocationLifecycle(allocator: std.mem.Allocator) !void {
    var probe = try api.Probe.init(allocator, try fixture());
    defer probe.deinit();
    var ring = try api.Ring.init(allocator, 2);
    defer ring.deinit();
    var scores: [2]f64 = undefined;
    const readout = (try api.observe(&probe, &.{ 1, 2 }, &scores)).?;
    try ring.append(.{
        .step_idx = 3,
        .layer_idx = probe.spec.layer_index,
        .score_f64 = readout.scores[readout.top_class],
        .top_class = readout.top_class,
        .probe_sha256 = probe.spec.content_sha256,
    });
    const output = try ring.allocJsonl(allocator);
    defer allocator.free(output);
    try testing.expect(output.len > 0);
}

test "every probe ring and serialization allocation failure releases prior ownership" {
    try testing.checkAllAllocationFailures(testing.allocator, allocationLifecycle, .{});
}
