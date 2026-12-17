const std = @import("std");
const t = std.testing;
const p = @import("profile.zig");
const plan = @import("plan.zig");
const cal = @import("calibrator.zig");
const allocator = t.allocator;
const binding: p.Binding = .{
    .pack_digest = @splat(0x3a),
    .num_layers = 40,
    .num_experts = 384,
    .bos_token_id = 1,
};
const safety: p.Safety = .{ .top_k = 8 };
const pairs = [_]p.MaskedExpert{
    .{ .layer = 2, .expert = 7 },
    .{ .layer = 20, .expert = 23 },
    .{ .layer = 39, .expert = 2 },
};

fn expectBits(expected: []const f32, actual: []const f32) !void {
    try t.expectEqualSlices(u8, std.mem.sliceAsBytes(expected), std.mem.sliceAsBytes(actual));
}

test "default off borrows every original row without allocation or active receipt" {
    var original: [384]f32 = @splat(0);
    original[0] = @bitCast(@as(u32, 0x80000000));
    original[1] = @bitCast(@as(u32, 0x7fc12345));
    original[2] = @bitCast(@as(u32, 1));
    original[3] = std.math.inf(f32);
    const rows: [42][]const f32 = @splat(&original);
    var no_alloc = t.FailingAllocator.init(allocator, .{ .fail_index = 0 });
    var invalid: p.Profile = .{
        .allocator = allocator,
        .binding = binding,
        .masked = &.{.{ .layer = 99, .expert = 999 }},
        .profile_sha256 = @splat(0),
    };
    var result = try plan.RouterBiasPlan.init(no_alloc.allocator(), binding, &rows, .{}, &invalid);
    defer result.deinit();
    try t.expectEqual(p.GuardMode.off, result.receipt.mode);
    try t.expect(!result.receipt.active);
    try t.expect(result.receipt.profile_sha256 == null);
    try t.expectEqual(@as(usize, 0), result.layers.len);
    for (0..rows.len) |layer| {
        for ([_]u32{ 0, 1, 2, std.math.maxInt(u32) }) |token| {
            for ([_]bool{ false, true }) |live| {
                const selected = result.selectBiasRow(layer, token, live).?;
                try t.expect(selected.ptr == original[0..].ptr);
                try expectBits(&original, selected);
            }
        }
    }
    try t.expect(result.selectBiasRow(rows.len, 0, true) == null);
    try t.expectEqual(@as(usize, 0), no_alloc.alloc_index);
}

test "profiles fail closed on checkpoint geometry BOS identity indices and integrity" {
    const original: [384]f32 = @splat(0);
    const rows: [42][]const f32 = @splat(&original);
    var profile = try p.Profile.init(allocator, binding, &pairs, safety);
    defer profile.deinit();
    const options: plan.Options = .{ .mode = .explicit_mask, .safety = safety };
    var wrong: [4]p.Binding = @splat(binding);
    wrong[0].pack_digest[0] ^= 1;
    wrong[1].num_layers -= 1;
    wrong[2].num_experts -= 1;
    wrong[3].bos_token_id += 1;
    for (wrong) |loaded| {
        try t.expectError(error.ProfileMismatch, profile.validate(loaded, safety));
        try t.expectError(error.ProfileMismatch, plan.RouterBiasPlan.init(allocator, loaded, &rows, options, &profile));
    }
    for ([_]p.MaskedExpert{
        .{ .layer = 0, .expert = 384 },
        .{ .layer = 40, .expert = 0 },
    }) |bad| {
        try t.expectError(error.MaskIndexOutOfRange, p.Profile.init(allocator, binding, &.{bad}, safety));
        var corrupt = profile;
        corrupt.masked = &.{bad};
        try t.expectError(error.MaskIndexOutOfRange, plan.RouterBiasPlan.init(allocator, binding, &rows, options, &corrupt));
    }
    try t.expectError(error.NonCanonicalMask, p.Profile.init(allocator, binding, &.{ pairs[0], pairs[0] }, safety));
    var corrupt = profile;
    corrupt.profile_sha256[0] ^= 1;
    try t.expectError(error.ProfileHashMismatch, plan.RouterBiasPlan.init(allocator, binding, &rows, options, &corrupt));
    corrupt = profile;
    corrupt.masked = &.{ pairs[1], pairs[0] };
    try t.expectError(error.NonCanonicalMask, plan.RouterBiasPlan.init(allocator, binding, &rows, options, &corrupt));
    for ([_]p.GuardMode{ .calibrated, .explicit_mask }) |mode| {
        try t.expectError(error.MissingProfile, plan.RouterBiasPlan.init(allocator, binding, &rows, .{ .mode = mode }, null));
    }
    try expectBits(&original, rows[2]);
}

test "canonical profile hash ignores input order and agrees with independent byte vector" {
    var a = try p.Profile.init(allocator, binding, &pairs, safety);
    defer a.deinit();
    var b = try p.Profile.init(allocator, binding, &.{ pairs[2], pairs[0], pairs[1] }, safety);
    defer b.deinit();
    try t.expectEqualSlices(u8, &a.profile_sha256, &b.profile_sha256);
    var expected: [32]u8 = undefined;
    _ = try std.fmt.hexToBytes(&expected, "09c58db532c39750d9ec6a6d589e9bc48466be7cd1bac9e7c947ddf49e9ece34");
    try t.expectEqualSlices(u8, &expected, &a.profile_sha256);
    var changed_binding: [4]p.Binding = @splat(binding);
    changed_binding[0].pack_digest[31] ^= 1;
    changed_binding[1].num_layers += 1;
    changed_binding[2].num_experts += 1;
    changed_binding[3].bos_token_id += 1;
    for (changed_binding) |changed| {
        var profile = try p.Profile.init(allocator, changed, &pairs, safety);
        defer profile.deinit();
        try t.expect(!std.mem.eql(u8, &a.profile_sha256, &profile.profile_sha256));
    }
    var changed_mask = try p.Profile.init(allocator, binding, pairs[0..2], safety);
    defer changed_mask.deinit();
    try t.expect(!std.mem.eql(u8, &a.profile_sha256, &changed_mask.profile_sha256));
}

fn populate(c: *cal.Calibrator, reverse: bool) !void {
    for (0..40) |index| {
        const layer: u16 = @intCast(if (reverse) 39 - index else index);
        for (0..10) |i| {
            const fired = [_]cal.Firing{
                .{ .expert = 7, .activation_ratio = 100 },
                .{ .expert = 11, .activation_ratio = 200 },
                .{ .expert = 23, .activation_ratio = 2 },
                .{ .expert = 29, .activation_ratio = 100 },
            };
            try c.observe(layer, binding.bos_token_id, fired[0..if (i == 0) @as(usize, 4) else 3]);
        }
        for (0..100) |i| {
            const fired = [_]cal.Firing{
                .{ .expert = 11, .activation_ratio = 200 },
                .{ .expert = 19, .activation_ratio = 100 },
                .{ .expert = 7, .activation_ratio = 1 },
            };
            try c.observe(layer, 2, fired[0..if (i == 0) @as(usize, 3) else 2]);
        }
    }
}

test "40 by 384 calibration selects only reliable amplified low reuse BOS experts" {
    var c = try cal.Calibrator.init(allocator, binding, safety, .{});
    defer c.deinit();
    try populate(&c, false);
    var profile = try c.buildProfile(allocator);
    defer profile.deinit();
    try t.expectEqual(@as(usize, 40), profile.masked.len);
    for (profile.masked, 0..) |pair, layer| {
        try t.expectEqual(layer, pair.layer);
        try t.expectEqual(@as(u16, 7), pair.expert);
    }
    try t.expectEqual(@as(u64, 10), c.stats[7].bos_fire_count);
    try t.expectEqual(@as(f64, 100), c.stats[7].bos_max_activation_ratio);
    try t.expectEqual(@as(f64, 0.01), c.stats[7].normalTokenFireRate(100));
    try t.expectEqual(@as(f64, 1), c.stats[11].normalTokenFireRate(100));
    try t.expectEqual(@as(u64, 0), c.stats[19].bos_fire_count);
    var reversed = try cal.Calibrator.init(allocator, binding, safety, .{});
    defer reversed.deinit();
    try populate(&reversed, true);
    var again = try reversed.buildProfile(allocator);
    defer again.deinit();
    try t.expectEqualSlices(u8, &profile.profile_sha256, &again.profile_sha256);
    const original: [384]f32 = @splat(0);
    const rows: [40][]const f32 = @splat(&original);
    var guarded = try plan.RouterBiasPlan.init(allocator, binding, &rows, .{ .mode = .calibrated, .safety = safety }, &profile);
    defer guarded.deinit();
    try t.expect(guarded.receipt.active);
    try t.expectEqual(p.GuardMode.calibrated, guarded.receipt.mode);
    try t.expectEqualSlices(u8, &profile.profile_sha256, &guarded.receipt.profile_sha256.?);
    try t.expectEqual(-std.math.inf(f32), guarded.selectBiasRow(0, 2, true).?[7]);
}

test "calibration enforces global fraction and per layer top k caps deterministically" {
    for ([_]p.Safety{
        .{ .top_k = 8 },
        .{ .top_k = 8, .max_masked_fraction = 0.001 },
        .{ .top_k = 383 },
        .{ .top_k = 384 },
        .{ .top_k = 8, .max_masked_fraction = 0 },
    }, [_]usize{ 153, 15, 40, 0, 0 }) |cap, expected| {
        var c = try cal.Calibrator.init(allocator, binding, cap, .{});
        defer c.deinit();
        for (0..40) |layer| {
            try c.observe(@intCast(layer), 1, &.{
                .{ .expert = 7, .activation_ratio = 100 },
                .{ .expert = 8, .activation_ratio = 100 },
                .{ .expert = 9, .activation_ratio = 100 },
                .{ .expert = 10, .activation_ratio = 100 },
                .{ .expert = 11, .activation_ratio = 100 },
            });
            try c.observe(@intCast(layer), 2, &.{});
        }
        var profile = try c.buildProfile(allocator);
        defer profile.deinit();
        try t.expectEqual(expected, profile.masked.len);
        try profile.validate(binding, cap);
        if (cap.top_k == 383) {
            for (profile.masked) |pair| try t.expectEqual(@as(u16, 7), pair.expert);
        }
    }
    try t.expectError(error.TopKCapacityExceeded, p.Profile.init(allocator, binding, &.{
        .{ .layer = 0, .expert = 0 }, .{ .layer = 0, .expert = 1 },
    }, .{ .top_k = 383 }));
    try t.expectError(error.MaskFractionExceeded, p.Profile.init(allocator, binding, &pairs, .{
        .max_masked_fraction = 0,
    }));
}

test "calibration thresholds are inclusive and unobserved experts cannot qualify" {
    var c = try cal.Calibrator.init(allocator, binding, safety, .{});
    defer c.deinit();
    for (0..10) |i| {
        try c.observe(0, 1, if (i < 8) &.{.{ .expert = 7, .activation_ratio = 20 }} else &.{});
    }
    for (0..100) |i| {
        try c.observe(0, 2, if (i < 5) &.{.{ .expert = 7, .activation_ratio = 1 }} else &.{});
    }
    var included = try c.buildProfile(allocator);
    defer included.deinit();
    try t.expectEqual(@as(usize, 1), included.masked.len);
    try t.expectEqual(@as(u16, 7), included.masked[0].expert);
    try c.observe(0, 2, &.{.{ .expert = 7, .activation_ratio = 1 }});
    var excluded = try c.buildProfile(allocator);
    defer excluded.deinit();
    try t.expectEqual(@as(usize, 0), excluded.masked.len);
}

fn topTwo(row: []const f32) [2]usize {
    var selected: [2]usize = undefined;
    for (0..2) |rank| {
        var best: f32 = -std.math.inf(f32);
        selected[rank] = row.len;
        for (row, 0..) |value, expert| {
            if (rank == 1 and expert == selected[0]) continue;
            if (value > best) {
                best = value;
                selected[rank] = expert;
            }
        }
    }
    return selected;
}

test "dual bias preserves BOS padding draft and unguarded bits while suppressing only masked experts" {
    var original: [384]f32 = undefined;
    for (&original, 0..) |*value, i| value.* = @floatFromInt(i);
    original[7] = 10000;
    original[23] = 9000;
    original[0] = @bitCast(@as(u32, 0x80000000));
    original[1] = @bitCast(@as(u32, 0x7fc12345));
    const saved = original;
    const draft = [_]f32{ 17, 19, 23 };
    var rows: [42][]const f32 = @splat(&original);
    rows[41] = &draft;
    var profile = try p.Profile.init(allocator, binding, &.{
        .{ .layer = 2, .expert = 23 }, .{ .layer = 2, .expert = 7 },
    }, safety);
    defer profile.deinit();
    var guarded = try plan.RouterBiasPlan.init(allocator, binding, &rows, .{ .mode = .explicit_mask, .safety = safety }, &profile);
    defer guarded.deinit();
    try t.expect(guarded.receipt.active);
    try t.expectEqual(p.GuardMode.explicit_mask, guarded.receipt.mode);
    try t.expectEqualSlices(u8, &profile.profile_sha256, &guarded.receipt.profile_sha256.?);
    for (guarded.layers, 0..) |layer, i| try t.expect((layer.bias_non_bos != null) == (i == 2));
    for (0..rows.len) |layer| {
        for ([_]bool{ false, true }) |live| {
            for ([_]u32{ 0, 1, 2 }) |token| {
                const row = guarded.selectBiasRow(layer, token, live).?;
                if (layer == 2 and live and token != 1) {
                    try t.expect(row.ptr != rows[layer].ptr);
                    for (row, 0..) |value, expert| {
                        if (expert == 7 or expert == 23) {
                            try t.expectEqual(-std.math.inf(f32), value);
                        } else try expectBits(original[expert..][0..1], row[expert..][0..1]);
                    }
                } else {
                    try t.expect(row.ptr == rows[layer].ptr);
                    try expectBits(rows[layer], row);
                }
            }
        }
    }
    try t.expectEqual([2]usize{ 7, 23 }, topTwo(guarded.selectBiasRow(2, 1, true).?));
    try t.expectEqual([2]usize{ 383, 382 }, topTwo(guarded.selectBiasRow(2, 2, true).?));
    try t.expect(guarded.selectBiasRow(std.math.maxInt(usize), 2, true) == null);
    try expectBits(&saved, &original);
}

test "calibration requires positive evidence and rejects malformed observations atomically" {
    var c = try cal.Calibrator.init(allocator, binding, safety, .{});
    defer c.deinit();
    var empty = try c.buildProfile(allocator);
    defer empty.deinit();
    try t.expectEqual(@as(usize, 0), empty.masked.len);
    try c.observe(0, 1, &.{.{ .expert = 7, .activation_ratio = 100 }});
    var bos_only = try c.buildProfile(allocator);
    defer bos_only.deinit();
    try t.expectEqual(@as(usize, 0), bos_only.masked.len);
    try c.observe(1, 2, &.{});
    try t.expectError(error.LayerOutOfRange, c.observe(40, 1, &.{}));
    try t.expectError(error.ExpertOutOfRange, c.observe(0, 1, &.{
        .{ .expert = 7, .activation_ratio = 100 }, .{ .expert = 384, .activation_ratio = 1 },
    }));
    try t.expectError(error.DuplicateFiring, c.observe(0, 1, &.{
        .{ .expert = 7, .activation_ratio = 100 }, .{ .expert = 7, .activation_ratio = 100 },
    }));
    for ([_]f64{ -1, std.math.inf(f64), std.math.nan(f64) }) |ratio| {
        try t.expectError(error.InvalidActivationRatio, c.observe(0, 1, &.{.{ .expert = 7, .activation_ratio = ratio }}));
    }
    const too_many: [9]cal.Firing = @splat(.{ .expert = 7, .activation_ratio = 100 });
    try t.expectError(error.TooManyFirings, c.observe(0, 1, &too_many));
    try t.expectEqual(@as(u64, 1), c.stats[7].bos_fire_count);
    try t.expectEqual(@as(u64, 1), c.samples[0].bos);
    c.samples[0].bos = std.math.maxInt(u64);
    try t.expectError(error.SampleCountOverflow, c.observe(0, 1, &.{.{ .expert = 7, .activation_ratio = 100 }}));
    try t.expectEqual(@as(u64, 1), c.stats[7].bos_fire_count);
}

test "invalid geometry safety thresholds and bias storage are rejected" {
    var invalid = binding;
    invalid.num_layers = 0;
    try t.expectError(error.InvalidGeometry, cal.Calibrator.init(allocator, invalid, safety, .{}));
    invalid = binding;
    invalid.num_experts = 0;
    try t.expectError(error.InvalidGeometry, cal.Calibrator.init(allocator, invalid, safety, .{}));
    for ([_]u16{ 0, 385 }) |top_k| {
        try t.expectError(error.InvalidTopK, cal.Calibrator.init(allocator, binding, .{ .top_k = top_k }, .{}));
    }
    for ([_]f64{ -0.01, 0.02, std.math.inf(f64), std.math.nan(f64) }) |fraction| {
        try t.expectError(error.InvalidMaskedFraction, cal.Calibrator.init(allocator, binding, .{ .max_masked_fraction = fraction }, .{}));
    }
    for ([_]cal.Thresholds{
        .{ .min_bos_fire_rate = 0 },                 .{ .min_bos_fire_rate = 1.1 },
        .{ .min_bos_fire_rate = std.math.nan(f64) }, .{ .min_amplification = 0 },
        .{ .min_amplification = std.math.inf(f64) }, .{ .max_normal_reuse_rate = -1 },
        .{ .max_normal_reuse_rate = 1.1 },           .{ .max_normal_reuse_rate = std.math.nan(f64) },
    }) |thresholds| {
        try t.expectError(error.InvalidThreshold, cal.Calibrator.init(allocator, binding, safety, thresholds));
    }
    try t.expectError(error.MissingBiasRows, plan.RouterBiasPlan.init(allocator, binding, &.{}, .{}, null));
    const short: [383]f32 = @splat(0);
    const rows: [40][]const f32 = @splat(&short);
    try t.expectError(error.InvalidBiasWidth, plan.RouterBiasPlan.init(allocator, binding, &rows, .{}, null));
}

test "empty active request has a sealed inactive receipt and allocates no alternate bias" {
    var profile = try p.Profile.init(allocator, binding, &.{}, safety);
    defer profile.deinit();
    const original: [384]f32 = @splat(0);
    const rows: [40][]const f32 = @splat(&original);
    var no_alloc = t.FailingAllocator.init(allocator, .{ .fail_index = 0 });
    var result = try plan.RouterBiasPlan.init(no_alloc.allocator(), binding, &rows, .{ .mode = .calibrated, .safety = safety }, &profile);
    defer result.deinit();
    try t.expect(!result.receipt.active);
    try t.expectEqual(p.GuardMode.calibrated, result.receipt.mode);
    try t.expectEqualSlices(u8, &profile.profile_sha256, &result.receipt.profile_sha256.?);
    try t.expectEqual(@as(usize, 0), result.layers.len);
    try t.expect(result.selectBiasRow(0, 2, true).?.ptr == original[0..].ptr);
    try t.expectEqual(@as(usize, 0), no_alloc.alloc_index);
}

fn allocationScenario(a: std.mem.Allocator) !void {
    var c = try cal.Calibrator.init(a, binding, safety, .{});
    defer c.deinit();
    try populate(&c, false);
    var calibrated = try c.buildProfile(a);
    defer calibrated.deinit();
    var profile = try p.Profile.init(a, binding, &pairs, safety);
    defer profile.deinit();
    const original: [384]f32 = @splat(0);
    const rows: [42][]const f32 = @splat(&original);
    var guarded = try plan.RouterBiasPlan.init(a, binding, &rows, .{ .mode = .explicit_mask, .safety = safety }, &profile);
    defer guarded.deinit();
    try t.expectEqual(-std.math.inf(f32), guarded.selectBiasRow(2, 2, true).?[7]);
}

test "all allocation failure positions release calibration profile and partial bias plans" {
    try t.checkAllAllocationFailures(allocator, allocationScenario, .{});
}
