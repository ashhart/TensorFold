//! Affine contract variants keep shader selection, exceptional classes and fixture magnitude in agreement.
const std = @import("std");
const mtl = @import("metal");
const tf = @import("tensorfold");
const c = @import("contract").spec;
const affine = @import("metal_affine.zig");
const mm = tf.affine_mm;

test "Metal family contract: affine Q6 off and on share one resolved variant" {
    const a = std.testing.allocator;
    for ([_]?[]const u8{ null, "", "0", "1" }) |raw| {
        const shifted = raw != null and std.mem.eql(u8, raw.?, "1");
        for ([_]usize{ 32, 64, 128 }) |group| for ([_]bool{ false, true }) |fast| {
            for ([_]bool{ false, true }) |f32_out| {
                const v = try (affine.Variant{ .kind = .affine_mm, .bits = 6, .group = group, .glm_m3_fast = fast, .f32_out = f32_out }).resolve(raw);
                try std.testing.expectEqual(shifted, v.shift6);
                const format = v.format();
                try std.testing.expectEqual(@as(?bool, shifted), format.shift6);
                try std.testing.expectEqual(shifted and fast, format.exact_nonfinite);
                try std.testing.expectEqual(f32_out, format.out_f32);
                for ([_]bool{ false, true }) |tensor| {
                    const text = try mm.source(.{ .tensor = tensor }, a, format);
                    defer a.free(text);
                    try std.testing.expectEqual(shifted, std.mem.indexOf(u8, text, "#define TF_SHIFT6 1\n") != null);
                    try std.testing.expectEqual(shifted and fast, std.mem.indexOf(u8, text, "#define TF_AM_EXACT_NONFINITE 1\n") != null);
                    try std.testing.expectEqual(fast and !tensor, std.mem.indexOf(u8, text, "#define TF_GLM_M3_FAST 1\n") != null);
                }
                const spec = affine.spec(v, "Q6 variant");
                try std.testing.expectEqual(shifted and !fast, spec.known != null);
                if (spec.known) |known| try std.testing.expectEqual(c.Gate.nonfinite, known.gate);
                const f = try v.fixture(a, .{ .rows = 4, .n = 64, .k = 128 });
                defer f.deinit();
                try std.testing.expectEqual(@as(f64, if (shifted) 128 else 0), f.off);
                try f.fill(.stress, 4970);
                var want: [256]f64 = undefined;
                var mag: [256]f64 = undefined;
                var got: [256]f64 = undefined;
                try f.reference(&want, &mag);
                for ([_]@import("contract").gates.Order{ .sequential, .pairwise, .strided }) |order| {
                    try f.simulate(.f32, order, &got);
                    try std.testing.expectEqualSlices(f64, &want, &got);
                }
            }
        };
    }
    try std.testing.expectError(error.InvalidEnvironment, (affine.Variant{ .kind = .affine_mm, .bits = 6 }).resolve("true"));
}

test "Metal family contract: shifted Q6 GLM fast keeps nonfinite checking enabled" {
    const a = std.testing.allocator;
    const v = try (affine.Variant{ .kind = .affine_mm, .bits = 6, .glm_m3_fast = true }).resolve("1");
    try std.testing.expect(v.format().exact_nonfinite);
    try std.testing.expect(affine.spec(v, "protected Q6").known == null);
    const f = try v.fixture(a, .{ .rows = 3, .n = 1, .k = 64 });
    defer f.deinit();
    @memset(f.x, c.toBf16(1));
    @memset(f.codes, 1);
    @memset(f.scales, c.toBf16(1));
    @memset(f.biases, c.toBf16(1));
    f.x[0] = c.toBf16(std.math.inf(f32));
    f.x[64] = c.toBf16(-std.math.inf(f32));
    f.x[128] = c.toBf16(std.math.nan(f32));
    for ([_]c.Class{ .pos_inf, .neg_inf, .nan }, 0..) |class, row| {
        try std.testing.expectEqual(class, c.classOf(f.one(row, 0)[0]));
    }
    const dot = (1 + f.off) * c.fromBf16(f.x[0]);
    const unprotected = dot + (1 - f.off) * c.fromBf16(f.x[0]);
    try std.testing.expectEqual(c.Class.nan, c.classOf(unprotected));
}

test "Metal family contract: affine Q4 and other widths ignore the Q6 flag" {
    const a = std.testing.allocator;
    for ([_]u8{ 2, 3, 4, 5, 8 }) |bits| for ([_]usize{ 32, 64, 128 }) |group| {
        for ([_]bool{ false, true }) |fast| {
            const off = try (affine.Variant{ .kind = .affine_mm, .bits = bits, .group = group, .glm_m3_fast = fast }).resolve("0");
            for ([_]?[]const u8{ null, "", "1", "invalid" }) |raw| {
                const v = try off.resolve(raw);
                try std.testing.expect(!v.shift6);
                try std.testing.expectEqualDeep(off.format(), v.format());
                try std.testing.expectEqual(@as(?bool, false), v.format().shift6);
                try std.testing.expectEqual(bits == 4 and fast, v.format().exact_nonfinite);
                const spec = affine.spec(v, "unaffected variant");
                try std.testing.expectEqual(bits == 4 and !fast, spec.known != null);
                const f = try v.fixture(a, .{ .rows = 1, .n = 64, .k = 128 });
                defer f.deinit();
                try std.testing.expectEqual(@as(f64, if (bits == 4) 128 else 0), f.off);
            }
        }
    };
    for ([_]affine.Kind{ .row, .simd, .simd_bits, .lane, .lane_reg, .qk }) |kind| {
        const v = try (affine.Variant{ .kind = kind, .bits = 6 }).resolve("invalid");
        try std.testing.expect(!v.shift6);
        const f = try v.fixture(a, .{ .rows = 1, .n = 64, .k = 128 });
        defer f.deinit();
        try std.testing.expectEqual(@as(f64, 0), f.off);
    }
}

test "Metal family contract: affine instance retains its compiled choice through prepare and spec" {
    for ([_]bool{ false, true }) |tensor| try instance(tensor);
}

fn instance(tensor: bool) !void {
    mtl.reset();
    const on = try mm.shift6Setting((@import("sys").environment.Process{}).get(mm.shift6_name));
    var p = try affine.Proj.init(std.testing.allocator, .{ .tensor = tensor }, .{}, .{ .kind = .affine_mm, .bits = 6, .glm_m3_fast = true }, "Q6 instance");
    defer p.deinit();
    try std.testing.expectEqual(on, p.v.shift6);
    try std.testing.expectEqual(@as(?bool, on), p.v.format().shift6);
    try std.testing.expect(p.kernel().spec.known == null);
    try std.testing.expect(try p.prepare(.{ .rows = 4, .n = 64, .k = 128 }, .nonfinite, 4970));
    try std.testing.expectEqual(@as(f64, if (on) 128 else 0), p.f.?.off);
    try std.testing.expect(try p.prepare(.{ .rows = 1, .n = 64, .k = 64 }, .random, 4970));
    try std.testing.expectEqual(@as(f64, if (on) 128 else 0), p.f.?.off);
}
