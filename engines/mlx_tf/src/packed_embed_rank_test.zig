const std = @import("std");
const st = @import("safetensors.zig");

fn codes() st.Tensor {
    return .{ .bytes = &@as([64]u8, @splat(0)), .dtype = .u32, .shape = .{ 2, 8, 0, 0, 0, 0 }, .rank = 2 };
}
fn scales() st.Tensor {
    return .{ .bytes = &@as([4]u8, @splat(0)), .dtype = .bf16, .shape = .{ 2, 1, 0, 0, 0, 0 }, .rank = 2 };
}

test "FX115 packed embedding scale and bias ranks refuse before shape views" {
    const w = codes();
    const good = scales();
    for ([_]usize{ 7, std.math.maxInt(usize) }) |rank| {
        var bad = good;
        bad.rank = rank;
        try std.testing.expectError(error.InvalidCheckpoint, st.checkPackedEmbed(w, bad, bad, 2, 64));
        try std.testing.expectError(error.InvalidCheckpoint, st.checkPackedEmbed(w, bad, good, 2, 64));
        try std.testing.expectError(error.InvalidCheckpoint, st.checkPackedEmbed(w, good, bad, 2, 64));
    }
}

test "FX115 legal embedding ranks preserve inferred bits and group size" {
    var s = scales();
    for ([_]usize{ 2, 6 }) |rank| {
        s.rank = rank;
        s.shape = .{ 2, 1, 1, 1, 1, 1 };
        const result = try st.checkPackedEmbed(codes(), s, s, 2, 64);
        try std.testing.expectEqual(@as(u8, 4), result.bits);
        try std.testing.expectEqual(@as(u16, 64), result.group_size);
    }
}

test "checkPackedEmbed refuses overflowing code element count" {
    const max = std.math.maxInt(usize);
    const weight = st.Tensor{ .bytes = &.{}, .dtype = .u32, .shape = .{ max, 2, 0, 0, 0, 0 }, .rank = 2 };
    const scale_bias = st.Tensor{ .bytes = &.{}, .dtype = .bf16, .shape = .{ max, 1, 0, 0, 0, 0 }, .rank = 2 };
    try std.testing.expectError(error.InvalidCheckpoint, st.checkPackedEmbed(weight, scale_bias, scale_bias, max, 64));
}

test "checkPackedEmbed refuses overflowing scale element count" {
    const weight = st.Tensor{ .bytes = &@as([64]u8, @splat(0)), .dtype = .u32, .shape = .{ 2, 8, 0, 0, 0, 0 }, .rank = 2 };
    const scale_bias = st.Tensor{ .bytes = &.{}, .dtype = .bf16, .shape = .{ std.math.maxInt(usize), 2, 1, 0, 0, 0 }, .rank = 3 };
    try std.testing.expectError(error.InvalidCheckpoint, st.checkPackedEmbed(weight, scale_bias, scale_bias, 2, 64));
}

test "checkPackedEmbed refuses overflowing scale byte count" {
    const weight = st.Tensor{ .bytes = &@as([64]u8, @splat(0)), .dtype = .u32, .shape = .{ 2, 8, 0, 0, 0, 0 }, .rank = 2 };
    const rows = std.math.maxInt(usize) / 2 + 1;
    const scale_bias = st.Tensor{ .bytes = &.{}, .dtype = .bf16, .shape = .{ rows, 1, 0, 0, 0, 0 }, .rank = 2 };
    try std.testing.expectError(error.InvalidCheckpoint, st.checkPackedEmbed(weight, scale_bias, scale_bias, 2, 64));
}
