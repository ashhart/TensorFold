const std = @import("std");
const quant = @import("drafter_quant.zig");
const st = @import("safetensors.zig");
const t = std.testing;

fn refuse(tensor: st.Tensor, n: u32, k: u32, qk4: bool, expected: anyerror) !void {
    if (qk4) {
        if (quant.quantizeTensorToQk4(t.allocator, tensor, n, k)) |data| {
            t.allocator.free(data);
            return error.ExpectedRefusal;
        } else |err| try t.expectEqual(expected, err);
    } else {
        if (quant.quantizeTensorToQ4G64(t.allocator, tensor, n, k)) |data| {
            t.allocator.free(data.words);
            t.allocator.free(data.scales);
            t.allocator.free(data.biases);
            return error.ExpectedRefusal;
        } else |err| try t.expectEqual(expected, err);
    }
}

test "drafter shape: partial Q4 groups are refused instead of dropping the tail" {
    const source: [65]f32 = @splat(1.0);
    const tensor: st.Tensor = .{ .bytes = std.mem.sliceAsBytes(&source), .dtype = .f32, .shape = .{ 1, 65, 0, 0, 0, 0 }, .rank = 2 };
    try refuse(tensor, 1, 65, false, error.InvalidTensorShape);
}

test "drafter shape: partial QK4 tiles are refused instead of dropping the tail" {
    const source: [257]f32 = @splat(1.0);
    const tensor: st.Tensor = .{ .bytes = std.mem.sliceAsBytes(&source), .dtype = .f32, .shape = .{ 1, 257, 0, 0, 0, 0 }, .rank = 2 };
    try refuse(tensor, 1, 257, true, error.InvalidTensorShape);
}

test "drafter shape: malformed rank, dimensions and payloads refuse before indexing" {
    const source: [513]f32 = @splat(1.0);
    const valid: st.Tensor = .{ .bytes = std.mem.sliceAsBytes(source[0..512]), .dtype = .f32, .shape = .{ 2, 256, 0, 0, 0, 0 }, .rank = 2 };
    var cases: [7]st.Tensor = @splat(valid);
    cases[0].rank = 1;
    cases[1].rank = 7;
    cases[2].shape[0] = 1;
    cases[3].shape[1] = 64;
    cases[4].bytes = valid.bytes[0 .. valid.bytes.len - 1];
    cases[5].bytes = &.{};
    cases[6].bytes = std.mem.sliceAsBytes(&source);
    for (cases) |tensor| {
        try refuse(tensor, 2, 256, false, error.InvalidTensorShape);
        try refuse(tensor, 2, 256, true, error.InvalidTensorShape);
    }
    for ([_]bool{ false, true }) |qk4| {
        try refuse(valid, 0, 256, qk4, error.InvalidTensorShape);
        try refuse(valid, 2, 0, qk4, error.InvalidTensorShape);
        var unsupported = valid;
        unsupported.dtype = .u32;
        try refuse(unsupported, 2, 256, qk4, error.UnsupportedDType);
    }
}

test "drafter shape: byte-count overflow refuses before allocator use" {
    const n = std.math.maxInt(u32);
    const k = std.math.maxInt(u32) - 255;
    const tensor: st.Tensor = .{ .bytes = &.{}, .dtype = .f32, .shape = .{ n, k, 0, 0, 0, 0 }, .rank = 2 };
    var failing = t.FailingAllocator.init(t.allocator, .{ .fail_index = 0 });
    try t.expectError(error.InvalidTensorShape, quant.quantizeTensorToQ4G64(failing.allocator(), tensor, n, k));
    try t.expectError(error.InvalidTensorShape, quant.quantizeTensorToQk4(failing.allocator(), tensor, n, k));
    try t.expect(!failing.has_induced_failure);
}

test "drafter shape: accepted float formats preserve exact constant-tensor packed bytes" {
    const floats: [512]f32 = @splat(1.0);
    const bf16: [512]u16 = @splat(0x3f80);
    const half_values: [512]u16 = @splat(0x3c00);
    var expected: [288]u8 = @splat(0);
    for (0..2) |tile| {
        for (0..4) |sub| std.mem.writeInt(u32, expected[tile * 144 + sub * 4 ..][0..4], 0x3c000000, .little);
    }
    const tensors = [_]st.Tensor{
        .{ .bytes = std.mem.sliceAsBytes(&floats), .dtype = .f32, .shape = .{ 2, 256, 0, 0, 0, 0 }, .rank = 2 },
        .{ .bytes = std.mem.sliceAsBytes(&bf16), .dtype = .bf16, .shape = .{ 2, 256, 0, 0, 0, 0 }, .rank = 2 },
        .{ .bytes = std.mem.sliceAsBytes(&half_values), .dtype = .f16, .shape = .{ 2, 256, 0, 0, 0, 0 }, .rank = 2 },
    };
    for (tensors) |tensor| {
        const q4 = try quant.quantizeTensorToQ4G64(t.allocator, tensor, 2, 256);
        defer t.allocator.free(q4.words);
        defer t.allocator.free(q4.scales);
        defer t.allocator.free(q4.biases);
        try t.expectEqual(@as(usize, 64), q4.words.len);
        try t.expectEqual(@as(usize, 8), q4.scales.len);
        try t.expectEqual(@as(usize, 8), q4.biases.len);
        for (q4.words) |word| try t.expectEqual(@as(u32, 0), word);
        for (q4.scales) |scale| try t.expectEqual(@as(u16, 0), scale);
        for (q4.biases) |bias| try t.expectEqual(@as(u16, 0x3f80), bias);
        const qk4 = try quant.quantizeTensorToQk4(t.allocator, tensor, 2, 256);
        defer t.allocator.free(qk4);
        try t.expectEqualSlices(u8, &expected, qk4);
    }
}

fn quantizeAndRelease(a: std.mem.Allocator) !void {
    const source: [256]f32 = @splat(1.0);
    const tensor: st.Tensor = .{ .bytes = std.mem.sliceAsBytes(&source), .dtype = .f32, .shape = .{ 1, 256, 0, 0, 0, 0 }, .rank = 2 };
    const q4 = try quant.quantizeTensorToQ4G64(a, tensor, 1, 256);
    defer a.free(q4.words);
    defer a.free(q4.scales);
    defer a.free(q4.biases);
    const qk4 = try quant.quantizeTensorToQk4(a, tensor, 1, 256);
    defer a.free(qk4);
}

test "drafter shape: accepted tensors release partial outputs on every allocation failure" {
    try t.checkAllAllocationFailures(t.allocator, quantizeAndRelease, .{});
}

test "drafter quant: non-finite f32, bf16, and f16 weights refuse before allocator use" {
    const nan_f32: f32 = std.math.nan(f32);
    const inf_f32: f32 = std.math.inf(f32);
    const bad_f32_cases = [_]f32{ nan_f32, inf_f32, -inf_f32 };
    for (bad_f32_cases) |bad| {
        var vals: [256]f32 = @splat(1.0);
        vals[0] = 0.0;
        vals[17] = bad;
        const tensor: st.Tensor = .{ .bytes = std.mem.sliceAsBytes(&vals), .dtype = .f32, .shape = .{ 1, 256, 0, 0, 0, 0 }, .rank = 2 };
        var failing = t.FailingAllocator.init(t.allocator, .{ .fail_index = 0 });
        try t.expectError(error.NonFiniteWeight, quant.quantizeTensorToQ4G64(failing.allocator(), tensor, 1, 256));
        try t.expectError(error.NonFiniteWeight, quant.quantizeTensorToQk4(failing.allocator(), tensor, 1, 256));
        try t.expect(!failing.has_induced_failure);
    }

    const bad_bf16_cases = [_]u16{ 0x7fc0, 0x7f80, 0xff80 };
    for (bad_bf16_cases) |bad| {
        var vals: [256]u16 = @splat(0x3f80);
        vals[0] = 0x0000;
        vals[63] = bad;
        const tensor: st.Tensor = .{ .bytes = std.mem.sliceAsBytes(&vals), .dtype = .bf16, .shape = .{ 1, 256, 0, 0, 0, 0 }, .rank = 2 };
        var failing = t.FailingAllocator.init(t.allocator, .{ .fail_index = 0 });
        try t.expectError(error.NonFiniteWeight, quant.quantizeTensorToQ4G64(failing.allocator(), tensor, 1, 256));
        try t.expectError(error.NonFiniteWeight, quant.quantizeTensorToQk4(failing.allocator(), tensor, 1, 256));
        try t.expect(!failing.has_induced_failure);
    }

    const bad_f16_cases = [_]u16{ 0x7e00, 0x7c00, 0xfc00 };
    for (bad_f16_cases) |bad| {
        var vals: [256]u16 = @splat(0x3c00);
        vals[0] = 0x0000;
        vals[129] = bad;
        const tensor: st.Tensor = .{ .bytes = std.mem.sliceAsBytes(&vals), .dtype = .f16, .shape = .{ 1, 256, 0, 0, 0, 0 }, .rank = 2 };
        var failing = t.FailingAllocator.init(t.allocator, .{ .fail_index = 0 });
        try t.expectError(error.NonFiniteWeight, quant.quantizeTensorToQ4G64(failing.allocator(), tensor, 1, 256));
        try t.expectError(error.NonFiniteWeight, quant.quantizeTensorToQk4(failing.allocator(), tensor, 1, 256));
        try t.expect(!failing.has_induced_failure);
    }
}

test "drafter quant: subnormal and extreme finite spans quantize without NaN or Inf" {
    const drafter = @import("drafter.zig");
    var subnormal: [256]u16 = @splat(0x0000);
    subnormal[1] = 0x000f;
    subnormal[2] = 0x0007;
    const sub_t: st.Tensor = .{ .bytes = std.mem.sliceAsBytes(&subnormal), .dtype = .bf16, .shape = .{ 1, 256, 0, 0, 0, 0 }, .rank = 2 };
    const sub_q4 = try quant.quantizeTensorToQ4G64(t.allocator, sub_t, 1, 256);
    defer t.allocator.free(sub_q4.words);
    defer t.allocator.free(sub_q4.scales);
    defer t.allocator.free(sub_q4.biases);
    try t.expectEqual(@as(u16, 0x0001), sub_q4.scales[0]);
    try t.expectEqual(@as(u16, 0x0000), sub_q4.biases[0]);
    try t.expectEqual(@as(u32, 0), sub_q4.words[0] & 0xF);
    try t.expectEqual(@as(u32, 15), (sub_q4.words[0] >> 4) & 0xF);
    try t.expectEqual(@as(u32, 7), (sub_q4.words[0] >> 8) & 0xF);

    var extreme: [256]f32 = @splat(0.0);
    extreme[0] = -std.math.floatMax(f32);
    extreme[1] = std.math.floatMax(f32);
    extreme[2] = 2.0e38;
    const ext_t: st.Tensor = .{ .bytes = std.mem.sliceAsBytes(&extreme), .dtype = .f32, .shape = .{ 1, 256, 0, 0, 0, 0 }, .rank = 2 };
    const ext_q4 = try quant.quantizeTensorToQ4G64(t.allocator, ext_t, 1, 256);
    defer t.allocator.free(ext_q4.words);
    defer t.allocator.free(ext_q4.scales);
    defer t.allocator.free(ext_q4.biases);
    try t.expect(std.math.isFinite(drafter.bf16ToF32(ext_q4.scales[0])));
    try t.expect(std.math.isFinite(drafter.bf16ToF32(ext_q4.biases[0])));
    try t.expect(drafter.bf16ToF32(ext_q4.scales[0]) > 0.0);
    try t.expectEqual(@as(u32, 0), ext_q4.words[0] & 0xF);
    try t.expectEqual(@as(u32, 15), (ext_q4.words[0] >> 4) & 0xF);
    try t.expectEqual(@as(u32, 12), (ext_q4.words[0] >> 8) & 0xF);

    const ext_qk4 = try quant.quantizeTensorToQk4(t.allocator, ext_t, 1, 256);
    defer t.allocator.free(ext_qk4);
    const hdr = std.mem.readInt(u32, ext_qk4[0..4], .little);
    const sc_h: f16 = @bitCast(@as(u16, @truncate(hdr)));
    const bi_h: f16 = @bitCast(@as(u16, @truncate(hdr >> 16)));
    try t.expect(std.math.isFinite(@as(f32, @floatCast(sc_h))));
    try t.expect(std.math.isFinite(@as(f32, @floatCast(bi_h))));
}

test "drafter quant: direct worker calls sanitize non-finite inputs and ignore empty or undersized ranges" {
    const drafter = @import("drafter.zig");
    var mixed: [256]f32 = @splat(std.math.nan(f32));
    mixed[0] = -1.0;
    mixed[1] = 2.0;
    mixed[2] = std.math.inf(f32);
    const tensor: st.Tensor = .{ .bytes = std.mem.sliceAsBytes(&mixed), .dtype = .f32, .shape = .{ 1, 256, 0, 0, 0, 0 }, .rank = 2 };

    var words: [32]u32 = @splat(0xdeadbeef);
    var scales: [4]u16 = @splat(0xffff);
    var biases: [4]u16 = @splat(0xffff);
    quant.quantRowsRange(.{ .src = tensor, .words = &words, .scales = &scales, .biases = &biases, .k = 256, .row_start = 1, .row_end = 0 });
    try t.expectEqual(@as(u32, 0xdeadbeef), words[0]);

    quant.quantRowsRange(.{ .src = tensor, .words = &words, .scales = &scales, .biases = &biases, .k = 256, .row_start = 0, .row_end = 1 });
    for (scales) |s| try t.expect(std.math.isFinite(drafter.bf16ToF32(s)));
    for (biases) |b| try t.expect(std.math.isFinite(drafter.bf16ToF32(b)));
    try t.expectEqual(@as(u16, 0), scales[1]);
    try t.expectEqual(@as(u16, 0), biases[1]);

    var qk4: [144]u8 = @splat(0xaa);
    quant.quantQk4RowsRange(.{ .src = tensor, .dst = &qk4, .k = 256, .row_start = 1, .row_end = 0 });
    try t.expectEqual(@as(u8, 0xaa), qk4[0]);

    quant.quantQk4RowsRange(.{ .src = tensor, .dst = &qk4, .k = 256, .row_start = 0, .row_end = 1 });
    for (0..4) |sub| {
        const hdr = std.mem.readInt(u32, qk4[sub * 4 ..][0..4], .little);
        const sc_h: f16 = @bitCast(@as(u16, @truncate(hdr)));
        const bi_h: f16 = @bitCast(@as(u16, @truncate(hdr >> 16)));
        try t.expect(std.math.isFinite(@as(f32, @floatCast(sc_h))));
        try t.expect(std.math.isFinite(@as(f32, @floatCast(bi_h))));
    }
    try t.expectEqual(@as(u32, 0), std.mem.readInt(u32, qk4[4..8], .little));
}
