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
