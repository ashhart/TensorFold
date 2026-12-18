const std = @import("std");
const gguf = @import("gguf.zig");

test "FX113 GGUF invalid read geometry refuses before allocation" {
    var gf: gguf.GgufFile = undefined;
    const types = [_]gguf.GgmlType{ .f32, .f16, .bf16, .q4_0, .q4_k };
    for (types) |ty| {
        var fail = std.testing.FailingAllocator.init(std.testing.allocator, .{ .fail_index = 0 });
        const elems = ty.blockElems().?;
        const t = gguf.TensorInfo{ .name = "test", .n_dims = 1, .dims = .{ elems, 1, 1, 1 }, .ggml_type = ty, .data_offset = 0, .byte_len = ty.blockBytes().? - 1 };
        try std.testing.expectError(error.InvalidTensorSize, gf.readTensorAsF32(fail.allocator(), t));
        try std.testing.expectError(error.InvalidTensorSize, gf.readTensorAsF16(fail.allocator(), t));
        try std.testing.expect(!fail.has_induced_failure);
    }
}

test "FX113 GGUF partial blocks refuse before allocation and empty reads remain empty" {
    var gf: gguf.GgufFile = undefined;
    var fail = std.testing.FailingAllocator.init(std.testing.allocator, .{ .fail_index = 0 });
    var t = gguf.TensorInfo{ .name = "test", .n_dims = 1, .dims = .{ 31, 1, 1, 1 }, .ggml_type = .q4_0, .data_offset = 0, .byte_len = 18 };
    try std.testing.expectError(error.InvalidTensorSize, gf.readTensorAsF32(fail.allocator(), t));
    try std.testing.expectError(error.InvalidTensorSize, gf.readTensorAsF16(fail.allocator(), t));
    try std.testing.expect(!fail.has_induced_failure);
    t.dims[0] = 0;
    const f32s = try gf.readTensorAsF32(fail.allocator(), t);
    const f16s = try gf.readTensorAsF16(fail.allocator(), t);
    try std.testing.expectEqual(@as(usize, 0), f32s.len);
    try std.testing.expectEqual(@as(usize, 0), f16s.len);
}
