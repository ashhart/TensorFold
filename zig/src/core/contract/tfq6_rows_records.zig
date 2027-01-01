//! TFQ6 decode rows: launch geometry and nvcc 13.0's usage on five SMs; nvcc 13.3 compiles the A16 ones the same.
const std = @import("std");
const reg = @import("registry.zig");
const U = @FieldType(reg.CudaRecord, "usage");
const Row = struct { []const u8, U };
const measured = [_]Row{
    .{ "tf_tfq6_decode_a16_rows_r3", .{ .{ .regs = 111, .static = 20480, .bound = 256 }, .{ .regs = 115, .static = 20480, .bound = 256 }, .{ .regs = 115, .static = 20480, .bound = 256 }, .{ .regs = 127, .static = 20480, .bound = 256 }, .{ .regs = 127, .static = 20480, .bound = 256 } } },
    .{ "tf_tfq6_decode_a16_rows_r4", .{ .{ .regs = 111, .static = 20480, .bound = 256 }, .{ .regs = 125, .static = 20480, .bound = 256 }, .{ .regs = 125, .static = 20480, .bound = 256 }, .{ .regs = 127, .static = 20480, .bound = 256 }, .{ .regs = 127, .static = 20480, .bound = 256 } } },
    .{ "tf_tfq6_decode_a16_rows_r5", .{ .{ .regs = 115, .static = 20480, .bound = 256 }, .{ .regs = 123, .static = 20480, .bound = 256 }, .{ .regs = 123, .static = 20480, .bound = 256 }, .{ .regs = 127, .static = 20480, .bound = 256 }, .{ .regs = 127, .static = 20480, .bound = 256 } } },
    .{ "tf_tfq6_decode_a16_rows_r6", .{ .{ .regs = 115, .static = 20480, .bound = 256 }, .{ .regs = 123, .static = 20480, .bound = 256 }, .{ .regs = 123, .static = 20480, .bound = 256 }, .{ .regs = 127, .static = 20480, .bound = 256 }, .{ .regs = 127, .static = 20480, .bound = 256 } } },
    .{ "tf_tfq6_decode_a16_rows_r7", .{ .{ .regs = 115, .static = 20480, .bound = 256 }, .{ .regs = 127, .static = 20480, .bound = 256 }, .{ .regs = 127, .static = 20480, .bound = 256 }, .{ .regs = 127, .static = 20480, .bound = 256 }, .{ .regs = 127, .static = 20480, .bound = 256 } } },
    .{ "tf_tfq6_decode_a16_rows_r8", .{ .{ .regs = 118, .static = 20480, .bound = 256 }, .{ .regs = 127, .static = 20480, .bound = 256 }, .{ .regs = 127, .static = 20480, .bound = 256 }, .{ .regs = 127, .static = 20480, .bound = 256 }, .{ .regs = 127, .static = 20480, .bound = 256 } } },
    .{ "tf_tfq6_decode_a16_rows_r9", .{ .{ .regs = 120, .static = 20480, .bound = 256 }, .{ .regs = 127, .static = 20480, .bound = 256 }, .{ .regs = 127, .static = 20480, .bound = 256 }, .{ .regs = 127, .static = 20480, .bound = 256 }, .{ .regs = 127, .static = 20480, .bound = 256 } } },
    .{ "tf_tfq6_decode_a16_rows_r10", .{ .{ .regs = 121, .static = 20480, .bound = 256 }, .{ .regs = 127, .static = 20480, .bound = 256 }, .{ .regs = 127, .static = 20480, .bound = 256 }, .{ .regs = 127, .static = 20480, .bound = 256 }, .{ .regs = 127, .static = 20480, .bound = 256 } } },
    .{ "tf_tfq6_decode_a16_rows_r11", .{ .{ .regs = 115, .static = 20480, .bound = 256 }, .{ .regs = 128, .static = 20480, .bound = 256 }, .{ .regs = 128, .static = 20480, .bound = 256 }, .{ .regs = 128, .static = 20480, .bound = 256 }, .{ .regs = 128, .static = 20480, .bound = 256 } } },
    .{ "tf_tfq6_decode_a16_rows_r12", .{ .{ .regs = 114, .static = 20480, .bound = 256 }, .{ .regs = 127, .static = 20480, .bound = 256 }, .{ .regs = 127, .static = 20480, .bound = 256 }, .{ .regs = 127, .static = 20480, .bound = 256 }, .{ .regs = 127, .static = 20480, .bound = 256 } } },
};
/// A 6-bit matrix under A8 (tfq6_project.cuh), by rows: nvcc 13.0's usage, later compilers' pending.
const projected = [_]Row{
    .{ "tf_tfq6_project_a8_m1", .{ .{ .regs = 77, .static = 0, .bound = 128 }, .{ .regs = 77, .static = 0, .bound = 128 }, .{ .regs = 77, .static = 0, .bound = 128 }, .{ .regs = 80, .static = 0, .bound = 128 }, .{ .regs = 80, .static = 0, .bound = 128 } } },
    .{ "tf_tfq6_project_a8_m2", .{ .{ .regs = 78, .static = 0, .bound = 128 }, .{ .regs = 78, .static = 0, .bound = 128 }, .{ .regs = 78, .static = 0, .bound = 128 }, .{ .regs = 83, .static = 0, .bound = 128 }, .{ .regs = 83, .static = 0, .bound = 128 } } },
    .{ "tf_tfq6_project_a8_m3", .{ .{ .regs = 85, .static = 0, .bound = 128 }, .{ .regs = 85, .static = 0, .bound = 128 }, .{ .regs = 85, .static = 0, .bound = 128 }, .{ .regs = 84, .static = 0, .bound = 128 }, .{ .regs = 84, .static = 0, .bound = 128 } } },
    .{ "tf_tfq6_project_a8_m4", .{ .{ .regs = 79, .static = 0, .bound = 128 }, .{ .regs = 79, .static = 0, .bound = 128 }, .{ .regs = 79, .static = 0, .bound = 128 }, .{ .regs = 81, .static = 0, .bound = 128 }, .{ .regs = 81, .static = 0, .bound = 128 } } },
    .{ "tf_tfq6_project_a8_m5", .{ .{ .regs = 85, .static = 0, .bound = 128 }, .{ .regs = 85, .static = 0, .bound = 128 }, .{ .regs = 85, .static = 0, .bound = 128 }, .{ .regs = 84, .static = 0, .bound = 128 }, .{ .regs = 84, .static = 0, .bound = 128 } } },
    .{ "tf_tfq6_project_a8_m6", .{ .{ .regs = 78, .static = 0, .bound = 128 }, .{ .regs = 78, .static = 0, .bound = 128 }, .{ .regs = 78, .static = 0, .bound = 128 }, .{ .regs = 82, .static = 0, .bound = 128 }, .{ .regs = 82, .static = 0, .bound = 128 } } },
    .{ "tf_tfq6_project_a8_m7", .{ .{ .regs = 80, .static = 0, .bound = 128 }, .{ .regs = 80, .static = 0, .bound = 128 }, .{ .regs = 80, .static = 0, .bound = 128 }, .{ .regs = 84, .static = 0, .bound = 128 }, .{ .regs = 84, .static = 0, .bound = 128 } } },
    .{ "tf_tfq6_project_a8_m8", .{ .{ .regs = 79, .static = 0, .bound = 128 }, .{ .regs = 79, .static = 0, .bound = 128 }, .{ .regs = 79, .static = 0, .bound = 128 }, .{ .regs = 84, .static = 0, .bound = 128 }, .{ .regs = 84, .static = 0, .bound = 128 } } },
};
/// A 6-bit matrix on FP16 inputs (tfq6_f16_rows.cuh, tfq6_f16_heads.cuh): nvcc 13.0's usage, later compilers' pending.
const halves = [_]Row{
    .{ "tf_tfq6_f16_rotate", .{ .{ .regs = 18, .static = 0, .bound = 256 }, .{ .regs = 18, .static = 0, .bound = 256 }, .{ .regs = 18, .static = 0, .bound = 256 }, .{ .regs = 20, .static = 0, .bound = 256 }, .{ .regs = 20, .static = 0, .bound = 256 } } },
    .{ "tf_tfq6_f16_rows", .{ .{ .regs = 116, .static = 8704, .bound = 256 }, .{ .regs = 116, .static = 8704, .bound = 256 }, .{ .regs = 116, .static = 8704, .bound = 256 }, .{ .regs = 116, .static = 9728, .bound = 256 }, .{ .regs = 116, .static = 9728, .bound = 256 } } },
    .{ "tf_tfq6_f16_prompt", .{ .{ .regs = 128, .static = 34816, .bound = 256 }, .{ .regs = 128, .static = 34816, .bound = 256 }, .{ .regs = 128, .static = 34816, .bound = 256 }, .{ .regs = 128, .static = 35840, .bound = 256 }, .{ .regs = 128, .static = 35840, .bound = 256 } } },
    .{ "tf_tfq6_f16_heads_16", .{ .{ .regs = 128, .static = 19648, .bound = 256 }, .{ .regs = 128, .static = 19648, .bound = 256 }, .{ .regs = 128, .static = 19648, .bound = 256 }, .{ .regs = 127, .static = 20672, .bound = 256 }, .{ .regs = 127, .static = 20672, .bound = 256 } } },
    .{ "tf_tfq6_f16_heads_64", .{ .{ .regs = 128, .static = 33024, .bound = 256 }, .{ .regs = 128, .static = 33024, .bound = 256 }, .{ .regs = 128, .static = 33024, .bound = 256 }, .{ .regs = 118, .static = 34048, .bound = 256 }, .{ .regs = 118, .static = 34048, .bound = 256 } } },
};
pub const cuda = blk: {
    var out: [measured.len + projected.len + halves.len]reg.CudaRecord = undefined;
    for (measured ++ projected ++ halves, &out, 0..) |m, *r, i| r.* = .{
        .launch = .{ .name = "tfq6 " ++ m[0], .symbol = m[0], .image = "tfq6", .threads = if (i < measured.len or i >= measured.len + projected.len) 256 else 128, .min_sm = 80 },
        .usage = m[1],
        .later_pending = i >= measured.len,
    };
    break :blk out;
};
