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
pub const cuda = blk: {
    var out: [measured.len + projected.len]reg.CudaRecord = undefined;
    for (measured ++ projected, &out, 0..) |m, *r, i| r.* = .{
        .launch = .{ .name = "tfq6 " ++ m[0], .symbol = m[0], .image = "tfq6", .threads = if (i < measured.len) 256 else 128, .min_sm = 80 },
        .usage = m[1],
        .later_pending = i >= measured.len,
    };
    break :blk out;
};
