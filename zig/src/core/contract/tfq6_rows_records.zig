//! TFQ6 decode rows: launch geometry and nvcc 13.0's usage on five SMs; nvcc 13.3 compiles the same.
const std = @import("std");
const reg = @import("registry.zig");
const U = @FieldType(reg.CudaRecord, "usage");
const measured = [_]struct { []const u8, U }{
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
pub const cuda = blk: {
    var out: [measured.len]reg.CudaRecord = undefined;
    for (measured, &out) |m, *r| r.* = .{
        .launch = .{ .name = "tfq6 " ++ m[0], .symbol = m[0], .image = "tfq6", .threads = 256, .min_sm = 80 },
        .usage = m[1],
    };
    break :blk out;
};
