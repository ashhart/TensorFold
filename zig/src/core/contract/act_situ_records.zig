//! act_rows' SiTU (tf_situ_rows, ERNIE 5.5's and Kimi K3's) launch records, at the launcher's two block sizes.
const CudaRecord = @import("registry.zig").CudaRecord;
const Usage = @FieldType(CudaRecord, "usage");

const situ_usage: Usage = .{ .{ .regs = 35, .static = 0, .bound = 256 }, .{ .regs = 35, .static = 0, .bound = 256 }, .{ .regs = 35, .static = 0, .bound = 256 }, .{ .regs = 34, .static = 0, .bound = 256 }, .{ .regs = 34, .static = 0, .bound = 256 } };

pub const cuda = [_]CudaRecord{
    .{ .launch = .{ .name = "act_rows tf_situ_rows", .symbol = "tf_situ_rows", .image = "act_rows", .threads = 256 }, .usage = situ_usage },
    .{ .launch = .{ .name = "act_rows tf_situ_rows, 16 rows or fewer", .symbol = "tf_situ_rows", .image = "act_rows", .threads = 128 }, .usage = situ_usage },
};
