//! Qwen4 EXL3 item planning has one strict, default-off setting.
const Rule = @import("environment.zig").Rule;
pub const rules = [_]Rule{
    .{ .name = "TF_QWEN4_CUDA_EXL3_ITEMS", .scope = .cuda, .kind = .u64, .only = &.{ 0, 16 }, .forms = "0 (default) or 16: group selected Qwen4 EXL3 expert pairs in tiles of 16 for passes of at least 16 rows" },
};
