//! Qwen4 EXL3 item planning has one strict, default-off setting.
const Rule = @import("environment.zig").Rule;
pub const rules = [_]Rule{
    .{ .name = "TF_QWEN4_TFQ6_MR", .scope = .metal, .kind = .flag, .blank_default = false, .forms = "0 (default) or 1: experimental multi-row TFP6 experts and fused BF16 router with reserved workspace" },
    .{ .name = "TF_QWEN4_TARGET_NAX_Q8", .scope = .metal, .kind = .flag, .blank_default = false, .forms = "0 (default) or 1: experimental target mlx8 NAX repack and projection/HC dispatch; requires TF_METAL4=1 and tensor units; unqualified for byte equality" },
    .{ .name = "TF_QWEN4_CUDA_EXL3_ITEMS", .scope = .cuda, .kind = .u64, .only = &.{ 0, 16 }, .forms = "0 (default) or 16: group selected Qwen4 EXL3 expert pairs in tiles of 16 for passes of at least 16 rows" },
};
