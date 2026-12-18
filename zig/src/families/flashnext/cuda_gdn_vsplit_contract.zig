//! Device fixtures call the actual qwen4_moe wrapper, independently of the tool's selected default family.
const shape = @import("cuda_shape.zig").qwen4_moe;
pub const ops = @import("cuda_batch_gdn_launch.zig").NS(shape);
pub const Cut = @import("cuda_gdn_fused.zig").NS(shape).Cut;
pub const layout = @import("cuda_gdn_vsplit.zig");
