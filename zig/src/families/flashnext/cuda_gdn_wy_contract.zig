//! Device fixtures call the actual qwen4_moe WY wrapper, independently of the selected default family.
const shape = @import("cuda_shape.zig").qwen4_moe;
pub const ops = @import("cuda_batch_gdn_launch.zig").NS(shape);
pub const kernels = @import("cuda_batch_kernels.zig").NS(shape);
pub const cost_cache = @import("cuda_lane_cost_cache.zig").NS(shape);
pub const layout = @import("cuda_gdn_wy.zig");
