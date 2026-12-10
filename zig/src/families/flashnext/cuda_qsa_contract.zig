//! Qwen4 geometry and cache types used by the CUDA contracts.
const qwen4_shape = @import("cuda_shape.zig").qwen4_moe;

pub const shape = qwen4_shape;
pub const prompt = @import("cuda_prompt.zig").NS(qwen4_shape);
pub const mtp = @import("cuda_mtp.zig").NS(qwen4_shape);
pub const gdn = @import("cuda_gdn.zig").NS(qwen4_shape);
pub const weights = @import("cuda_prompt_wt.zig").NS(qwen4_shape);
pub const sizes = @import("cuda_seq_bytes.zig").NS(qwen4_shape);
pub const pages = @import("cuda_pages.zig").NS(qwen4_shape);
pub const snap = @import("cuda_snap.zig").NS(qwen4_shape);
pub const Heads = @import("cuda_heads.zig").NS(qwen4_shape).Heads;
pub const Qwen4Pg = @import("cuda_glue.zig").NS(qwen4_shape).Pg;
pub const Qwen4Media = @import("cuda_media.zig").NS(qwen4_shape).View;
