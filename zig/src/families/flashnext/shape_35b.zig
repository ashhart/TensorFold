//! Qwen4-35B-A3B CUDA shape constants.
pub const layers_n: usize = 40;
pub const dims: usize = 2048;
pub const low: usize = 256;
pub const experts_n: usize = 256;
pub const top_k: usize = 8;
pub const moe_w: usize = 512;
pub const q_heads: usize = 16;
pub const kv_heads: usize = 2;
pub const nk: usize = 16;
pub const nv: usize = 32;
pub const window: usize = 1048576;
