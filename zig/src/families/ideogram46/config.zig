//! Model configuration constants for Ideogram 4.6 dev.
pub const hidden: usize = 4608;
pub const mlp_width: usize = 12288;
pub const layers: usize = 34;
pub const heads: usize = 18;
pub const head_dim: usize = 256;
pub const rope_half: usize = head_dim / 2; // 128
pub const adaln_dim: usize = 512;
pub const in_channels: usize = 128;
pub const ref_in_channels: usize = 512;
pub const llm_features_dim: usize = 53248; // 4096 * 13 Qwen3-VL taps
pub const rope_theta: f64 = 5_000_000.0;
pub const norm_eps: f32 = 1e-5;
pub const cond_norm_eps: f32 = 1e-6;
pub const final_norm_eps: f32 = 1e-6;
pub const image_pos_offset: i32 = 65536;
