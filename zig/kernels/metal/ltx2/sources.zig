//! LTX-2.5 Metal kernel sources: Gemma 4 text encoder, DiT, bidirectional attention, 3D VAE, and audio vocoder.

pub const gemma4_te = @embedFile("gemma4_te.metal");
pub const dit = @embedFile("dit.metal");
pub const attn = @embedFile("attn.metal");
pub const vae3d = @embedFile("vae3d.metal");
pub const audio = @embedFile("audio.metal");
