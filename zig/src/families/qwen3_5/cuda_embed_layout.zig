//! Aligned storage layout shared by affine embedding placement and its weight loader.
pub const EmbedLayout = struct {
    word_bytes: usize,
    param_bytes: usize,
    scale_at: usize,
    bias_at: usize,
    bytes: usize,
};
