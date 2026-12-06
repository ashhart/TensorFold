//! Typed Cosmos3 operator geometry; checkpoint aliases and tensor names require a publisher fixture first.
const std = @import("std");
pub const Text = struct { hidden: usize, intermediate: usize, layers: usize, heads: usize, kv_heads: usize, head_dim: usize, vocab: usize };
pub const Vision = struct { hidden: usize, intermediate: usize, layers: usize, heads: usize, patch: usize };
pub const NormSite = enum { patch, merged };
pub const Config = struct {
    text: Text,
    vision: Vision,
    norm_site: NormSite,
    eps: f64,

    pub fn validate(c: Config) !void {
        const text = c.text;
        if (text.layers != 28 or text.hidden == 0 or text.intermediate == 0 or text.vocab == 0 or
            text.heads == 0 or text.kv_heads == 0 or text.head_dim == 0 or text.heads % text.kv_heads != 0 or
            text.head_dim % 2 != 0) return error.TextGeometry;
        if ((std.math.mul(usize, text.heads, text.head_dim) catch return error.TextGeometry) != text.hidden)
            return error.TextGeometry;
        const vision = c.vision;
        if (vision.hidden == 0 or vision.intermediate == 0 or vision.layers == 0 or vision.heads == 0 or
            vision.patch == 0 or vision.hidden % vision.heads != 0) return error.VisionGeometry;
        _ = try c.mergedWidth();
        if (!std.math.isFinite(c.eps) or c.eps <= 0) return error.NormEpsilon;
    }

    pub fn mergedWidth(c: Config) !usize {
        return std.math.mul(usize, c.vision.hidden, 4) catch error.VisionGeometry;
    }

    pub fn normWidth(c: Config) !usize {
        return if (c.norm_site == .patch) c.vision.hidden else c.mergedWidth();
    }

    /// Grid dimensions count encoder patches, before merging adjacent 2x2 neighborhoods.
    pub fn imageTokens(c: Config, rows: usize, cols: usize) !usize {
        try c.validate();
        if (rows == 0 or cols == 0 or rows % 2 != 0 or cols % 2 != 0) return error.PatchGrid;
        return std.math.mul(usize, rows / 2, cols / 2) catch error.PatchGrid;
    }
};
