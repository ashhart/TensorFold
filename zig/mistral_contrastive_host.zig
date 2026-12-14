//! Portable source checks for the Mistral embedding family.
test {
    _ = @import("src/families/mistral_contrastive/config.zig");
    _ = @import("src/families/mistral_contrastive/image.zig");
    _ = @import("src/families/mistral_contrastive/video.zig");
}
