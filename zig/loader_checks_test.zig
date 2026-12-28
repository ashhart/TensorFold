//! Checkpoint loader refusals (config.json, manifests, shard names, images), run by test-loader-checks-host.
test {
    _ = @import("src/families/step5/config.zig");
    _ = @import("src/families/step5/image.zig");
    _ = @import("src/families/zonos3/aligner_manifest.zig");
}
