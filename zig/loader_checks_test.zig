//! Checkpoint loader refusals (config.json, manifests, shard names, images), run by test-loader-checks-host.
test {
    _ = @import("src/families/step5/config.zig");
    _ = @import("src/families/step5/image.zig");
    _ = @import("src/families/zonos3/aligner_manifest.zig");
    _ = @import("src/families/muse_spark/config.zig");
    _ = @import("src/families/muse_spark/dflash2_config.zig");
    _ = @import("src/families/muse_glimmer/config.zig");
    _ = @import("src/families/minimax_m3/config.zig");
    _ = @import("src/families/qwen3_asr/config_test.zig");
    _ = @import("src/families/nemotron/config.zig");
}
