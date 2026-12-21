//! Host and live Metal 4 test root for Muse Glimmer 1.5.
const mg = @import("muse_glimmer");

test {
    _ = mg;
    _ = mg.config;
    _ = mg.vision_config;
    _ = mg.media;
    _ = mg.state;
    _ = mg.round;
    _ = mg.exl3_dflash;
    _ = mg.sioq_weights;
    _ = mg.sioq;
    _ = @import("config_test.zig");
    _ = @import("sioq_weights_test.zig");
    _ = @import("metal_parity_test.zig");
    _ = @import("exl3_fuse_test.zig");
    _ = @import("q4k_metal_test.zig");
    _ = mg.exl3_fuse.prefill_fuse;
    _ = @import("exl3_fallback_test.zig");
    _ = @import("snapshot_test.zig");
    _ = @import("metal_sioq_parity_test.zig");
}
