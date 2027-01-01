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
    _ = @import("config_test.zig");
    _ = @import("metal_parity_test.zig");
    _ = @import("attn_prefill_parity_test.zig");
    _ = @import("exl3_fuse_test.zig");
    _ = @import("q4k_metal_test.zig");
    _ = mg.exl3_fuse.prefill_fuse;
    _ = @import("exl3_fallback_test.zig");
    _ = @import("snapshot_test.zig");
    _ = @import("dflash2_tree_test.zig");
    _ = @import("dflash2_q8_metal_test.zig");
    _ = @import("dflash2_batch_test.zig");
    _ = @import("dflash2_q4_head_test.zig");
    _ = @import("gpu_plan_test.zig");
    _ = @import("exl3_rows_metal_test.zig");
    _ = mg.exl3_rows;
    _ = mg.exl3_nax_launch;
    _ = @import("tree_sample_test.zig");
    _ = @import("tree_sample_e2e_test.zig");
    _ = @import("attn_gqa16_test.zig");
    _ = @import("nax_attn_test.zig");
}
