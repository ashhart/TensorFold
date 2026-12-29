//! Compiler-derived Muse Glimmer lossless text launch usage on gfx1030, gfx1100, gfx1151 and gfx1201.
const Record = @import("hip_records.zig").Record;
pub const records = [_]Record{
    .{ .launch = .{ .name = "Muse Glimmer tf_mg_embed_norm", .symbol = "tf_mg_embed_norm", .image = "muse_glimmer", .threads = 256 }, .usage = .{
        .{ .vgprs = 21, .sgprs = 22, .lds = 32, .private = 0, .bound = 256, .wave = 32 },
        .{ .vgprs = 22, .sgprs = 22, .lds = 32, .private = 0, .bound = 256, .wave = 32 },
        .{ .vgprs = 22, .sgprs = 22, .lds = 32, .private = 0, .bound = 256, .wave = 32 },
        .{ .vgprs = 21, .sgprs = 24, .lds = 32, .private = 0, .bound = 256, .wave = 32 },
    } },
    .{ .launch = .{ .name = "Muse Glimmer tf_mg_rms", .symbol = "tf_mg_rms", .image = "muse_glimmer", .threads = 256 }, .usage = .{
        .{ .vgprs = 16, .sgprs = 18, .lds = 32, .private = 0, .bound = 256, .wave = 32 },
        .{ .vgprs = 12, .sgprs = 18, .lds = 32, .private = 0, .bound = 256, .wave = 32 },
        .{ .vgprs = 12, .sgprs = 18, .lds = 32, .private = 0, .bound = 256, .wave = 32 },
        .{ .vgprs = 12, .sgprs = 16, .lds = 32, .private = 0, .bound = 256, .wave = 32 },
    } },
    .{ .launch = .{ .name = "Muse Glimmer tf_mg_post_add_rms", .symbol = "tf_mg_post_add_rms", .image = "muse_glimmer", .threads = 256 }, .usage = .{
        .{ .vgprs = 125, .sgprs = 24, .lds = 64, .private = 0, .bound = 256, .wave = 32 },
        .{ .vgprs = 125, .sgprs = 26, .lds = 64, .private = 0, .bound = 256, .wave = 32 },
        .{ .vgprs = 125, .sgprs = 24, .lds = 64, .private = 0, .bound = 256, .wave = 32 },
        .{ .vgprs = 123, .sgprs = 28, .lds = 64, .private = 0, .bound = 256, .wave = 32 },
    } },
    .{ .launch = .{ .name = "Muse Glimmer tf_mg_qk", .symbol = "tf_mg_qk", .image = "muse_glimmer", .threads = 128 }, .usage = .{
        .{ .vgprs = 20, .sgprs = 21, .lds = 528, .private = 0, .bound = 128, .wave = 32 },
        .{ .vgprs = 28, .sgprs = 21, .lds = 528, .private = 0, .bound = 128, .wave = 32 },
        .{ .vgprs = 20, .sgprs = 21, .lds = 528, .private = 0, .bound = 128, .wave = 32 },
        .{ .vgprs = 20, .sgprs = 21, .lds = 528, .private = 0, .bound = 128, .wave = 32 },
    } },
    .{ .launch = .{ .name = "Muse Glimmer tf_mg_softcap", .symbol = "tf_mg_softcap", .image = "muse_glimmer", .threads = 256 }, .usage = .{
        .{ .vgprs = 8, .sgprs = 10, .lds = 0, .private = 0, .bound = 256, .wave = 32 },
        .{ .vgprs = 8, .sgprs = 18, .lds = 0, .private = 0, .bound = 256, .wave = 32 },
        .{ .vgprs = 8, .sgprs = 10, .lds = 0, .private = 0, .bound = 256, .wave = 32 },
        .{ .vgprs = 8, .sgprs = 10, .lds = 0, .private = 0, .bound = 256, .wave = 32 },
    } },
    .{ .launch = .{ .name = "Muse Glimmer tf_mg_argmax_f32", .symbol = "tf_mg_argmax_f32", .image = "muse_glimmer", .threads = 256 }, .usage = .{
        .{ .vgprs = 12, .sgprs = 17, .lds = 64, .private = 0, .bound = 256, .wave = 32 },
        .{ .vgprs = 12, .sgprs = 18, .lds = 64, .private = 0, .bound = 256, .wave = 32 },
        .{ .vgprs = 12, .sgprs = 17, .lds = 64, .private = 0, .bound = 256, .wave = 32 },
        .{ .vgprs = 12, .sgprs = 17, .lds = 64, .private = 0, .bound = 256, .wave = 32 },
    } },
    .{ .launch = .{ .name = "Muse Glimmer tf_mg_qk_kv", .symbol = "tf_mg_qk_kv", .image = "muse_glimmer", .threads = 128 }, .usage = .{
        .{ .vgprs = 33, .sgprs = 26, .lds = 0, .private = 0, .bound = 128, .wave = 32 },
        .{ .vgprs = 39, .sgprs = 26, .lds = 0, .private = 0, .bound = 128, .wave = 32 },
        .{ .vgprs = 33, .sgprs = 26, .lds = 0, .private = 0, .bound = 128, .wave = 32 },
        .{ .vgprs = 33, .sgprs = 26, .lds = 0, .private = 0, .bound = 128, .wave = 32 },
    } },
    .{ .launch = .{ .name = "Muse Glimmer tf_mg_qk_kv_row", .symbol = "tf_mg_qk_kv_row", .image = "muse_glimmer", .threads = 256 }, .usage = .{
        .{ .vgprs = 0, .served = false },
        .{ .vgprs = 0, .served = false },
        .{ .vgprs = 0, .served = false },
        .{ .vgprs = 31, .sgprs = 33, .lds = 512, .private = 0, .bound = 256, .wave = 32 },
    } },
    .{ .launch = .{ .name = "Muse Glimmer tf_mg_nv4_tail_r16", .symbol = "tf_mg_nv4_tail_r16", .image = "muse_glimmer", .threads = 128 }, .usage = .{
        .{ .vgprs = 0, .served = false },
        .{ .vgprs = 0, .served = false },
        .{ .vgprs = 0, .served = false },
        .{ .vgprs = 129, .sgprs = 46, .lds = 8240, .private = 0, .bound = 128, .wave = 32 },
    } },
    .{ .launch = .{ .name = "Muse Glimmer tf_mg_nv4_tail_r32", .symbol = "tf_mg_nv4_tail_r32", .image = "muse_glimmer", .threads = 256 }, .usage = .{
        .{ .vgprs = 0, .served = false },
        .{ .vgprs = 0, .served = false },
        .{ .vgprs = 0, .served = false },
        .{ .vgprs = 149, .sgprs = 44, .lds = 16464, .private = 0, .bound = 256, .wave = 32 },
    } },
    .{ .launch = .{ .name = "Muse Glimmer tf_mg_snap_copy", .symbol = "tf_mg_snap_copy", .image = "muse_glimmer", .threads = 256 }, .usage = .{
        .{ .vgprs = 9, .sgprs = 12, .lds = 0, .private = 0, .bound = 256, .wave = 32 },
        .{ .vgprs = 9, .sgprs = 18, .lds = 0, .private = 0, .bound = 256, .wave = 32 },
        .{ .vgprs = 9, .sgprs = 12, .lds = 0, .private = 0, .bound = 256, .wave = 32 },
        .{ .vgprs = 9, .sgprs = 12, .lds = 0, .private = 0, .bound = 256, .wave = 32 },
    } },
    .{ .launch = .{ .name = "Muse Glimmer tf_mg_e4m3_to_bf16", .symbol = "tf_mg_e4m3_to_bf16", .image = "muse_glimmer", .threads = 256 }, .usage = .{
        .{ .vgprs = 6, .sgprs = 10, .lds = 0, .private = 0, .bound = 256, .wave = 32 },
        .{ .vgprs = 6, .sgprs = 18, .lds = 0, .private = 0, .bound = 256, .wave = 32 },
        .{ .vgprs = 6, .sgprs = 8, .lds = 0, .private = 0, .bound = 256, .wave = 32 },
        .{ .vgprs = 6, .sgprs = 8, .lds = 0, .private = 0, .bound = 256, .wave = 32 },
    } },
};
