//! Source lookup for Muse Glimmer EXL3 contract launches beside the main Metal resolver.
const std = @import("std");
const sources = @import("kernel_sources");

pub fn resolveSource(name: []const u8) ![]const u8 {
    if (std.mem.startsWith(u8, name, "muse_glimmer exl3 fuse ")) return sources.muse_glimmer_exl3_fuse;
    if (std.mem.startsWith(u8, name, "muse_glimmer exl3 ops ")) return sources.muse_glimmer_ops;
    if (std.mem.startsWith(u8, name, "muse_glimmer exl3 df ")) return sources.muse_glimmer_dflash2;
    if (std.mem.startsWith(u8, name, "muse_glimmer exl3 tree ")) return sources.muse_glimmer_tree;
    if (std.mem.startsWith(u8, name, "muse_glimmer exl3 sample ")) return sources.muse_glimmer_tree_sample;
    if (std.mem.startsWith(u8, name, "muse_glimmer exl3 topk ")) return sources.muse_glimmer_tree_topk;
    return error.UnknownLaunch;
}
