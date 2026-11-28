//! Inkling2 launch-limit source selection, shared by the Metal contract resolver.
const std = @import("std");
const sources = @import("kernel_sources");

const Body = struct { here: []const u8, pre_m5: []const u8 };

pub fn source(name: []const u8) Body {
    const here = if (std.mem.startsWith(u8, name, "metal inkling2 dspark "))
        @import("inkling2_metal").inkling2_dspark
    else if (std.mem.startsWith(u8, name, "metal inkling2 dflash2 "))
        @import("inkling2_metal").inkling2_dflash2
    else if (std.mem.startsWith(u8, name, "metal inkling2 runtime "))
        @import("inkling2_metal").runtime
    else if (std.mem.startsWith(u8, name, "metal inkling2 tree "))
        @import("inkling2_metal").tree
    else if (std.mem.startsWith(u8, name, "metal inkling2 small "))
        @import("inkling2_metal").small_ops
    else if (std.mem.startsWith(u8, name, "metal inkling2 loop "))
        @import("inkling2_metal").loop
    else if (std.mem.startsWith(u8, name, "metal inkling2 experts "))
        @import("inkling2_metal").experts
    else if (std.mem.startsWith(u8, name, "metal inkling2 mma tf_ink2_dense"))
        @import("inkling2_metal").dense_mma
    else if (std.mem.startsWith(u8, name, "metal inkling2 dense "))
        @import("inkling2_metal").dense_tiled
    else if (std.mem.startsWith(u8, name, "metal inkling2 mma tf_inkling2_loop"))
        @import("inkling2_metal").loop_mma
    else if (std.mem.startsWith(u8, name, "metal inkling2 mma "))
        @import("inkling2_metal").experts_mma
    else if (std.mem.startsWith(u8, name, "metal inkling2 glue "))
        @import("inkling2_metal").glue
    else if (std.mem.startsWith(u8, name, "metal inkling2 sample tf_ink2_"))
        @import("inkling2_metal").sample
    else if (std.mem.startsWith(u8, name, "metal inkling2 sample "))
        sources.nemotron_sample
    else if (std.mem.startsWith(u8, name, "metal inkling2 prompt "))
        @import("inkling2_metal").prompt_attention
    else
        @import("inkling2_metal").attention;
    const pre_m5 = if (std.mem.startsWith(u8, name, "metal inkling2 prompt ")) @import("inkling2_metal").prompt_attention_pre_m5 else here;
    return .{ .here = here, .pre_m5 = pre_m5 };
}
