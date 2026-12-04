//! Inkling 2's XPU glue launches: both builds, the frozen baseline's and the planted ones.
const limits = @import("xpu_limits.zig");
const Record = @import("xpu_records.zig").Record;

const native = limits.Format.native;

pub const records = [_]Record{
    .{
        .launch = .{ .name = "inkling2 glue ink2_embed", .symbol = "ink2_embed", .image = "inkling2_glue", .format = native, .threads = .{ 256, 1, 1 }, .slm = 64, .sub_group = 16, .grf = 256 },
        .usage = .{.{ .threads = .{ 256, 1, 1 }, .slm = 64, .sub_group = 16, .grf = 256 }},
    },
    .{
        .launch = .{ .name = "inkling2 glue ink2_mix", .symbol = "ink2_mix", .image = "inkling2_glue", .format = native, .threads = .{ 256, 1, 1 }, .slm = 27808, .sub_group = 16, .grf = 256 },
        .usage = .{.{ .threads = .{ 256, 1, 1 }, .slm = 27808, .sub_group = 16, .grf = 256 }},
    },
    .{
        .launch = .{ .name = "inkling2 glue ink2_mix_norm", .symbol = "ink2_mix_norm", .image = "inkling2_glue", .format = native, .threads = .{ 256, 1, 1 }, .slm = 192, .sub_group = 16, .grf = 256 },
        .usage = .{.{ .threads = .{ 256, 1, 1 }, .slm = 192, .sub_group = 16, .grf = 256 }},
    },
    .{
        .launch = .{ .name = "inkling2 glue ink2_conv", .symbol = "ink2_conv", .image = "inkling2_glue", .format = native, .threads = .{ 128, 1, 1 }, .sub_group = 16, .grf = 256 },
        .usage = .{.{ .threads = .{ 128, 1, 1 }, .sub_group = 16, .grf = 256 }},
    },
    .{
        .launch = .{ .name = "inkling2 glue ink2_conv_keep", .symbol = "ink2_conv_keep", .image = "inkling2_glue", .format = native, .threads = .{ 128, 1, 1 }, .sub_group = 16, .grf = 256 },
        .usage = .{.{ .threads = .{ 128, 1, 1 }, .sub_group = 16, .grf = 256 }},
    },
    .{
        .launch = .{ .name = "inkling2 glue ink2_topk", .symbol = "ink2_topk", .image = "inkling2_glue", .format = native, .threads = .{ 16, 1, 1 }, .slm = 64, .sub_group = 16, .grf = 256 },
        .usage = .{.{ .threads = .{ 16, 1, 1 }, .slm = 64, .sub_group = 16, .grf = 256 }},
    },
    .{
        .launch = .{ .name = "inkling2 glue ink2_softcap", .symbol = "ink2_softcap", .image = "inkling2_glue", .format = native, .threads = .{ 256, 1, 1 }, .slm = 128, .sub_group = 16, .grf = 256 },
        .usage = .{.{ .threads = .{ 256, 1, 1 }, .slm = 128, .sub_group = 16, .grf = 256 }},
    },
    .{
        .launch = .{ .name = "inkling2 glue ink2_top1", .symbol = "ink2_top1", .image = "inkling2_glue", .format = native, .threads = .{ 16, 1, 1 }, .sub_group = 16, .grf = 256 },
        .usage = .{.{ .threads = .{ 16, 1, 1 }, .sub_group = 16, .grf = 256 }},
    },
    .{
        .launch = .{ .name = "inkling2 glue ink2_dense", .symbol = "ink2_dense", .image = "inkling2_glue", .format = native, .threads = .{ 96, 1, 1 }, .slm = 192, .sub_group = 16, .grf = 256 },
        .usage = .{.{ .threads = .{ 96, 1, 1 }, .slm = 192, .sub_group = 16, .grf = 256 }},
    },
    .{
        .launch = .{ .name = "inkling2 glue ink2_proj", .symbol = "ink2_proj", .image = "inkling2_glue", .format = native, .threads = .{ 128, 1, 1 }, .slm = 16384, .sub_group = 16, .grf = 256 },
        .usage = .{.{ .threads = .{ 128, 1, 1 }, .slm = 16384, .sub_group = 16, .grf = 256 }},
    },
    .{
        .launch = .{ .name = "inkling2 glue (Mini-tiny) ink2_embed", .symbol = "ink2_embed", .image = "inkling2_glue_tiny", .format = native, .threads = .{ 256, 1, 1 }, .slm = 64, .sub_group = 16, .grf = 256 },
        .usage = .{.{ .threads = .{ 256, 1, 1 }, .slm = 64, .sub_group = 16, .grf = 256 }},
    },
    .{
        .launch = .{ .name = "inkling2 glue (Mini-tiny) ink2_mix", .symbol = "ink2_mix", .image = "inkling2_glue_tiny", .format = native, .threads = .{ 256, 1, 1 }, .slm = 3232, .sub_group = 16, .grf = 256 },
        .usage = .{.{ .threads = .{ 256, 1, 1 }, .slm = 3232, .sub_group = 16, .grf = 256 }},
    },
    .{
        .launch = .{ .name = "inkling2 glue (Mini-tiny) ink2_mix_norm", .symbol = "ink2_mix_norm", .image = "inkling2_glue_tiny", .format = native, .threads = .{ 256, 1, 1 }, .slm = 192, .sub_group = 16, .grf = 256 },
        .usage = .{.{ .threads = .{ 256, 1, 1 }, .slm = 192, .sub_group = 16, .grf = 256 }},
    },
    .{
        .launch = .{ .name = "inkling2 glue (Mini-tiny) ink2_conv", .symbol = "ink2_conv", .image = "inkling2_glue_tiny", .format = native, .threads = .{ 128, 1, 1 }, .sub_group = 16, .grf = 256 },
        .usage = .{.{ .threads = .{ 128, 1, 1 }, .sub_group = 16, .grf = 256 }},
    },
    .{
        .launch = .{ .name = "inkling2 glue (Mini-tiny) ink2_conv_keep", .symbol = "ink2_conv_keep", .image = "inkling2_glue_tiny", .format = native, .threads = .{ 128, 1, 1 }, .sub_group = 16, .grf = 256 },
        .usage = .{.{ .threads = .{ 128, 1, 1 }, .sub_group = 16, .grf = 256 }},
    },
    .{
        .launch = .{ .name = "inkling2 glue (Mini-tiny) ink2_topk", .symbol = "ink2_topk", .image = "inkling2_glue_tiny", .format = native, .threads = .{ 16, 1, 1 }, .slm = 64, .sub_group = 16, .grf = 256 },
        .usage = .{.{ .threads = .{ 16, 1, 1 }, .slm = 64, .sub_group = 16, .grf = 256 }},
    },
    .{
        .launch = .{ .name = "inkling2 glue (Mini-tiny) ink2_softcap", .symbol = "ink2_softcap", .image = "inkling2_glue_tiny", .format = native, .threads = .{ 256, 1, 1 }, .slm = 128, .sub_group = 16, .grf = 256 },
        .usage = .{.{ .threads = .{ 256, 1, 1 }, .slm = 128, .sub_group = 16, .grf = 256 }},
    },
    .{
        .launch = .{ .name = "inkling2 glue (Mini-tiny) ink2_top1", .symbol = "ink2_top1", .image = "inkling2_glue_tiny", .format = native, .threads = .{ 16, 1, 1 }, .sub_group = 16, .grf = 256 },
        .usage = .{.{ .threads = .{ 16, 1, 1 }, .sub_group = 16, .grf = 256 }},
    },
    .{
        .launch = .{ .name = "inkling2 glue (Mini-tiny) ink2_dense", .symbol = "ink2_dense", .image = "inkling2_glue_tiny", .format = native, .threads = .{ 96, 1, 1 }, .slm = 192, .sub_group = 16, .grf = 256 },
        .usage = .{.{ .threads = .{ 96, 1, 1 }, .slm = 192, .sub_group = 16, .grf = 256 }},
    },
    .{
        .launch = .{ .name = "inkling2 glue (Mini-tiny) ink2_proj", .symbol = "ink2_proj", .image = "inkling2_glue_tiny", .format = native, .threads = .{ 128, 1, 1 }, .slm = 16384, .sub_group = 16, .grf = 256 },
        .usage = .{.{ .threads = .{ 128, 1, 1 }, .slm = 16384, .sub_group = 16, .grf = 256 }},
    },
    .{
        .launch = .{ .name = "inkling2 upstream glue ink2_embed", .symbol = "ink2_embed", .image = "contract_inkling2_glue_upstream", .format = native, .threads = .{ 256, 1, 1 }, .slm = 64, .sub_group = 16, .grf = 256 },
        .usage = .{.{ .threads = .{ 256, 1, 1 }, .slm = 64, .sub_group = 16, .grf = 256 }},
    },
    .{
        .launch = .{ .name = "inkling2 upstream glue ink2_mix", .symbol = "ink2_mix", .image = "contract_inkling2_glue_upstream", .format = native, .threads = .{ 256, 1, 1 }, .slm = 27808, .sub_group = 16, .grf = 256 },
        .usage = .{.{ .threads = .{ 256, 1, 1 }, .slm = 27808, .sub_group = 16, .grf = 256 }},
    },
    .{
        .launch = .{ .name = "inkling2 upstream glue ink2_mix_norm", .symbol = "ink2_mix_norm", .image = "contract_inkling2_glue_upstream", .format = native, .threads = .{ 256, 1, 1 }, .slm = 192, .sub_group = 16, .grf = 256 },
        .usage = .{.{ .threads = .{ 256, 1, 1 }, .slm = 192, .sub_group = 16, .grf = 256 }},
    },
    .{
        .launch = .{ .name = "inkling2 upstream glue ink2_conv", .symbol = "ink2_conv", .image = "contract_inkling2_glue_upstream", .format = native, .threads = .{ 128, 1, 1 }, .sub_group = 16, .grf = 256 },
        .usage = .{.{ .threads = .{ 128, 1, 1 }, .sub_group = 16, .grf = 256 }},
    },
    .{
        .launch = .{ .name = "inkling2 upstream glue ink2_conv_keep", .symbol = "ink2_conv_keep", .image = "contract_inkling2_glue_upstream", .format = native, .threads = .{ 128, 1, 1 }, .sub_group = 16, .grf = 256 },
        .usage = .{.{ .threads = .{ 128, 1, 1 }, .sub_group = 16, .grf = 256 }},
    },
    .{
        .launch = .{ .name = "inkling2 upstream glue ink2_topk", .symbol = "ink2_topk", .image = "contract_inkling2_glue_upstream", .format = native, .threads = .{ 16, 1, 1 }, .slm = 64, .sub_group = 16, .grf = 256 },
        .usage = .{.{ .threads = .{ 16, 1, 1 }, .slm = 64, .sub_group = 16, .grf = 256 }},
    },
    .{
        .launch = .{ .name = "inkling2 upstream glue ink2_softcap", .symbol = "ink2_softcap", .image = "contract_inkling2_glue_upstream", .format = native, .threads = .{ 256, 1, 1 }, .slm = 128, .sub_group = 16, .grf = 256 },
        .usage = .{.{ .threads = .{ 256, 1, 1 }, .slm = 128, .sub_group = 16, .grf = 256 }},
    },
    .{
        .launch = .{ .name = "inkling2 upstream glue ink2_top1", .symbol = "ink2_top1", .image = "contract_inkling2_glue_upstream", .format = native, .threads = .{ 16, 1, 1 }, .sub_group = 16, .grf = 256 },
        .usage = .{.{ .threads = .{ 16, 1, 1 }, .sub_group = 16, .grf = 256 }},
    },
    .{
        .launch = .{ .name = "inkling2 upstream glue ink2_dense", .symbol = "ink2_dense", .image = "contract_inkling2_glue_upstream", .format = native, .threads = .{ 96, 1, 1 }, .slm = 192, .sub_group = 16, .grf = 256 },
        .usage = .{.{ .threads = .{ 96, 1, 1 }, .slm = 192, .sub_group = 16, .grf = 256 }},
    },
    .{
        .launch = .{ .name = "inkling2 upstream glue ink2_proj", .symbol = "ink2_proj", .image = "contract_inkling2_glue_upstream", .format = native, .threads = .{ 128, 1, 1 }, .slm = 16384, .sub_group = 16, .grf = 256 },
        .usage = .{.{ .threads = .{ 128, 1, 1 }, .slm = 16384, .sub_group = 16, .grf = 256 }},
    },
    .{
        .launch = .{ .name = "inkling2 planted glue ink2_mix_norm", .symbol = "ink2_mix_norm", .image = "contract_inkling2_glue_c_sum", .format = native, .threads = .{ 256, 1, 1 }, .slm = 192, .sub_group = 16, .grf = 256 },
        .usage = .{.{ .threads = .{ 256, 1, 1 }, .slm = 192, .sub_group = 16, .grf = 256 }},
    },
    .{
        .launch = .{ .name = "inkling2 planted glue ink2_embed", .symbol = "ink2_embed", .image = "contract_inkling2_glue_c_round", .format = native, .threads = .{ 256, 1, 1 }, .slm = 64, .sub_group = 16, .grf = 256 },
        .usage = .{.{ .threads = .{ 256, 1, 1 }, .slm = 64, .sub_group = 16, .grf = 256 }},
    },
    .{
        .launch = .{ .name = "inkling2 planted glue ink2_conv", .symbol = "ink2_conv", .image = "contract_inkling2_glue_c_round", .format = native, .threads = .{ 128, 1, 1 }, .sub_group = 16, .grf = 256 },
        .usage = .{.{ .threads = .{ 128, 1, 1 }, .sub_group = 16, .grf = 256 }},
    },
    .{
        .launch = .{ .name = "inkling2 planted glue ink2_softcap", .symbol = "ink2_softcap", .image = "contract_inkling2_glue_c_recip", .format = native, .threads = .{ 256, 1, 1 }, .slm = 128, .sub_group = 16, .grf = 256 },
        .usage = .{.{ .threads = .{ 256, 1, 1 }, .slm = 128, .sub_group = 16, .grf = 256 }},
    },
    .{
        .launch = .{ .name = "inkling2 planted glue ink2_topk", .symbol = "ink2_topk", .image = "contract_inkling2_glue_c_tie", .format = native, .threads = .{ 16, 1, 1 }, .slm = 64, .sub_group = 16, .grf = 256 },
        .usage = .{.{ .threads = .{ 16, 1, 1 }, .slm = 64, .sub_group = 16, .grf = 256 }},
    },
    .{
        .launch = .{ .name = "inkling2 planted glue ink2_dense", .symbol = "ink2_dense", .image = "contract_inkling2_glue_c_slice", .format = native, .threads = .{ 96, 1, 1 }, .slm = 192, .sub_group = 16, .grf = 256 },
        .usage = .{.{ .threads = .{ 96, 1, 1 }, .slm = 192, .sub_group = 16, .grf = 256 }},
    },
    .{
        .launch = .{ .name = "inkling2 planted glue ink2_proj", .symbol = "ink2_proj", .image = "contract_inkling2_glue_c_slice", .format = native, .threads = .{ 128, 1, 1 }, .slm = 16384, .sub_group = 16, .grf = 256 },
        .usage = .{.{ .threads = .{ 128, 1, 1 }, .slm = 16384, .sub_group = 16, .grf = 256 }},
    },
    .{
        .launch = .{ .name = "inkling2 planted glue ink2_dense, partials folded", .symbol = "ink2_dense", .image = "contract_inkling2_glue_c_fold", .format = native, .threads = .{ 96, 1, 1 }, .slm = 192, .sub_group = 16, .grf = 256 },
        .usage = .{.{ .threads = .{ 96, 1, 1 }, .slm = 192, .sub_group = 16, .grf = 256 }},
    },
    .{
        .launch = .{ .name = "inkling2 planted glue ink2_proj, slices folded", .symbol = "ink2_proj", .image = "contract_inkling2_glue_c_fold", .format = native, .threads = .{ 128, 1, 1 }, .slm = 16384, .sub_group = 16, .grf = 256 },
        .usage = .{.{ .threads = .{ 128, 1, 1 }, .slm = 16384, .sub_group = 16, .grf = 256 }},
    },
    .{
        .launch = .{ .name = "inkling2 planted glue ink2_embed, math swapped", .symbol = "ink2_embed", .image = "contract_inkling2_glue_c_math", .format = native, .threads = .{ 256, 1, 1 }, .slm = 64, .sub_group = 16, .grf = 256 },
        .usage = .{.{ .threads = .{ 256, 1, 1 }, .slm = 64, .sub_group = 16, .grf = 256 }},
    },
    .{
        .launch = .{ .name = "inkling2 planted glue ink2_mix, math swapped", .symbol = "ink2_mix", .image = "contract_inkling2_glue_c_math", .format = native, .threads = .{ 256, 1, 1 }, .slm = 27808, .sub_group = 16, .grf = 256 },
        .usage = .{.{ .threads = .{ 256, 1, 1 }, .slm = 27808, .sub_group = 16, .grf = 256 }},
    },
    .{
        .launch = .{ .name = "inkling2 planted glue ink2_mix_norm, math swapped", .symbol = "ink2_mix_norm", .image = "contract_inkling2_glue_c_math", .format = native, .threads = .{ 256, 1, 1 }, .slm = 192, .sub_group = 16, .grf = 256 },
        .usage = .{.{ .threads = .{ 256, 1, 1 }, .slm = 192, .sub_group = 16, .grf = 256 }},
    },
    .{
        .launch = .{ .name = "inkling2 planted glue ink2_dense, math swapped", .symbol = "ink2_dense", .image = "contract_inkling2_glue_c_math", .format = native, .threads = .{ 96, 1, 1 }, .slm = 192, .sub_group = 16, .grf = 256 },
        .usage = .{.{ .threads = .{ 96, 1, 1 }, .slm = 192, .sub_group = 16, .grf = 256 }},
    },
    .{
        .launch = .{ .name = "inkling2 planted glue ink2_softcap, math swapped", .symbol = "ink2_softcap", .image = "contract_inkling2_glue_c_math", .format = native, .threads = .{ 256, 1, 1 }, .slm = 128, .sub_group = 16, .grf = 256 },
        .usage = .{.{ .threads = .{ 256, 1, 1 }, .slm = 128, .sub_group = 16, .grf = 256 }},
    },
    .{
        .launch = .{ .name = "contract probe soft cap in the glue's module", .symbol = "probe_softcap", .image = "contract_probe_glue", .format = native, .threads = .{ 16, 1, 1 }, .sub_group = 16, .grf = 256 },
        .usage = .{.{ .threads = .{ 16, 1, 1 }, .sub_group = 16, .grf = 256 }},
    },
    .{
        .launch = .{ .name = "contract probe exp in the glue's module", .symbol = "probe_exp", .image = "contract_probe_glue", .format = native, .threads = .{ 16, 1, 1 }, .sub_group = 16, .grf = 256 },
        .usage = .{.{ .threads = .{ 16, 1, 1 }, .sub_group = 16, .grf = 256 }},
    },
    .{
        .launch = .{ .name = "contract probe rsqrt in the glue's module", .symbol = "probe_rsqrt", .image = "contract_probe_glue", .format = native, .threads = .{ 16, 1, 1 }, .sub_group = 16, .grf = 256 },
        .usage = .{.{ .threads = .{ 16, 1, 1 }, .sub_group = 16, .grf = 256 }},
    },
    .{
        .launch = .{ .name = "inkling2 glue ink2_proj_p", .symbol = "ink2_proj_p", .image = "inkling2_proj_p", .format = native, .threads = .{ 128, 1, 1 }, .sub_group = 16, .grf = 256 },
        .usage = .{.{ .threads = .{ 0, 0, 0 }, .sub_group = 16, .grf = 256 }}, // nGEN: group size unset
    },
    .{
        .launch = .{ .name = "inkling2 planted glue ink2_proj_p, four K slices", .symbol = "ink2_proj_p", .image = "contract_inkling2_proj_p_slices", .format = native, .threads = .{ 128, 1, 1 }, .sub_group = 16, .grf = 256 },
        .usage = .{.{ .threads = .{ 0, 0, 0 }, .sub_group = 16, .grf = 256 }}, // nGEN: group size unset
    },
    .{
        .launch = .{ .name = "inkling2 planted glue ink2_proj_p, bf16 by truncation", .symbol = "ink2_proj_p", .image = "contract_inkling2_proj_p_trunc", .format = native, .threads = .{ 128, 1, 1 }, .sub_group = 16, .grf = 256 },
        .usage = .{.{ .threads = .{ 0, 0, 0 }, .sub_group = 16, .grf = 256 }}, // nGEN: group size unset
    },
    .{
        .launch = .{ .name = "inkling2 planted glue ink2_proj_p, bf16 denormals flushed", .symbol = "ink2_proj_p", .image = "contract_inkling2_proj_p_denorm", .format = native, .threads = .{ 128, 1, 1 }, .sub_group = 16, .grf = 256 },
        .usage = .{.{ .threads = .{ 0, 0, 0 }, .sub_group = 16, .grf = 256 }}, // nGEN: group size unset
    },
};
