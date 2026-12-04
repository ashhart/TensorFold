//! Inkling 2's DSpark launches on XPU: the drafter's kernels, the frozen baseline's, the probes and the planted ones.
const limits = @import("xpu_limits.zig");
const Record = @import("xpu_records.zig").Record;

const native = limits.Format.native;

pub const records = [_]Record{
    .{
        .launch = .{ .name = "inkling2 dspark dsp_mix", .symbol = "dsp_mix", .image = "inkling2_dspark", .format = native, .threads = .{ 256, 1, 1 }, .slm = 64, .sub_group = 16, .grf = 256 },
        .usage = .{.{ .threads = .{ 256, 1, 1 }, .slm = 64, .sub_group = 16, .grf = 256 }},
    },
    .{
        .launch = .{ .name = "inkling2 dspark dsp_addnorm", .symbol = "dsp_addnorm", .image = "inkling2_dspark", .format = native, .threads = .{ 256, 1, 1 }, .slm = 64, .sub_group = 16, .grf = 256 },
        .usage = .{.{ .threads = .{ 256, 1, 1 }, .slm = 64, .sub_group = 16, .grf = 256 }},
    },
    .{
        .launch = .{ .name = "inkling2 dspark dsp_embed", .symbol = "dsp_embed", .image = "inkling2_dspark", .format = native, .threads = .{ 256, 1, 1 }, .slm = 64, .sub_group = 16, .grf = 256 },
        .usage = .{.{ .threads = .{ 256, 1, 1 }, .slm = 64, .sub_group = 16, .grf = 256 }},
    },
    .{
        .launch = .{ .name = "inkling2 dspark dsp_prep", .symbol = "dsp_prep", .image = "inkling2_dspark", .format = native, .threads = .{ 64, 1, 1 }, .slm = 32, .sub_group = 16, .grf = 256 },
        .usage = .{.{ .threads = .{ 64, 1, 1 }, .slm = 32, .sub_group = 16, .grf = 256 }},
    },
    .{
        .launch = .{ .name = "inkling2 dspark dsp_attn", .symbol = "dsp_attn", .image = "inkling2_dspark", .format = native, .threads = .{ 128, 1, 1 }, .sub_group = 16, .grf = 256 },
        .usage = .{.{ .threads = .{ 128, 1, 1 }, .sub_group = 16, .grf = 256 }},
    },
    .{
        .launch = .{ .name = "inkling2 dspark dsp_merge", .symbol = "dsp_merge", .image = "inkling2_dspark", .format = native, .threads = .{ 128, 1, 1 }, .sub_group = 16, .grf = 256 },
        .usage = .{.{ .threads = .{ 128, 1, 1 }, .sub_group = 16, .grf = 256 }},
    },
    .{
        .launch = .{ .name = "inkling2 dspark dsp_silu", .symbol = "dsp_silu", .image = "inkling2_dspark", .format = native, .threads = .{ 256, 1, 1 }, .sub_group = 16, .grf = 256 },
        .usage = .{.{ .threads = .{ 256, 1, 1 }, .sub_group = 16, .grf = 256 }},
    },
    .{
        .launch = .{ .name = "inkling2 dspark dsp_rnn_in", .symbol = "dsp_rnn_in", .image = "inkling2_dspark", .format = native, .threads = .{ 256, 1, 1 }, .sub_group = 16, .grf = 256 },
        .usage = .{.{ .threads = .{ 256, 1, 1 }, .sub_group = 16, .grf = 256 }},
    },
    .{
        .launch = .{ .name = "inkling2 dspark dsp_gates", .symbol = "dsp_gates", .image = "inkling2_dspark", .format = native, .threads = .{ 256, 1, 1 }, .sub_group = 16, .grf = 256 },
        .usage = .{.{ .threads = .{ 256, 1, 1 }, .sub_group = 16, .grf = 256 }},
    },
    .{
        .launch = .{ .name = "inkling2 dspark dsp_step_a", .symbol = "dsp_step_a", .image = "inkling2_dspark", .format = native, .threads = .{ 256, 1, 1 }, .slm = 128, .sub_group = 16, .grf = 256 },
        .usage = .{.{ .threads = .{ 256, 1, 1 }, .slm = 128, .sub_group = 16, .grf = 256 }},
    },
    .{
        .launch = .{ .name = "inkling2 dspark dsp_step_b", .symbol = "dsp_step_b", .image = "inkling2_dspark", .format = native, .threads = .{ 16, 1, 1 }, .sub_group = 16, .grf = 256 },
        .usage = .{.{ .threads = .{ 16, 1, 1 }, .sub_group = 16, .grf = 256 }},
    },
    .{
        .launch = .{ .name = "inkling2 upstream dspark dsp_mix", .symbol = "dsp_mix", .image = "contract_inkling2_dspark_upstream", .format = native, .threads = .{ 256, 1, 1 }, .slm = 64, .sub_group = 16, .grf = 256 },
        .usage = .{.{ .threads = .{ 256, 1, 1 }, .slm = 64, .sub_group = 16, .grf = 256 }},
    },
    .{
        .launch = .{ .name = "inkling2 upstream dspark dsp_addnorm", .symbol = "dsp_addnorm", .image = "contract_inkling2_dspark_upstream", .format = native, .threads = .{ 256, 1, 1 }, .slm = 64, .sub_group = 16, .grf = 256 },
        .usage = .{.{ .threads = .{ 256, 1, 1 }, .slm = 64, .sub_group = 16, .grf = 256 }},
    },
    .{
        .launch = .{ .name = "inkling2 upstream dspark dsp_embed", .symbol = "dsp_embed", .image = "contract_inkling2_dspark_upstream", .format = native, .threads = .{ 256, 1, 1 }, .slm = 64, .sub_group = 16, .grf = 256 },
        .usage = .{.{ .threads = .{ 256, 1, 1 }, .slm = 64, .sub_group = 16, .grf = 256 }},
    },
    .{
        .launch = .{ .name = "inkling2 upstream dspark dsp_prep", .symbol = "dsp_prep", .image = "contract_inkling2_dspark_upstream", .format = native, .threads = .{ 64, 1, 1 }, .slm = 32, .sub_group = 16, .grf = 256 },
        .usage = .{.{ .threads = .{ 64, 1, 1 }, .slm = 32, .sub_group = 16, .grf = 256 }},
    },
    .{
        .launch = .{ .name = "inkling2 upstream dspark dsp_attn", .symbol = "dsp_attn", .image = "contract_inkling2_dspark_upstream", .format = native, .threads = .{ 128, 1, 1 }, .sub_group = 16, .grf = 256 },
        .usage = .{.{ .threads = .{ 128, 1, 1 }, .sub_group = 16, .grf = 256 }},
    },
    .{
        .launch = .{ .name = "inkling2 upstream dspark dsp_merge", .symbol = "dsp_merge", .image = "contract_inkling2_dspark_upstream", .format = native, .threads = .{ 128, 1, 1 }, .sub_group = 16, .grf = 256 },
        .usage = .{.{ .threads = .{ 128, 1, 1 }, .sub_group = 16, .grf = 256 }},
    },
    .{
        .launch = .{ .name = "inkling2 upstream dspark dsp_silu", .symbol = "dsp_silu", .image = "contract_inkling2_dspark_upstream", .format = native, .threads = .{ 256, 1, 1 }, .sub_group = 16, .grf = 256 },
        .usage = .{.{ .threads = .{ 256, 1, 1 }, .sub_group = 16, .grf = 256 }},
    },
    .{
        .launch = .{ .name = "inkling2 upstream dspark dsp_rnn_in", .symbol = "dsp_rnn_in", .image = "contract_inkling2_dspark_upstream", .format = native, .threads = .{ 256, 1, 1 }, .sub_group = 16, .grf = 256 },
        .usage = .{.{ .threads = .{ 256, 1, 1 }, .sub_group = 16, .grf = 256 }},
    },
    .{
        .launch = .{ .name = "inkling2 upstream dspark dsp_gates", .symbol = "dsp_gates", .image = "contract_inkling2_dspark_upstream", .format = native, .threads = .{ 256, 1, 1 }, .sub_group = 16, .grf = 256 },
        .usage = .{.{ .threads = .{ 256, 1, 1 }, .sub_group = 16, .grf = 256 }},
    },
    .{
        .launch = .{ .name = "inkling2 upstream dspark dsp_step_a", .symbol = "dsp_step_a", .image = "contract_inkling2_dspark_upstream", .format = native, .threads = .{ 256, 1, 1 }, .slm = 128, .sub_group = 16, .grf = 256 },
        .usage = .{.{ .threads = .{ 256, 1, 1 }, .slm = 128, .sub_group = 16, .grf = 256 }},
    },
    .{
        .launch = .{ .name = "inkling2 upstream dspark dsp_step_b", .symbol = "dsp_step_b", .image = "contract_inkling2_dspark_upstream", .format = native, .threads = .{ 16, 1, 1 }, .sub_group = 16, .grf = 256 },
        .usage = .{.{ .threads = .{ 16, 1, 1 }, .sub_group = 16, .grf = 256 }},
    },
    .{
        .launch = .{ .name = "inkling2 planted dspark dsp_mix, sum order", .symbol = "dsp_mix", .image = "contract_inkling2_dspark_c_sum", .format = native, .threads = .{ 256, 1, 1 }, .slm = 64, .sub_group = 16, .grf = 256 },
        .usage = .{.{ .threads = .{ 256, 1, 1 }, .slm = 64, .sub_group = 16, .grf = 256 }},
    },
    .{
        .launch = .{ .name = "inkling2 planted dspark dsp_addnorm, sum order", .symbol = "dsp_addnorm", .image = "contract_inkling2_dspark_c_sum", .format = native, .threads = .{ 256, 1, 1 }, .slm = 64, .sub_group = 16, .grf = 256 },
        .usage = .{.{ .threads = .{ 256, 1, 1 }, .slm = 64, .sub_group = 16, .grf = 256 }},
    },
    .{
        .launch = .{ .name = "inkling2 planted dspark dsp_embed, sum order", .symbol = "dsp_embed", .image = "contract_inkling2_dspark_c_sum", .format = native, .threads = .{ 256, 1, 1 }, .slm = 64, .sub_group = 16, .grf = 256 },
        .usage = .{.{ .threads = .{ 256, 1, 1 }, .slm = 64, .sub_group = 16, .grf = 256 }},
    },
    .{
        .launch = .{ .name = "inkling2 planted dspark dsp_prep, sum order", .symbol = "dsp_prep", .image = "contract_inkling2_dspark_c_sum", .format = native, .threads = .{ 64, 1, 1 }, .slm = 32, .sub_group = 16, .grf = 256 },
        .usage = .{.{ .threads = .{ 64, 1, 1 }, .slm = 32, .sub_group = 16, .grf = 256 }},
    },
    .{
        .launch = .{ .name = "inkling2 planted dspark dsp_step_a, sum order", .symbol = "dsp_step_a", .image = "contract_inkling2_dspark_c_sum", .format = native, .threads = .{ 256, 1, 1 }, .slm = 128, .sub_group = 16, .grf = 256 },
        .usage = .{.{ .threads = .{ 256, 1, 1 }, .slm = 128, .sub_group = 16, .grf = 256 }},
    },
    .{
        .launch = .{ .name = "inkling2 planted dspark dsp_addnorm, residual rounding", .symbol = "dsp_addnorm", .image = "contract_inkling2_dspark_c_add", .format = native, .threads = .{ 256, 1, 1 }, .slm = 64, .sub_group = 16, .grf = 256 },
        .usage = .{.{ .threads = .{ 256, 1, 1 }, .slm = 64, .sub_group = 16, .grf = 256 }},
    },
    .{
        .launch = .{ .name = "inkling2 planted dspark dsp_silu, silu rounding", .symbol = "dsp_silu", .image = "contract_inkling2_dspark_c_silu", .format = native, .threads = .{ 256, 1, 1 }, .sub_group = 16, .grf = 256 },
        .usage = .{.{ .threads = .{ 256, 1, 1 }, .sub_group = 16, .grf = 256 }},
    },
    .{
        .launch = .{ .name = "inkling2 planted dspark dsp_gates, gate complement", .symbol = "dsp_gates", .image = "contract_inkling2_dspark_c_gate", .format = native, .threads = .{ 256, 1, 1 }, .sub_group = 16, .grf = 256 },
        .usage = .{.{ .threads = .{ 256, 1, 1 }, .sub_group = 16, .grf = 256 }},
    },
    .{
        .launch = .{ .name = "inkling2 planted dspark dsp_step_a, tie to the highest id", .symbol = "dsp_step_a", .image = "contract_inkling2_dspark_c_tie", .format = native, .threads = .{ 256, 1, 1 }, .slm = 128, .sub_group = 16, .grf = 256 },
        .usage = .{.{ .threads = .{ 256, 1, 1 }, .slm = 128, .sub_group = 16, .grf = 256 }},
    },
    .{
        .launch = .{ .name = "inkling2 planted dspark dsp_step_b, tie to the highest id", .symbol = "dsp_step_b", .image = "contract_inkling2_dspark_c_tie", .format = native, .threads = .{ 16, 1, 1 }, .sub_group = 16, .grf = 256 },
        .usage = .{.{ .threads = .{ 16, 1, 1 }, .sub_group = 16, .grf = 256 }},
    },
    .{
        .launch = .{ .name = "inkling2 planted dspark dsp_merge, merge order", .symbol = "dsp_merge", .image = "contract_inkling2_dspark_c_merge", .format = native, .threads = .{ 128, 1, 1 }, .sub_group = 16, .grf = 256 },
        .usage = .{.{ .threads = .{ 128, 1, 1 }, .sub_group = 16, .grf = 256 }},
    },
    .{
        .launch = .{ .name = "inkling2 planted dspark dsp_prep, math swapped", .symbol = "dsp_prep", .image = "contract_inkling2_dspark_c_math", .format = native, .threads = .{ 64, 1, 1 }, .slm = 32, .sub_group = 16, .grf = 256 },
        .usage = .{.{ .threads = .{ 64, 1, 1 }, .slm = 32, .sub_group = 16, .grf = 256 }},
    },
    .{
        .launch = .{ .name = "inkling2 planted dspark dsp_mix, math swapped", .symbol = "dsp_mix", .image = "contract_inkling2_dspark_c_math", .format = native, .threads = .{ 256, 1, 1 }, .slm = 64, .sub_group = 16, .grf = 256 },
        .usage = .{.{ .threads = .{ 256, 1, 1 }, .slm = 64, .sub_group = 16, .grf = 256 }},
    },
    .{
        .launch = .{ .name = "inkling2 planted dspark dsp_addnorm, math swapped", .symbol = "dsp_addnorm", .image = "contract_inkling2_dspark_c_math", .format = native, .threads = .{ 256, 1, 1 }, .slm = 64, .sub_group = 16, .grf = 256 },
        .usage = .{.{ .threads = .{ 256, 1, 1 }, .slm = 64, .sub_group = 16, .grf = 256 }},
    },
    .{
        .launch = .{ .name = "inkling2 planted dspark dsp_embed, math swapped", .symbol = "dsp_embed", .image = "contract_inkling2_dspark_c_math", .format = native, .threads = .{ 256, 1, 1 }, .slm = 64, .sub_group = 16, .grf = 256 },
        .usage = .{.{ .threads = .{ 256, 1, 1 }, .slm = 64, .sub_group = 16, .grf = 256 }},
    },
    .{
        .launch = .{ .name = "inkling2 planted dspark dsp_silu, math swapped", .symbol = "dsp_silu", .image = "contract_inkling2_dspark_c_math", .format = native, .threads = .{ 256, 1, 1 }, .sub_group = 16, .grf = 256 },
        .usage = .{.{ .threads = .{ 256, 1, 1 }, .sub_group = 16, .grf = 256 }},
    },
    .{
        .launch = .{ .name = "inkling2 planted dspark dsp_gates, math swapped", .symbol = "dsp_gates", .image = "contract_inkling2_dspark_c_math", .format = native, .threads = .{ 256, 1, 1 }, .sub_group = 16, .grf = 256 },
        .usage = .{.{ .threads = .{ 256, 1, 1 }, .sub_group = 16, .grf = 256 }},
    },
    .{
        .launch = .{ .name = "inkling2 planted dspark dsp_step_a, math swapped", .symbol = "dsp_step_a", .image = "contract_inkling2_dspark_c_math", .format = native, .threads = .{ 256, 1, 1 }, .slm = 128, .sub_group = 16, .grf = 256 },
        .usage = .{.{ .threads = .{ 256, 1, 1 }, .slm = 128, .sub_group = 16, .grf = 256 }},
    },
    .{
        .launch = .{ .name = "inkling2 planted dspark dsp_step_b, math swapped", .symbol = "dsp_step_b", .image = "contract_inkling2_dspark_c_math", .format = native, .threads = .{ 16, 1, 1 }, .sub_group = 16, .grf = 256 },
        .usage = .{.{ .threads = .{ 16, 1, 1 }, .sub_group = 16, .grf = 256 }},
    },
    .{
        .launch = .{ .name = "inkling2 planted dspark dsp_attn, math swapped", .symbol = "dsp_attn", .image = "contract_inkling2_dspark_c_math", .format = native, .threads = .{ 128, 1, 1 }, .sub_group = 16, .grf = 256 },
        .usage = .{.{ .threads = .{ 128, 1, 1 }, .sub_group = 16, .grf = 256 }},
    },
    .{
        .launch = .{ .name = "inkling2 planted dspark dsp_merge, math swapped", .symbol = "dsp_merge", .image = "contract_inkling2_dspark_c_math", .format = native, .threads = .{ 128, 1, 1 }, .sub_group = 16, .grf = 256 },
        .usage = .{.{ .threads = .{ 128, 1, 1 }, .sub_group = 16, .grf = 256 }},
    },
    .{
        .launch = .{ .name = "contract probe exp in the DSpark module", .symbol = "probe_exp", .image = "contract_probe_dspark", .format = native, .threads = .{ 16, 1, 1 }, .sub_group = 16, .grf = 256 },
        .usage = .{.{ .threads = .{ 16, 1, 1 }, .sub_group = 16, .grf = 256 }},
    },
    .{
        .launch = .{ .name = "contract probe exp2 in the DSpark module", .symbol = "probe_exp2", .image = "contract_probe_dspark", .format = native, .threads = .{ 16, 1, 1 }, .sub_group = 16, .grf = 256 },
        .usage = .{.{ .threads = .{ 16, 1, 1 }, .sub_group = 16, .grf = 256 }},
    },
    .{
        .launch = .{ .name = "contract probe cos in the DSpark module", .symbol = "probe_cos", .image = "contract_probe_dspark", .format = native, .threads = .{ 16, 1, 1 }, .sub_group = 16, .grf = 256 },
        .usage = .{.{ .threads = .{ 16, 1, 1 }, .sub_group = 16, .grf = 256 }},
    },
    .{
        .launch = .{ .name = "contract probe sin in the DSpark module", .symbol = "probe_sin", .image = "contract_probe_dspark", .format = native, .threads = .{ 16, 1, 1 }, .sub_group = 16, .grf = 256 },
        .usage = .{.{ .threads = .{ 16, 1, 1 }, .sub_group = 16, .grf = 256 }},
    },
    .{
        .launch = .{ .name = "contract probe rsqrt in the DSpark module", .symbol = "probe_rsqrt", .image = "contract_probe_dspark", .format = native, .threads = .{ 16, 1, 1 }, .sub_group = 16, .grf = 256 },
        .usage = .{.{ .threads = .{ 16, 1, 1 }, .sub_group = 16, .grf = 256 }},
    },
    .{
        .launch = .{ .name = "contract probe tanh in the DSpark module", .symbol = "probe_tanh", .image = "contract_probe_dspark", .format = native, .threads = .{ 16, 1, 1 }, .sub_group = 16, .grf = 256 },
        .usage = .{.{ .threads = .{ 16, 1, 1 }, .sub_group = 16, .grf = 256 }},
    },
};
