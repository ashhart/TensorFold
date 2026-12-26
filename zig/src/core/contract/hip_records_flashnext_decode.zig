//! Gate 5's records of the Flash Next batched decode/verify QSA, GDN, PLE, and MoE fusion kernels.
const Record = @import("hip_records.zig").Record;

pub const records = [_]Record{
    .{
        .launch = .{ .name = "decode tf_conv_split_ring", .symbol = "tf_conv_split_ring", .image = "decode", .threads = 128 },
        .usage = .{
            .{ .vgprs = 91, .sgprs = 56, .lds = 516, .private = 0, .bound = 128, .wave = 32 },
            .{ .vgprs = 91, .sgprs = 58, .lds = 516, .private = 0, .bound = 128, .wave = 32 },
            .{ .vgprs = 91, .sgprs = 56, .lds = 516, .private = 0, .bound = 128, .wave = 32 },
            .{ .vgprs = 91, .sgprs = 60, .lds = 516, .private = 0, .bound = 128, .wave = 32 },
        },
    },
    .{
        .launch = .{ .name = "decode tf_conv_flush_ring", .symbol = "tf_conv_flush_ring", .image = "decode", .threads = 128 },
        .usage = .{
            .{ .vgprs = 13, .sgprs = 22, .lds = 0, .private = 0, .bound = 128, .wave = 32 },
            .{ .vgprs = 13, .sgprs = 26, .lds = 0, .private = 0, .bound = 128, .wave = 32 },
            .{ .vgprs = 13, .sgprs = 22, .lds = 0, .private = 0, .bound = 128, .wave = 32 },
            .{ .vgprs = 13, .sgprs = 21, .lds = 0, .private = 0, .bound = 128, .wave = 32 },
        },
    },
    .{
        .launch = .{ .name = "decode tf_moe_select_route", .symbol = "tf_moe_select_route", .image = "decode", .threads = 512 },
        .usage = .{
            .{ .vgprs = 35, .sgprs = 47, .lds = 21716, .private = 0, .bound = 512, .wave = 32 },
            .{ .vgprs = 28, .sgprs = 49, .lds = 21716, .private = 0, .bound = 512, .wave = 32 },
            .{ .vgprs = 28, .sgprs = 49, .lds = 21716, .private = 0, .bound = 512, .wave = 32 },
            .{ .vgprs = 28, .sgprs = 49, .lds = 21716, .private = 0, .bound = 512, .wave = 32 },
        },
    },
    .{
        .launch = .{ .name = "DeltaNet tf_gdn_plan1_128", .symbol = "tf_gdn_plan1_128", .image = "gated_delta", .threads = 256 },
        .usage = .{
            .{ .vgprs = 26, .sgprs = 26, .lds = 0, .private = 0, .bound = 256, .wave = 32 },
            .{ .vgprs = 26, .sgprs = 26, .lds = 0, .private = 0, .bound = 256, .wave = 32 },
            .{ .vgprs = 26, .sgprs = 26, .lds = 0, .private = 0, .bound = 256, .wave = 32 },
            .{ .vgprs = 26, .sgprs = 24, .lds = 0, .private = 0, .bound = 256, .wave = 32 },
        },
    },
    .{
        .launch = .{ .name = "DeltaNet tf_gdn_conv_plan1_128", .symbol = "tf_gdn_conv_plan1_128", .image = "gated_delta", .threads = 256 },
        .usage = .{
            .{ .vgprs = 45, .sgprs = 62, .lds = 2228, .private = 0, .bound = 256, .wave = 32 },
            .{ .vgprs = 47, .sgprs = 62, .lds = 2228, .private = 0, .bound = 256, .wave = 32 },
            .{ .vgprs = 45, .sgprs = 62, .lds = 2228, .private = 0, .bound = 256, .wave = 32 },
            .{ .vgprs = 45, .sgprs = 61, .lds = 2228, .private = 0, .bound = 256, .wave = 32 },
        },
    },
    .{
        .launch = .{ .name = "DeltaNet tf_gdn_conv_plan1_128_b1", .symbol = "tf_gdn_conv_plan1_128_b1", .image = "gated_delta", .threads = 256 },
        .usage = .{
            .{ .vgprs = 55, .sgprs = 70, .lds = 2612, .private = 0, .bound = 256, .wave = 32 },
            .{ .vgprs = 55, .sgprs = 70, .lds = 2612, .private = 0, .bound = 256, .wave = 32 },
            .{ .vgprs = 55, .sgprs = 70, .lds = 2612, .private = 0, .bound = 256, .wave = 32 },
            .{ .vgprs = 55, .sgprs = 69, .lds = 2612, .private = 0, .bound = 256, .wave = 32 },
        },
    },
    .{
        .launch = .{ .name = "DeltaNet tf_gdn_anchor_128", .symbol = "tf_gdn_anchor_128", .image = "gated_delta", .threads = 256 },
        .usage = .{
            .{ .vgprs = 38, .sgprs = 51, .lds = 17024, .private = 0, .bound = 256, .wave = 32 },
            .{ .vgprs = 38, .sgprs = 51, .lds = 17024, .private = 0, .bound = 256, .wave = 32 },
            .{ .vgprs = 38, .sgprs = 51, .lds = 17024, .private = 0, .bound = 256, .wave = 32 },
            .{ .vgprs = 38, .sgprs = 48, .lds = 17024, .private = 0, .bound = 256, .wave = 32 },
        },
    },
    .{
        .launch = .{ .name = "DeltaNet tf_gdn_anchor_flush_128", .symbol = "tf_gdn_anchor_flush_128", .image = "gated_delta", .threads = 256 },
        .usage = .{
            .{ .vgprs = 34, .sgprs = 27, .lds = 8832, .private = 0, .bound = 256, .wave = 32 },
            .{ .vgprs = 34, .sgprs = 27, .lds = 8832, .private = 0, .bound = 256, .wave = 32 },
            .{ .vgprs = 34, .sgprs = 27, .lds = 8832, .private = 0, .bound = 256, .wave = 32 },
            .{ .vgprs = 34, .sgprs = 27, .lds = 8832, .private = 0, .bound = 256, .wave = 32 },
        },
    },
    .{
        .launch = .{ .name = "DeltaNet tf_gdn_conv_anchor_128", .symbol = "tf_gdn_conv_anchor_128", .image = "gated_delta", .threads = 256 },
        .usage = .{
            .{ .vgprs = 80, .sgprs = 107, .lds = 19088, .private = 0, .bound = 256, .wave = 32 },
            .{ .vgprs = 72, .sgprs = 102, .lds = 19088, .private = 0, .bound = 256, .wave = 32 },
            .{ .vgprs = 72, .sgprs = 102, .lds = 19088, .private = 0, .bound = 256, .wave = 32 },
            .{ .vgprs = 72, .sgprs = 97, .lds = 19088, .private = 0, .bound = 256, .wave = 32 },
        },
    },
    .{
        .launch = .{ .name = "DeltaNet tf_gdn_conv_anchor_128_m8", .symbol = "tf_gdn_conv_anchor_128_m8", .image = "gated_delta", .threads = 256 },
        .usage = .{
            .{ .vgprs = 80, .sgprs = 107, .lds = 10640, .private = 0, .bound = 256, .wave = 32 },
            .{ .vgprs = 72, .sgprs = 102, .lds = 10640, .private = 0, .bound = 256, .wave = 32 },
            .{ .vgprs = 72, .sgprs = 102, .lds = 10640, .private = 0, .bound = 256, .wave = 32 },
            .{ .vgprs = 72, .sgprs = 97, .lds = 10640, .private = 0, .bound = 256, .wave = 32 },
        },
    },
    .{
        .launch = .{ .name = "flashnext tf_fn_idx_scores_bf16_128_h4", .symbol = "tf_fn_idx_scores_bf16_128_h4", .image = "flashnext", .threads = 64 },
        .usage = .{
            .{ .vgprs = 43, .sgprs = 20, .lds = 0, .private = 0, .bound = 64, .wave = 32 },
            .{ .vgprs = 43, .sgprs = 18, .lds = 0, .private = 0, .bound = 64, .wave = 32 },
            .{ .vgprs = 43, .sgprs = 18, .lds = 0, .private = 0, .bound = 64, .wave = 32 },
            .{ .vgprs = 43, .sgprs = 16, .lds = 0, .private = 0, .bound = 64, .wave = 32 },
        },
    },
    .{
        .launch = .{ .name = "flashnext tf_fn_idx_select_1wg", .symbol = "tf_fn_idx_select_1wg", .image = "flashnext", .threads = 512 },
        .usage = .{
            .{ .vgprs = 27, .sgprs = 59, .lds = 26712, .private = 0, .bound = 512, .wave = 32 },
            .{ .vgprs = 27, .sgprs = 59, .lds = 26712, .private = 0, .bound = 512, .wave = 32 },
            .{ .vgprs = 27, .sgprs = 59, .lds = 26712, .private = 0, .bound = 512, .wave = 32 },
            .{ .vgprs = 27, .sgprs = 55, .lds = 26712, .private = 0, .bound = 512, .wave = 32 },
        },
    },
    .{
        .launch = .{ .name = "flashnext tf_fn_idx_sel_k1_hist", .symbol = "tf_fn_idx_sel_k1_hist", .image = "flashnext", .threads = 256 },
        .usage = .{
            .{ .vgprs = 18, .sgprs = 18, .lds = 8192, .private = 0, .bound = 256, .wave = 32 },
            .{ .vgprs = 18, .sgprs = 18, .lds = 8192, .private = 0, .bound = 256, .wave = 32 },
            .{ .vgprs = 18, .sgprs = 18, .lds = 8192, .private = 0, .bound = 256, .wave = 32 },
            .{ .vgprs = 18, .sgprs = 19, .lds = 8192, .private = 0, .bound = 256, .wave = 32 },
        },
    },
    .{
        .launch = .{ .name = "flashnext tf_fn_idx_sel_k2_gather", .symbol = "tf_fn_idx_sel_k2_gather", .image = "flashnext", .threads = 256 },
        .usage = .{
            .{ .vgprs = 24, .sgprs = 26, .lds = 6200, .private = 0, .bound = 256, .wave = 32 },
            .{ .vgprs = 24, .sgprs = 26, .lds = 6200, .private = 0, .bound = 256, .wave = 32 },
            .{ .vgprs = 24, .sgprs = 26, .lds = 6200, .private = 0, .bound = 256, .wave = 32 },
            .{ .vgprs = 24, .sgprs = 21, .lds = 6200, .private = 0, .bound = 256, .wave = 32 },
        },
    },
    .{
        .launch = .{ .name = "flashnext tf_fn_idx_sel_k3_finish", .symbol = "tf_fn_idx_sel_k3_finish", .image = "flashnext", .threads = 512 },
        .usage = .{
            .{ .vgprs = 24, .sgprs = 58, .lds = 10320, .private = 0, .bound = 512, .wave = 32 },
            .{ .vgprs = 24, .sgprs = 58, .lds = 10320, .private = 0, .bound = 512, .wave = 32 },
            .{ .vgprs = 24, .sgprs = 58, .lds = 10320, .private = 0, .bound = 512, .wave = 32 },
            .{ .vgprs = 24, .sgprs = 52, .lds = 10320, .private = 0, .bound = 512, .wave = 32 },
        },
    },
    .{
        .launch = .{ .name = "flashnext tf_fn_sparse_prep_at", .symbol = "tf_fn_sparse_prep_at", .image = "flashnext", .threads = 32 },
        .usage = .{
            .{ .vgprs = 49, .sgprs = 72, .lds = 0, .private = 0, .bound = 32, .wave = 32 },
            .{ .vgprs = 54, .sgprs = 72, .lds = 0, .private = 0, .bound = 32, .wave = 32 },
            .{ .vgprs = 46, .sgprs = 73, .lds = 0, .private = 0, .bound = 32, .wave = 32 },
            .{ .vgprs = 46, .sgprs = 73, .lds = 0, .private = 0, .bound = 32, .wave = 32 },
        },
    },
    .{
        .launch = .{ .name = "flashnext tf_fn_sparse_vreg1_gate_f16", .symbol = "tf_fn_sparse_vreg1_gate_f16", .image = "flashnext", .threads = 256 },
        .usage = .{
            .{ .vgprs = 0, .served = false },
            .{ .vgprs = 0, .served = false },
            .{ .vgprs = 0, .served = false },
            .{ .vgprs = 209, .sgprs = 56, .lds = 33284, .private = 0, .bound = 256, .wave = 32 },
        },
    },
    .{
        .launch = .{ .name = "flashnext tf_fn_sparse_vreg1_gate_bf16", .symbol = "tf_fn_sparse_vreg1_gate_bf16", .image = "flashnext", .threads = 256 },
        .usage = .{
            .{ .vgprs = 0, .served = false },
            .{ .vgprs = 0, .served = false },
            .{ .vgprs = 0, .served = false },
            .{ .vgprs = 201, .sgprs = 56, .lds = 33284, .private = 0, .bound = 256, .wave = 32 },
        },
    },
    .{
        .launch = .{ .name = "flashnext tf_fn_sparse_prep_batch", .symbol = "tf_fn_sparse_prep_batch", .image = "flashnext", .threads = 32 },
        .usage = .{
            .{ .vgprs = 44, .sgprs = 76, .lds = 0, .private = 0, .bound = 32, .wave = 32 },
            .{ .vgprs = 44, .sgprs = 76, .lds = 0, .private = 0, .bound = 32, .wave = 32 },
            .{ .vgprs = 43, .sgprs = 76, .lds = 0, .private = 0, .bound = 32, .wave = 32 },
            .{ .vgprs = 42, .sgprs = 78, .lds = 0, .private = 0, .bound = 32, .wave = 32 },
        },
    },
    .{
        .launch = .{ .name = "flashnext tf_fn_idx_scores_batch_bf16_128_h4", .symbol = "tf_fn_idx_scores_batch_bf16_128_h4", .image = "flashnext", .threads = 64 },
        .usage = .{
            .{ .vgprs = 43, .sgprs = 20, .lds = 0, .private = 0, .bound = 64, .wave = 32 },
            .{ .vgprs = 43, .sgprs = 18, .lds = 0, .private = 0, .bound = 64, .wave = 32 },
            .{ .vgprs = 43, .sgprs = 18, .lds = 0, .private = 0, .bound = 64, .wave = 32 },
            .{ .vgprs = 43, .sgprs = 16, .lds = 0, .private = 0, .bound = 64, .wave = 32 },
        },
    },
    .{
        .launch = .{ .name = "flashnext tf_fn_sparse_vreg1_gate_batch_f16", .symbol = "tf_fn_sparse_vreg1_gate_batch_f16", .image = "flashnext", .threads = 256 },
        .usage = .{
            .{ .vgprs = 0, .served = false },
            .{ .vgprs = 0, .served = false },
            .{ .vgprs = 0, .served = false },
            .{ .vgprs = 209, .sgprs = 55, .lds = 33284, .private = 0, .bound = 256, .wave = 32 },
        },
    },
    .{
        .launch = .{ .name = "flashnext tf_fn_sparse_vreg1_gate_batch_bf16", .symbol = "tf_fn_sparse_vreg1_gate_batch_bf16", .image = "flashnext", .threads = 256 },
        .usage = .{
            .{ .vgprs = 0, .served = false },
            .{ .vgprs = 0, .served = false },
            .{ .vgprs = 0, .served = false },
            .{ .vgprs = 201, .sgprs = 55, .lds = 33284, .private = 0, .bound = 256, .wave = 32 },
        },
    },
    .{
        .launch = .{ .name = "flashnext tf_fn_sparse_prep_idx_sel_bf16", .symbol = "tf_fn_sparse_prep_idx_sel_bf16", .image = "flashnext", .threads = 256 },
        .usage = .{
            .{ .vgprs = 59, .sgprs = 65, .lds = 12348, .private = 0, .bound = 256, .wave = 32 },
            .{ .vgprs = 67, .sgprs = 65, .lds = 12348, .private = 0, .bound = 256, .wave = 32 },
            .{ .vgprs = 58, .sgprs = 65, .lds = 12348, .private = 0, .bound = 256, .wave = 32 },
            .{ .vgprs = 58, .sgprs = 61, .lds = 12348, .private = 0, .bound = 256, .wave = 32 },
        },
    },
    .{
        .launch = .{ .name = "flashnext tf_fn_ple_shift", .symbol = "tf_fn_ple_shift", .image = "flashnext", .threads = 256 },
        .usage = .{
            .{ .vgprs = 23, .sgprs = 20, .lds = 0, .private = 0, .bound = 256, .wave = 32 },
            .{ .vgprs = 23, .sgprs = 22, .lds = 0, .private = 0, .bound = 256, .wave = 32 },
            .{ .vgprs = 23, .sgprs = 20, .lds = 0, .private = 0, .bound = 256, .wave = 32 },
            .{ .vgprs = 23, .sgprs = 20, .lds = 0, .private = 0, .bound = 256, .wave = 32 },
        },
    },
    .{
        .launch = .{ .name = "flashnext tf_fn_ple_conv_batch_bf16", .symbol = "tf_fn_ple_conv_batch_bf16", .image = "flashnext", .threads = 256 },
        .usage = .{
            .{ .vgprs = 57, .sgprs = 28, .lds = 0, .private = 0, .bound = 256, .wave = 32 },
            .{ .vgprs = 57, .sgprs = 26, .lds = 0, .private = 0, .bound = 256, .wave = 32 },
            .{ .vgprs = 57, .sgprs = 26, .lds = 0, .private = 0, .bound = 256, .wave = 32 },
            .{ .vgprs = 57, .sgprs = 26, .lds = 0, .private = 0, .bound = 256, .wave = 32 },
        },
    },
    .{
        .launch = .{ .name = "flashnext tf_fn_ple_conv_anchor_batch_bf16", .symbol = "tf_fn_ple_conv_anchor_batch_bf16", .image = "flashnext", .threads = 256 },
        .usage = .{
            .{ .vgprs = 62, .sgprs = 34, .lds = 0, .private = 0, .bound = 256, .wave = 32 },
            .{ .vgprs = 62, .sgprs = 32, .lds = 0, .private = 0, .bound = 256, .wave = 32 },
            .{ .vgprs = 62, .sgprs = 34, .lds = 0, .private = 0, .bound = 256, .wave = 32 },
            .{ .vgprs = 62, .sgprs = 33, .lds = 0, .private = 0, .bound = 256, .wave = 32 },
        },
    },
    .{
        .launch = .{ .name = "flashnext tf_fn_sparse_lanes8_batch_bf16", .symbol = "tf_fn_sparse_lanes8_batch_bf16", .image = "flashnext", .threads = 64 },
        .usage = .{
            .{ .vgprs = 152, .sgprs = 56, .lds = 5728, .private = 0, .bound = 64, .wave = 32 },
            .{ .vgprs = 152, .sgprs = 56, .lds = 5728, .private = 0, .bound = 64, .wave = 32 },
            .{ .vgprs = 152, .sgprs = 56, .lds = 5728, .private = 0, .bound = 64, .wave = 32 },
            .{ .vgprs = 152, .sgprs = 57, .lds = 5728, .private = 0, .bound = 64, .wave = 32 },
        },
    },
};
