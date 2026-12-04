//! Inkling 2's XPU image tower launches: the product build, the probes' module and the planted builds.
const limits = @import("xpu_limits.zig");
const Record = @import("xpu_records.zig").Record;

const native = limits.Format.native;

pub const records = [_]Record{
    .{
        .launch = .{ .name = "inkling2 vision vit_pack", .symbol = "vit_pack", .image = "inkling2_vision", .format = native, .threads = .{ 256, 1, 1 }, .sub_group = 16, .grf = 256 },
        .usage = .{.{ .threads = .{ 256, 1, 1 }, .sub_group = 16, .grf = 256 }},
    },
    .{
        .launch = .{ .name = "inkling2 vision vit_gemm", .symbol = "vit_gemm", .image = "inkling2_vision", .format = native, .threads = .{ 16, 1, 1 }, .sub_group = 16, .grf = 256 },
        .usage = .{.{ .threads = .{ 16, 1, 1 }, .sub_group = 16, .grf = 256 }},
    },
    .{
        .launch = .{ .name = "inkling2 vision vit_embed", .symbol = "vit_embed", .image = "inkling2_vision", .format = native, .threads = .{ 256, 1, 1 }, .sub_group = 16, .grf = 256 },
        .usage = .{.{ .threads = .{ 256, 1, 1 }, .sub_group = 16, .grf = 256 }},
    },
    .{
        .launch = .{ .name = "inkling2 vision vit_ln", .symbol = "vit_ln", .image = "inkling2_vision", .format = native, .threads = .{ 256, 1, 1 }, .slm = 1024, .sub_group = 16, .grf = 256 },
        .usage = .{.{ .threads = .{ 256, 1, 1 }, .slm = 1024, .sub_group = 16, .grf = 256 }},
    },
    .{
        .launch = .{ .name = "inkling2 vision vit_qkv", .symbol = "vit_qkv", .image = "inkling2_vision", .format = native, .threads = .{ 256, 1, 1 }, .sub_group = 16, .grf = 256 },
        .usage = .{.{ .threads = .{ 256, 1, 1 }, .sub_group = 16, .grf = 256 }},
    },
    .{
        .launch = .{ .name = "inkling2 vision vit_score", .symbol = "vit_score", .image = "inkling2_vision", .format = native, .threads = .{ 256, 1, 1 }, .sub_group = 16, .grf = 256 },
        .usage = .{.{ .threads = .{ 256, 1, 1 }, .sub_group = 16, .grf = 256 }},
    },
    .{
        .launch = .{ .name = "inkling2 vision vit_softmax", .symbol = "vit_softmax", .image = "inkling2_vision", .format = native, .threads = .{ 256, 1, 1 }, .slm = 1024, .sub_group = 16, .grf = 256 },
        .usage = .{.{ .threads = .{ 256, 1, 1 }, .slm = 1024, .sub_group = 16, .grf = 256 }},
    },
    .{
        .launch = .{ .name = "inkling2 vision vit_pv", .symbol = "vit_pv", .image = "inkling2_vision", .format = native, .threads = .{ 256, 1, 1 }, .sub_group = 16, .grf = 256 },
        .usage = .{.{ .threads = .{ 256, 1, 1 }, .sub_group = 16, .grf = 256 }},
    },
    .{
        .launch = .{ .name = "inkling2 vision vit_bias_gelu", .symbol = "vit_bias_gelu", .image = "inkling2_vision", .format = native, .threads = .{ 256, 1, 1 }, .sub_group = 16, .grf = 256 },
        .usage = .{.{ .threads = .{ 256, 1, 1 }, .sub_group = 16, .grf = 256 }},
    },
    .{
        .launch = .{ .name = "inkling2 vision vit_gelu_rows", .symbol = "vit_gelu_rows", .image = "inkling2_vision", .format = native, .threads = .{ 256, 1, 1 }, .sub_group = 16, .grf = 256 },
        .usage = .{.{ .threads = .{ 256, 1, 1 }, .sub_group = 16, .grf = 256 }},
    },
    .{
        .launch = .{ .name = "inkling2 vision vit_residual", .symbol = "vit_residual", .image = "inkling2_vision", .format = native, .threads = .{ 256, 1, 1 }, .sub_group = 16, .grf = 256 },
        .usage = .{.{ .threads = .{ 256, 1, 1 }, .sub_group = 16, .grf = 256 }},
    },
    .{
        .launch = .{ .name = "inkling2 planted vision vit_pack, kblock", .symbol = "vit_pack", .image = "contract_inkling2_vision_c_kblock", .format = native, .threads = .{ 256, 1, 1 }, .sub_group = 16, .grf = 256 },
        .usage = .{.{ .threads = .{ 256, 1, 1 }, .sub_group = 16, .grf = 256 }},
    },
    .{
        .launch = .{ .name = "inkling2 planted vision vit_gemm, kblock", .symbol = "vit_gemm", .image = "contract_inkling2_vision_c_kblock", .format = native, .threads = .{ 16, 1, 1 }, .sub_group = 16, .grf = 256 },
        .usage = .{.{ .threads = .{ 16, 1, 1 }, .sub_group = 16, .grf = 256 }},
    },
    .{
        .launch = .{ .name = "inkling2 planted vision vit_embed, kblock", .symbol = "vit_embed", .image = "contract_inkling2_vision_c_kblock", .format = native, .threads = .{ 256, 1, 1 }, .sub_group = 16, .grf = 256 },
        .usage = .{.{ .threads = .{ 256, 1, 1 }, .sub_group = 16, .grf = 256 }},
    },
    .{
        .launch = .{ .name = "inkling2 planted vision vit_ln, kblock", .symbol = "vit_ln", .image = "contract_inkling2_vision_c_kblock", .format = native, .threads = .{ 256, 1, 1 }, .slm = 1024, .sub_group = 16, .grf = 256 },
        .usage = .{.{ .threads = .{ 256, 1, 1 }, .slm = 1024, .sub_group = 16, .grf = 256 }},
    },
    .{
        .launch = .{ .name = "inkling2 planted vision vit_qkv, kblock", .symbol = "vit_qkv", .image = "contract_inkling2_vision_c_kblock", .format = native, .threads = .{ 256, 1, 1 }, .sub_group = 16, .grf = 256 },
        .usage = .{.{ .threads = .{ 256, 1, 1 }, .sub_group = 16, .grf = 256 }},
    },
    .{
        .launch = .{ .name = "inkling2 planted vision vit_score, kblock", .symbol = "vit_score", .image = "contract_inkling2_vision_c_kblock", .format = native, .threads = .{ 256, 1, 1 }, .sub_group = 16, .grf = 256 },
        .usage = .{.{ .threads = .{ 256, 1, 1 }, .sub_group = 16, .grf = 256 }},
    },
    .{
        .launch = .{ .name = "inkling2 planted vision vit_softmax, kblock", .symbol = "vit_softmax", .image = "contract_inkling2_vision_c_kblock", .format = native, .threads = .{ 256, 1, 1 }, .slm = 1024, .sub_group = 16, .grf = 256 },
        .usage = .{.{ .threads = .{ 256, 1, 1 }, .slm = 1024, .sub_group = 16, .grf = 256 }},
    },
    .{
        .launch = .{ .name = "inkling2 planted vision vit_pv, kblock", .symbol = "vit_pv", .image = "contract_inkling2_vision_c_kblock", .format = native, .threads = .{ 256, 1, 1 }, .sub_group = 16, .grf = 256 },
        .usage = .{.{ .threads = .{ 256, 1, 1 }, .sub_group = 16, .grf = 256 }},
    },
    .{
        .launch = .{ .name = "inkling2 planted vision vit_bias_gelu, kblock", .symbol = "vit_bias_gelu", .image = "contract_inkling2_vision_c_kblock", .format = native, .threads = .{ 256, 1, 1 }, .sub_group = 16, .grf = 256 },
        .usage = .{.{ .threads = .{ 256, 1, 1 }, .sub_group = 16, .grf = 256 }},
    },
    .{
        .launch = .{ .name = "inkling2 planted vision vit_gelu_rows, kblock", .symbol = "vit_gelu_rows", .image = "contract_inkling2_vision_c_kblock", .format = native, .threads = .{ 256, 1, 1 }, .sub_group = 16, .grf = 256 },
        .usage = .{.{ .threads = .{ 256, 1, 1 }, .sub_group = 16, .grf = 256 }},
    },
    .{
        .launch = .{ .name = "inkling2 planted vision vit_residual, kblock", .symbol = "vit_residual", .image = "contract_inkling2_vision_c_kblock", .format = native, .threads = .{ 256, 1, 1 }, .sub_group = 16, .grf = 256 },
        .usage = .{.{ .threads = .{ 256, 1, 1 }, .sub_group = 16, .grf = 256 }},
    },
    .{
        .launch = .{ .name = "inkling2 planted vision vit_pack, round", .symbol = "vit_pack", .image = "contract_inkling2_vision_c_round", .format = native, .threads = .{ 256, 1, 1 }, .sub_group = 16, .grf = 256 },
        .usage = .{.{ .threads = .{ 256, 1, 1 }, .sub_group = 16, .grf = 256 }},
    },
    .{
        .launch = .{ .name = "inkling2 planted vision vit_gemm, round", .symbol = "vit_gemm", .image = "contract_inkling2_vision_c_round", .format = native, .threads = .{ 16, 1, 1 }, .sub_group = 16, .grf = 256 },
        .usage = .{.{ .threads = .{ 16, 1, 1 }, .sub_group = 16, .grf = 256 }},
    },
    .{
        .launch = .{ .name = "inkling2 planted vision vit_embed, round", .symbol = "vit_embed", .image = "contract_inkling2_vision_c_round", .format = native, .threads = .{ 256, 1, 1 }, .sub_group = 16, .grf = 256 },
        .usage = .{.{ .threads = .{ 256, 1, 1 }, .sub_group = 16, .grf = 256 }},
    },
    .{
        .launch = .{ .name = "inkling2 planted vision vit_ln, round", .symbol = "vit_ln", .image = "contract_inkling2_vision_c_round", .format = native, .threads = .{ 256, 1, 1 }, .slm = 1024, .sub_group = 16, .grf = 256 },
        .usage = .{.{ .threads = .{ 256, 1, 1 }, .slm = 1024, .sub_group = 16, .grf = 256 }},
    },
    .{
        .launch = .{ .name = "inkling2 planted vision vit_qkv, round", .symbol = "vit_qkv", .image = "contract_inkling2_vision_c_round", .format = native, .threads = .{ 256, 1, 1 }, .sub_group = 16, .grf = 256 },
        .usage = .{.{ .threads = .{ 256, 1, 1 }, .sub_group = 16, .grf = 256 }},
    },
    .{
        .launch = .{ .name = "inkling2 planted vision vit_score, round", .symbol = "vit_score", .image = "contract_inkling2_vision_c_round", .format = native, .threads = .{ 256, 1, 1 }, .sub_group = 16, .grf = 256 },
        .usage = .{.{ .threads = .{ 256, 1, 1 }, .sub_group = 16, .grf = 256 }},
    },
    .{
        .launch = .{ .name = "inkling2 planted vision vit_softmax, round", .symbol = "vit_softmax", .image = "contract_inkling2_vision_c_round", .format = native, .threads = .{ 256, 1, 1 }, .slm = 1024, .sub_group = 16, .grf = 256 },
        .usage = .{.{ .threads = .{ 256, 1, 1 }, .slm = 1024, .sub_group = 16, .grf = 256 }},
    },
    .{
        .launch = .{ .name = "inkling2 planted vision vit_pv, round", .symbol = "vit_pv", .image = "contract_inkling2_vision_c_round", .format = native, .threads = .{ 256, 1, 1 }, .sub_group = 16, .grf = 256 },
        .usage = .{.{ .threads = .{ 256, 1, 1 }, .sub_group = 16, .grf = 256 }},
    },
    .{
        .launch = .{ .name = "inkling2 planted vision vit_bias_gelu, round", .symbol = "vit_bias_gelu", .image = "contract_inkling2_vision_c_round", .format = native, .threads = .{ 256, 1, 1 }, .sub_group = 16, .grf = 256 },
        .usage = .{.{ .threads = .{ 256, 1, 1 }, .sub_group = 16, .grf = 256 }},
    },
    .{
        .launch = .{ .name = "inkling2 planted vision vit_gelu_rows, round", .symbol = "vit_gelu_rows", .image = "contract_inkling2_vision_c_round", .format = native, .threads = .{ 256, 1, 1 }, .sub_group = 16, .grf = 256 },
        .usage = .{.{ .threads = .{ 256, 1, 1 }, .sub_group = 16, .grf = 256 }},
    },
    .{
        .launch = .{ .name = "inkling2 planted vision vit_residual, round", .symbol = "vit_residual", .image = "contract_inkling2_vision_c_round", .format = native, .threads = .{ 256, 1, 1 }, .sub_group = 16, .grf = 256 },
        .usage = .{.{ .threads = .{ 256, 1, 1 }, .sub_group = 16, .grf = 256 }},
    },
    .{
        .launch = .{ .name = "inkling2 planted vision vit_pack, sum", .symbol = "vit_pack", .image = "contract_inkling2_vision_c_sum", .format = native, .threads = .{ 256, 1, 1 }, .sub_group = 16, .grf = 256 },
        .usage = .{.{ .threads = .{ 256, 1, 1 }, .sub_group = 16, .grf = 256 }},
    },
    .{
        .launch = .{ .name = "inkling2 planted vision vit_gemm, sum", .symbol = "vit_gemm", .image = "contract_inkling2_vision_c_sum", .format = native, .threads = .{ 16, 1, 1 }, .sub_group = 16, .grf = 256 },
        .usage = .{.{ .threads = .{ 16, 1, 1 }, .sub_group = 16, .grf = 256 }},
    },
    .{
        .launch = .{ .name = "inkling2 planted vision vit_embed, sum", .symbol = "vit_embed", .image = "contract_inkling2_vision_c_sum", .format = native, .threads = .{ 256, 1, 1 }, .sub_group = 16, .grf = 256 },
        .usage = .{.{ .threads = .{ 256, 1, 1 }, .sub_group = 16, .grf = 256 }},
    },
    .{
        .launch = .{ .name = "inkling2 planted vision vit_ln, sum", .symbol = "vit_ln", .image = "contract_inkling2_vision_c_sum", .format = native, .threads = .{ 256, 1, 1 }, .slm = 1024, .sub_group = 16, .grf = 256 },
        .usage = .{.{ .threads = .{ 256, 1, 1 }, .slm = 1024, .sub_group = 16, .grf = 256 }},
    },
    .{
        .launch = .{ .name = "inkling2 planted vision vit_qkv, sum", .symbol = "vit_qkv", .image = "contract_inkling2_vision_c_sum", .format = native, .threads = .{ 256, 1, 1 }, .sub_group = 16, .grf = 256 },
        .usage = .{.{ .threads = .{ 256, 1, 1 }, .sub_group = 16, .grf = 256 }},
    },
    .{
        .launch = .{ .name = "inkling2 planted vision vit_score, sum", .symbol = "vit_score", .image = "contract_inkling2_vision_c_sum", .format = native, .threads = .{ 256, 1, 1 }, .sub_group = 16, .grf = 256 },
        .usage = .{.{ .threads = .{ 256, 1, 1 }, .sub_group = 16, .grf = 256 }},
    },
    .{
        .launch = .{ .name = "inkling2 planted vision vit_softmax, sum", .symbol = "vit_softmax", .image = "contract_inkling2_vision_c_sum", .format = native, .threads = .{ 256, 1, 1 }, .slm = 1024, .sub_group = 16, .grf = 256 },
        .usage = .{.{ .threads = .{ 256, 1, 1 }, .slm = 1024, .sub_group = 16, .grf = 256 }},
    },
    .{
        .launch = .{ .name = "inkling2 planted vision vit_pv, sum", .symbol = "vit_pv", .image = "contract_inkling2_vision_c_sum", .format = native, .threads = .{ 256, 1, 1 }, .sub_group = 16, .grf = 256 },
        .usage = .{.{ .threads = .{ 256, 1, 1 }, .sub_group = 16, .grf = 256 }},
    },
    .{
        .launch = .{ .name = "inkling2 planted vision vit_bias_gelu, sum", .symbol = "vit_bias_gelu", .image = "contract_inkling2_vision_c_sum", .format = native, .threads = .{ 256, 1, 1 }, .sub_group = 16, .grf = 256 },
        .usage = .{.{ .threads = .{ 256, 1, 1 }, .sub_group = 16, .grf = 256 }},
    },
    .{
        .launch = .{ .name = "inkling2 planted vision vit_gelu_rows, sum", .symbol = "vit_gelu_rows", .image = "contract_inkling2_vision_c_sum", .format = native, .threads = .{ 256, 1, 1 }, .sub_group = 16, .grf = 256 },
        .usage = .{.{ .threads = .{ 256, 1, 1 }, .sub_group = 16, .grf = 256 }},
    },
    .{
        .launch = .{ .name = "inkling2 planted vision vit_residual, sum", .symbol = "vit_residual", .image = "contract_inkling2_vision_c_sum", .format = native, .threads = .{ 256, 1, 1 }, .sub_group = 16, .grf = 256 },
        .usage = .{.{ .threads = .{ 256, 1, 1 }, .sub_group = 16, .grf = 256 }},
    },
    .{
        .launch = .{ .name = "inkling2 planted vision vit_pack, score", .symbol = "vit_pack", .image = "contract_inkling2_vision_c_score", .format = native, .threads = .{ 256, 1, 1 }, .sub_group = 16, .grf = 256 },
        .usage = .{.{ .threads = .{ 256, 1, 1 }, .sub_group = 16, .grf = 256 }},
    },
    .{
        .launch = .{ .name = "inkling2 planted vision vit_gemm, score", .symbol = "vit_gemm", .image = "contract_inkling2_vision_c_score", .format = native, .threads = .{ 16, 1, 1 }, .sub_group = 16, .grf = 256 },
        .usage = .{.{ .threads = .{ 16, 1, 1 }, .sub_group = 16, .grf = 256 }},
    },
    .{
        .launch = .{ .name = "inkling2 planted vision vit_embed, score", .symbol = "vit_embed", .image = "contract_inkling2_vision_c_score", .format = native, .threads = .{ 256, 1, 1 }, .sub_group = 16, .grf = 256 },
        .usage = .{.{ .threads = .{ 256, 1, 1 }, .sub_group = 16, .grf = 256 }},
    },
    .{
        .launch = .{ .name = "inkling2 planted vision vit_ln, score", .symbol = "vit_ln", .image = "contract_inkling2_vision_c_score", .format = native, .threads = .{ 256, 1, 1 }, .slm = 1024, .sub_group = 16, .grf = 256 },
        .usage = .{.{ .threads = .{ 256, 1, 1 }, .slm = 1024, .sub_group = 16, .grf = 256 }},
    },
    .{
        .launch = .{ .name = "inkling2 planted vision vit_qkv, score", .symbol = "vit_qkv", .image = "contract_inkling2_vision_c_score", .format = native, .threads = .{ 256, 1, 1 }, .sub_group = 16, .grf = 256 },
        .usage = .{.{ .threads = .{ 256, 1, 1 }, .sub_group = 16, .grf = 256 }},
    },
    .{
        .launch = .{ .name = "inkling2 planted vision vit_score, score", .symbol = "vit_score", .image = "contract_inkling2_vision_c_score", .format = native, .threads = .{ 256, 1, 1 }, .sub_group = 16, .grf = 256 },
        .usage = .{.{ .threads = .{ 256, 1, 1 }, .sub_group = 16, .grf = 256 }},
    },
    .{
        .launch = .{ .name = "inkling2 planted vision vit_softmax, score", .symbol = "vit_softmax", .image = "contract_inkling2_vision_c_score", .format = native, .threads = .{ 256, 1, 1 }, .slm = 1024, .sub_group = 16, .grf = 256 },
        .usage = .{.{ .threads = .{ 256, 1, 1 }, .slm = 1024, .sub_group = 16, .grf = 256 }},
    },
    .{
        .launch = .{ .name = "inkling2 planted vision vit_pv, score", .symbol = "vit_pv", .image = "contract_inkling2_vision_c_score", .format = native, .threads = .{ 256, 1, 1 }, .sub_group = 16, .grf = 256 },
        .usage = .{.{ .threads = .{ 256, 1, 1 }, .sub_group = 16, .grf = 256 }},
    },
    .{
        .launch = .{ .name = "inkling2 planted vision vit_bias_gelu, score", .symbol = "vit_bias_gelu", .image = "contract_inkling2_vision_c_score", .format = native, .threads = .{ 256, 1, 1 }, .sub_group = 16, .grf = 256 },
        .usage = .{.{ .threads = .{ 256, 1, 1 }, .sub_group = 16, .grf = 256 }},
    },
    .{
        .launch = .{ .name = "inkling2 planted vision vit_gelu_rows, score", .symbol = "vit_gelu_rows", .image = "contract_inkling2_vision_c_score", .format = native, .threads = .{ 256, 1, 1 }, .sub_group = 16, .grf = 256 },
        .usage = .{.{ .threads = .{ 256, 1, 1 }, .sub_group = 16, .grf = 256 }},
    },
    .{
        .launch = .{ .name = "inkling2 planted vision vit_residual, score", .symbol = "vit_residual", .image = "contract_inkling2_vision_c_score", .format = native, .threads = .{ 256, 1, 1 }, .sub_group = 16, .grf = 256 },
        .usage = .{.{ .threads = .{ 256, 1, 1 }, .sub_group = 16, .grf = 256 }},
    },
    .{
        .launch = .{ .name = "inkling2 planted vision vit_pack, sign", .symbol = "vit_pack", .image = "contract_inkling2_vision_c_sign", .format = native, .threads = .{ 256, 1, 1 }, .sub_group = 16, .grf = 256 },
        .usage = .{.{ .threads = .{ 256, 1, 1 }, .sub_group = 16, .grf = 256 }},
    },
    .{
        .launch = .{ .name = "inkling2 planted vision vit_gemm, sign", .symbol = "vit_gemm", .image = "contract_inkling2_vision_c_sign", .format = native, .threads = .{ 16, 1, 1 }, .sub_group = 16, .grf = 256 },
        .usage = .{.{ .threads = .{ 16, 1, 1 }, .sub_group = 16, .grf = 256 }},
    },
    .{
        .launch = .{ .name = "inkling2 planted vision vit_embed, sign", .symbol = "vit_embed", .image = "contract_inkling2_vision_c_sign", .format = native, .threads = .{ 256, 1, 1 }, .sub_group = 16, .grf = 256 },
        .usage = .{.{ .threads = .{ 256, 1, 1 }, .sub_group = 16, .grf = 256 }},
    },
    .{
        .launch = .{ .name = "inkling2 planted vision vit_ln, sign", .symbol = "vit_ln", .image = "contract_inkling2_vision_c_sign", .format = native, .threads = .{ 256, 1, 1 }, .slm = 1024, .sub_group = 16, .grf = 256 },
        .usage = .{.{ .threads = .{ 256, 1, 1 }, .slm = 1024, .sub_group = 16, .grf = 256 }},
    },
    .{
        .launch = .{ .name = "inkling2 planted vision vit_qkv, sign", .symbol = "vit_qkv", .image = "contract_inkling2_vision_c_sign", .format = native, .threads = .{ 256, 1, 1 }, .sub_group = 16, .grf = 256 },
        .usage = .{.{ .threads = .{ 256, 1, 1 }, .sub_group = 16, .grf = 256 }},
    },
    .{
        .launch = .{ .name = "inkling2 planted vision vit_score, sign", .symbol = "vit_score", .image = "contract_inkling2_vision_c_sign", .format = native, .threads = .{ 256, 1, 1 }, .sub_group = 16, .grf = 256 },
        .usage = .{.{ .threads = .{ 256, 1, 1 }, .sub_group = 16, .grf = 256 }},
    },
    .{
        .launch = .{ .name = "inkling2 planted vision vit_softmax, sign", .symbol = "vit_softmax", .image = "contract_inkling2_vision_c_sign", .format = native, .threads = .{ 256, 1, 1 }, .slm = 1024, .sub_group = 16, .grf = 256 },
        .usage = .{.{ .threads = .{ 256, 1, 1 }, .slm = 1024, .sub_group = 16, .grf = 256 }},
    },
    .{
        .launch = .{ .name = "inkling2 planted vision vit_pv, sign", .symbol = "vit_pv", .image = "contract_inkling2_vision_c_sign", .format = native, .threads = .{ 256, 1, 1 }, .sub_group = 16, .grf = 256 },
        .usage = .{.{ .threads = .{ 256, 1, 1 }, .sub_group = 16, .grf = 256 }},
    },
    .{
        .launch = .{ .name = "inkling2 planted vision vit_bias_gelu, sign", .symbol = "vit_bias_gelu", .image = "contract_inkling2_vision_c_sign", .format = native, .threads = .{ 256, 1, 1 }, .sub_group = 16, .grf = 256 },
        .usage = .{.{ .threads = .{ 256, 1, 1 }, .sub_group = 16, .grf = 256 }},
    },
    .{
        .launch = .{ .name = "inkling2 planted vision vit_gelu_rows, sign", .symbol = "vit_gelu_rows", .image = "contract_inkling2_vision_c_sign", .format = native, .threads = .{ 256, 1, 1 }, .sub_group = 16, .grf = 256 },
        .usage = .{.{ .threads = .{ 256, 1, 1 }, .sub_group = 16, .grf = 256 }},
    },
    .{
        .launch = .{ .name = "inkling2 planted vision vit_residual, sign", .symbol = "vit_residual", .image = "contract_inkling2_vision_c_sign", .format = native, .threads = .{ 256, 1, 1 }, .sub_group = 16, .grf = 256 },
        .usage = .{.{ .threads = .{ 256, 1, 1 }, .sub_group = 16, .grf = 256 }},
    },
    .{
        .launch = .{ .name = "inkling2 planted vision vit_pack, merge", .symbol = "vit_pack", .image = "contract_inkling2_vision_c_merge", .format = native, .threads = .{ 256, 1, 1 }, .sub_group = 16, .grf = 256 },
        .usage = .{.{ .threads = .{ 256, 1, 1 }, .sub_group = 16, .grf = 256 }},
    },
    .{
        .launch = .{ .name = "inkling2 planted vision vit_gemm, merge", .symbol = "vit_gemm", .image = "contract_inkling2_vision_c_merge", .format = native, .threads = .{ 16, 1, 1 }, .sub_group = 16, .grf = 256 },
        .usage = .{.{ .threads = .{ 16, 1, 1 }, .sub_group = 16, .grf = 256 }},
    },
    .{
        .launch = .{ .name = "inkling2 planted vision vit_embed, merge", .symbol = "vit_embed", .image = "contract_inkling2_vision_c_merge", .format = native, .threads = .{ 256, 1, 1 }, .sub_group = 16, .grf = 256 },
        .usage = .{.{ .threads = .{ 256, 1, 1 }, .sub_group = 16, .grf = 256 }},
    },
    .{
        .launch = .{ .name = "inkling2 planted vision vit_ln, merge", .symbol = "vit_ln", .image = "contract_inkling2_vision_c_merge", .format = native, .threads = .{ 256, 1, 1 }, .slm = 1024, .sub_group = 16, .grf = 256 },
        .usage = .{.{ .threads = .{ 256, 1, 1 }, .slm = 1024, .sub_group = 16, .grf = 256 }},
    },
    .{
        .launch = .{ .name = "inkling2 planted vision vit_qkv, merge", .symbol = "vit_qkv", .image = "contract_inkling2_vision_c_merge", .format = native, .threads = .{ 256, 1, 1 }, .sub_group = 16, .grf = 256 },
        .usage = .{.{ .threads = .{ 256, 1, 1 }, .sub_group = 16, .grf = 256 }},
    },
    .{
        .launch = .{ .name = "inkling2 planted vision vit_score, merge", .symbol = "vit_score", .image = "contract_inkling2_vision_c_merge", .format = native, .threads = .{ 256, 1, 1 }, .sub_group = 16, .grf = 256 },
        .usage = .{.{ .threads = .{ 256, 1, 1 }, .sub_group = 16, .grf = 256 }},
    },
    .{
        .launch = .{ .name = "inkling2 planted vision vit_softmax, merge", .symbol = "vit_softmax", .image = "contract_inkling2_vision_c_merge", .format = native, .threads = .{ 256, 1, 1 }, .slm = 1024, .sub_group = 16, .grf = 256 },
        .usage = .{.{ .threads = .{ 256, 1, 1 }, .slm = 1024, .sub_group = 16, .grf = 256 }},
    },
    .{
        .launch = .{ .name = "inkling2 planted vision vit_pv, merge", .symbol = "vit_pv", .image = "contract_inkling2_vision_c_merge", .format = native, .threads = .{ 256, 1, 1 }, .sub_group = 16, .grf = 256 },
        .usage = .{.{ .threads = .{ 256, 1, 1 }, .sub_group = 16, .grf = 256 }},
    },
    .{
        .launch = .{ .name = "inkling2 planted vision vit_bias_gelu, merge", .symbol = "vit_bias_gelu", .image = "contract_inkling2_vision_c_merge", .format = native, .threads = .{ 256, 1, 1 }, .sub_group = 16, .grf = 256 },
        .usage = .{.{ .threads = .{ 256, 1, 1 }, .sub_group = 16, .grf = 256 }},
    },
    .{
        .launch = .{ .name = "inkling2 planted vision vit_gelu_rows, merge", .symbol = "vit_gelu_rows", .image = "contract_inkling2_vision_c_merge", .format = native, .threads = .{ 256, 1, 1 }, .sub_group = 16, .grf = 256 },
        .usage = .{.{ .threads = .{ 256, 1, 1 }, .sub_group = 16, .grf = 256 }},
    },
    .{
        .launch = .{ .name = "inkling2 planted vision vit_residual, merge", .symbol = "vit_residual", .image = "contract_inkling2_vision_c_merge", .format = native, .threads = .{ 256, 1, 1 }, .sub_group = 16, .grf = 256 },
        .usage = .{.{ .threads = .{ 256, 1, 1 }, .sub_group = 16, .grf = 256 }},
    },
    .{
        .launch = .{ .name = "inkling2 planted vision vit_pack, pos", .symbol = "vit_pack", .image = "contract_inkling2_vision_c_pos", .format = native, .threads = .{ 256, 1, 1 }, .sub_group = 16, .grf = 256 },
        .usage = .{.{ .threads = .{ 256, 1, 1 }, .sub_group = 16, .grf = 256 }},
    },
    .{
        .launch = .{ .name = "inkling2 planted vision vit_gemm, pos", .symbol = "vit_gemm", .image = "contract_inkling2_vision_c_pos", .format = native, .threads = .{ 16, 1, 1 }, .sub_group = 16, .grf = 256 },
        .usage = .{.{ .threads = .{ 16, 1, 1 }, .sub_group = 16, .grf = 256 }},
    },
    .{
        .launch = .{ .name = "inkling2 planted vision vit_embed, pos", .symbol = "vit_embed", .image = "contract_inkling2_vision_c_pos", .format = native, .threads = .{ 256, 1, 1 }, .sub_group = 16, .grf = 256 },
        .usage = .{.{ .threads = .{ 256, 1, 1 }, .sub_group = 16, .grf = 256 }},
    },
    .{
        .launch = .{ .name = "inkling2 planted vision vit_ln, pos", .symbol = "vit_ln", .image = "contract_inkling2_vision_c_pos", .format = native, .threads = .{ 256, 1, 1 }, .slm = 1024, .sub_group = 16, .grf = 256 },
        .usage = .{.{ .threads = .{ 256, 1, 1 }, .slm = 1024, .sub_group = 16, .grf = 256 }},
    },
    .{
        .launch = .{ .name = "inkling2 planted vision vit_qkv, pos", .symbol = "vit_qkv", .image = "contract_inkling2_vision_c_pos", .format = native, .threads = .{ 256, 1, 1 }, .sub_group = 16, .grf = 256 },
        .usage = .{.{ .threads = .{ 256, 1, 1 }, .sub_group = 16, .grf = 256 }},
    },
    .{
        .launch = .{ .name = "inkling2 planted vision vit_score, pos", .symbol = "vit_score", .image = "contract_inkling2_vision_c_pos", .format = native, .threads = .{ 256, 1, 1 }, .sub_group = 16, .grf = 256 },
        .usage = .{.{ .threads = .{ 256, 1, 1 }, .sub_group = 16, .grf = 256 }},
    },
    .{
        .launch = .{ .name = "inkling2 planted vision vit_softmax, pos", .symbol = "vit_softmax", .image = "contract_inkling2_vision_c_pos", .format = native, .threads = .{ 256, 1, 1 }, .slm = 1024, .sub_group = 16, .grf = 256 },
        .usage = .{.{ .threads = .{ 256, 1, 1 }, .slm = 1024, .sub_group = 16, .grf = 256 }},
    },
    .{
        .launch = .{ .name = "inkling2 planted vision vit_pv, pos", .symbol = "vit_pv", .image = "contract_inkling2_vision_c_pos", .format = native, .threads = .{ 256, 1, 1 }, .sub_group = 16, .grf = 256 },
        .usage = .{.{ .threads = .{ 256, 1, 1 }, .sub_group = 16, .grf = 256 }},
    },
    .{
        .launch = .{ .name = "inkling2 planted vision vit_bias_gelu, pos", .symbol = "vit_bias_gelu", .image = "contract_inkling2_vision_c_pos", .format = native, .threads = .{ 256, 1, 1 }, .sub_group = 16, .grf = 256 },
        .usage = .{.{ .threads = .{ 256, 1, 1 }, .sub_group = 16, .grf = 256 }},
    },
    .{
        .launch = .{ .name = "inkling2 planted vision vit_gelu_rows, pos", .symbol = "vit_gelu_rows", .image = "contract_inkling2_vision_c_pos", .format = native, .threads = .{ 256, 1, 1 }, .sub_group = 16, .grf = 256 },
        .usage = .{.{ .threads = .{ 256, 1, 1 }, .sub_group = 16, .grf = 256 }},
    },
    .{
        .launch = .{ .name = "inkling2 planted vision vit_residual, pos", .symbol = "vit_residual", .image = "contract_inkling2_vision_c_pos", .format = native, .threads = .{ 256, 1, 1 }, .sub_group = 16, .grf = 256 },
        .usage = .{.{ .threads = .{ 256, 1, 1 }, .sub_group = 16, .grf = 256 }},
    },
    .{
        .launch = .{ .name = "contract probe exp in the tower's module", .symbol = "probe_exp", .image = "contract_probe_vision", .format = native, .threads = .{ 16, 1, 1 }, .sub_group = 16, .grf = 256 },
        .usage = .{.{ .threads = .{ 16, 1, 1 }, .sub_group = 16, .grf = 256 }},
    },
    .{
        .launch = .{ .name = "contract probe erf in the tower's module", .symbol = "probe_erf", .image = "contract_probe_vision", .format = native, .threads = .{ 16, 1, 1 }, .sub_group = 16, .grf = 256 },
        .usage = .{.{ .threads = .{ 16, 1, 1 }, .sub_group = 16, .grf = 256 }},
    },
    .{
        .launch = .{ .name = "contract probe rsqrt in the tower's module", .symbol = "probe_rsqrt", .image = "contract_probe_vision", .format = native, .threads = .{ 16, 1, 1 }, .sub_group = 16, .grf = 256 },
        .usage = .{.{ .threads = .{ 16, 1, 1 }, .sub_group = 16, .grf = 256 }},
    },
};
