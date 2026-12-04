//! Inkling 2's loop launches on XPU: the gates and the message, the frozen baseline's, the probes and the planted ones.
const limits = @import("xpu_limits.zig");
const Record = @import("xpu_records.zig").Record;

const native = limits.Format.native;

pub const records = [_]Record{
    .{
        .launch = .{ .name = "inkling2 loop ink2_gate_down", .symbol = "ink2_gate_down", .image = "inkling2_loop", .format = native, .threads = .{ 192, 1, 1 }, .slm = 6144, .sub_group = 16, .grf = 256 },
        .usage = .{.{ .threads = .{ 192, 1, 1 }, .slm = 6144, .sub_group = 16, .grf = 256 }},
    },
    .{
        .launch = .{ .name = "inkling2 loop ink2_gate_out", .symbol = "ink2_gate_out", .image = "inkling2_loop", .format = native, .threads = .{ 64, 1, 1 }, .slm = 4096, .sub_group = 16, .grf = 256 },
        .usage = .{.{ .threads = .{ 64, 1, 1 }, .slm = 4096, .sub_group = 16, .grf = 256 }},
    },
    .{
        .launch = .{ .name = "inkling2 loop ink2_gate_out_p", .symbol = "ink2_gate_out_p", .image = "inkling2_loop", .format = native, .threads = .{ 64, 1, 1 }, .slm = 8192, .sub_group = 16, .grf = 256 },
        .usage = .{.{ .threads = .{ 64, 1, 1 }, .slm = 8192, .sub_group = 16, .grf = 256 }},
    },
    .{
        .launch = .{ .name = "inkling2 loop ink2_message", .symbol = "ink2_message", .image = "inkling2_loop", .format = native, .threads = .{ 256, 1, 1 }, .slm = 64, .sub_group = 16, .grf = 256 },
        .usage = .{.{ .threads = .{ 256, 1, 1 }, .slm = 64, .sub_group = 16, .grf = 256 }},
    },
    .{
        .launch = .{ .name = "inkling2 upstream loop ink2_gate_down", .symbol = "ink2_gate_down", .image = "contract_inkling2_loop_upstream", .format = native, .threads = .{ 192, 1, 1 }, .slm = 6144, .sub_group = 16, .grf = 256 },
        .usage = .{.{ .threads = .{ 192, 1, 1 }, .slm = 6144, .sub_group = 16, .grf = 256 }},
    },
    .{
        .launch = .{ .name = "inkling2 upstream loop ink2_gate_out", .symbol = "ink2_gate_out", .image = "contract_inkling2_loop_upstream", .format = native, .threads = .{ 64, 1, 1 }, .slm = 4096, .sub_group = 16, .grf = 256 },
        .usage = .{.{ .threads = .{ 64, 1, 1 }, .slm = 4096, .sub_group = 16, .grf = 256 }},
    },
    .{
        .launch = .{ .name = "inkling2 upstream loop ink2_gate_out_p", .symbol = "ink2_gate_out_p", .image = "contract_inkling2_loop_upstream", .format = native, .threads = .{ 64, 1, 1 }, .slm = 8192, .sub_group = 16, .grf = 256 },
        .usage = .{.{ .threads = .{ 64, 1, 1 }, .slm = 8192, .sub_group = 16, .grf = 256 }},
    },
    .{
        .launch = .{ .name = "inkling2 upstream loop ink2_message", .symbol = "ink2_message", .image = "contract_inkling2_loop_upstream", .format = native, .threads = .{ 256, 1, 1 }, .slm = 64, .sub_group = 16, .grf = 256 },
        .usage = .{.{ .threads = .{ 256, 1, 1 }, .slm = 64, .sub_group = 16, .grf = 256 }},
    },
    .{
        .launch = .{ .name = "inkling2 planted loop ink2_message, norm sum order", .symbol = "ink2_message", .image = "contract_inkling2_loop_c_sum", .format = native, .threads = .{ 256, 1, 1 }, .slm = 64, .sub_group = 16, .grf = 256 },
        .usage = .{.{ .threads = .{ 256, 1, 1 }, .slm = 64, .sub_group = 16, .grf = 256 }},
    },
    .{
        .launch = .{ .name = "inkling2 planted loop ink2_gate_down, chains reordered", .symbol = "ink2_gate_down", .image = "contract_inkling2_loop_c_part", .format = native, .threads = .{ 192, 1, 1 }, .slm = 6144, .sub_group = 16, .grf = 256 },
        .usage = .{.{ .threads = .{ 192, 1, 1 }, .slm = 6144, .sub_group = 16, .grf = 256 }},
    },
    .{
        .launch = .{ .name = "inkling2 planted loop ink2_gate_out, blocks reordered", .symbol = "ink2_gate_out", .image = "contract_inkling2_loop_c_block", .format = native, .threads = .{ 64, 1, 1 }, .slm = 4096, .sub_group = 16, .grf = 256 },
        .usage = .{.{ .threads = .{ 64, 1, 1 }, .slm = 4096, .sub_group = 16, .grf = 256 }},
    },
    .{
        .launch = .{ .name = "inkling2 planted loop ink2_gate_out_p, blocks reordered", .symbol = "ink2_gate_out_p", .image = "contract_inkling2_loop_c_block", .format = native, .threads = .{ 64, 1, 1 }, .slm = 8192, .sub_group = 16, .grf = 256 },
        .usage = .{.{ .threads = .{ 64, 1, 1 }, .slm = 8192, .sub_group = 16, .grf = 256 }},
    },
    .{
        .launch = .{ .name = "inkling2 planted loop ink2_gate_down, round dropped", .symbol = "ink2_gate_down", .image = "contract_inkling2_loop_c_round", .format = native, .threads = .{ 192, 1, 1 }, .slm = 6144, .sub_group = 16, .grf = 256 },
        .usage = .{.{ .threads = .{ 192, 1, 1 }, .slm = 6144, .sub_group = 16, .grf = 256 }},
    },
    .{
        .launch = .{ .name = "inkling2 planted loop ink2_message, divide a multiply", .symbol = "ink2_message", .image = "contract_inkling2_loop_c_recip", .format = native, .threads = .{ 256, 1, 1 }, .slm = 64, .sub_group = 16, .grf = 256 },
        .usage = .{.{ .threads = .{ 256, 1, 1 }, .slm = 64, .sub_group = 16, .grf = 256 }},
    },
    .{
        .launch = .{ .name = "inkling2 planted loop ink2_message, scale order", .symbol = "ink2_message", .image = "contract_inkling2_loop_c_score", .format = native, .threads = .{ 256, 1, 1 }, .slm = 64, .sub_group = 16, .grf = 256 },
        .usage = .{.{ .threads = .{ 256, 1, 1 }, .slm = 64, .sub_group = 16, .grf = 256 }},
    },
    .{
        .launch = .{ .name = "inkling2 planted loop ink2_message, states reversed", .symbol = "ink2_message", .image = "contract_inkling2_loop_c_state", .format = native, .threads = .{ 256, 1, 1 }, .slm = 64, .sub_group = 16, .grf = 256 },
        .usage = .{.{ .threads = .{ 256, 1, 1 }, .slm = 64, .sub_group = 16, .grf = 256 }},
    },
    .{
        .launch = .{ .name = "inkling2 planted loop ink2_message, term order", .symbol = "ink2_message", .image = "contract_inkling2_loop_c_term", .format = native, .threads = .{ 256, 1, 1 }, .slm = 64, .sub_group = 16, .grf = 256 },
        .usage = .{.{ .threads = .{ 256, 1, 1 }, .slm = 64, .sub_group = 16, .grf = 256 }},
    },
    .{
        .launch = .{ .name = "inkling2 planted loop ink2_message, math swapped", .symbol = "ink2_message", .image = "contract_inkling2_loop_c_math", .format = native, .threads = .{ 256, 1, 1 }, .slm = 64, .sub_group = 16, .grf = 256 },
        .usage = .{.{ .threads = .{ 256, 1, 1 }, .slm = 64, .sub_group = 16, .grf = 256 }},
    },
    .{
        .launch = .{ .name = "inkling2 planted loop ink2_gate_out, math swapped", .symbol = "ink2_gate_out", .image = "contract_inkling2_loop_c_math", .format = native, .threads = .{ 64, 1, 1 }, .slm = 4096, .sub_group = 16, .grf = 256 },
        .usage = .{.{ .threads = .{ 64, 1, 1 }, .slm = 4096, .sub_group = 16, .grf = 256 }},
    },
    .{
        .launch = .{ .name = "inkling2 planted loop ink2_gate_out_p, math swapped", .symbol = "ink2_gate_out_p", .image = "contract_inkling2_loop_c_math", .format = native, .threads = .{ 64, 1, 1 }, .slm = 8192, .sub_group = 16, .grf = 256 },
        .usage = .{.{ .threads = .{ 64, 1, 1 }, .slm = 8192, .sub_group = 16, .grf = 256 }},
    },
    .{
        .launch = .{ .name = "inkling2 planted loop ink2_gate_down, the old form", .symbol = "ink2_gate_down", .image = "contract_inkling2_loop_c_cr0", .format = native, .threads = .{ 192, 1, 1 }, .slm = 6144, .sub_group = 16, .grf = 256 },
        .usage = .{.{ .threads = .{ 192, 1, 1 }, .slm = 6144, .sub_group = 16, .grf = 256 }},
    },
    .{
        .launch = .{ .name = "contract probe exp in the loop's module", .symbol = "probe_exp", .image = "contract_probe_loop", .format = native, .threads = .{ 16, 1, 1 }, .sub_group = 16, .grf = 256 },
        .usage = .{.{ .threads = .{ 16, 1, 1 }, .sub_group = 16, .grf = 256 }},
    },
    .{
        .launch = .{ .name = "contract probe rsqrt in the loop's module", .symbol = "probe_rsqrt", .image = "contract_probe_loop", .format = native, .threads = .{ 16, 1, 1 }, .sub_group = 16, .grf = 256 },
        .usage = .{.{ .threads = .{ 16, 1, 1 }, .sub_group = 16, .grf = 256 }},
    },
    .{
        .launch = .{ .name = "contract probe tanh in the loop's module", .symbol = "probe_tanh", .image = "contract_probe_loop", .format = native, .threads = .{ 16, 1, 1 }, .sub_group = 16, .grf = 256 },
        .usage = .{.{ .threads = .{ 16, 1, 1 }, .sub_group = 16, .grf = 256 }},
    },
    .{
        .launch = .{ .name = "contract probe tanh on four lanes in the loop's module", .symbol = "probe_tanh4", .image = "contract_probe_loop", .format = native, .threads = .{ 16, 1, 1 }, .sub_group = 16, .grf = 256 },
        .usage = .{.{ .threads = .{ 16, 1, 1 }, .sub_group = 16, .grf = 256 }},
    },
};
