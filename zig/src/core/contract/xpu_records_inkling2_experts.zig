//! Inkling 2's XPU experts launches
const limits = @import("xpu_limits.zig");
const Record = @import("xpu_records.zig").Record;

const native = limits.Format.native;

fn rec(comptime name: []const u8, comptime symbol: []const u8, comptime image: []const u8, comptime threads: u32, comptime slm: u32) Record {
    return .{
        .launch = .{ .name = name, .symbol = symbol, .image = image, .format = native, .threads = .{ threads, 1, 1 }, .slm = slm, .sub_group = 16, .grf = 128 },
        .usage = .{.{ .threads = .{ threads, 1, 1 }, .slm = slm, .sub_group = 16, .grf = 128 }},
    };
}

pub const records = [_]Record{
    rec("inkling2 ink2_grp", "ink2_grp", "inkling2_experts", 16, 0),
    rec("inkling2 ink2_grp_rows", "ink2_grp_rows", "inkling2_experts", 64, 576),
    rec("inkling2 ink2_eo_scatter", "ink2_eo_scatter", "inkling2_experts", 64, 0),
    rec("inkling2 ink2_exp_combine", "ink2_exp_combine", "inkling2_experts", 64, 0),
    rec("inkling2 ink2_nvfp4_gate_up", "ink2_nvfp4_gate_up", "inkling2_experts", 64, 0),
    rec("inkling2 ink2_nvfp4_down", "ink2_nvfp4_down", "inkling2_experts", 64, 0),
    rec("inkling2 ink2_mxfp8_gate_up", "ink2_mxfp8_gate_up", "inkling2_experts", 64, 0),
    rec("inkling2 ink2_mxfp8_down", "ink2_mxfp8_down", "inkling2_experts", 64, 0),
    rec("inkling2 upstream ink_nvfp4_gate_up", "ink_nvfp4_gate_up", "contract_inkling2_experts_upstream", 64, 0),
    rec("inkling2 upstream ink_nvfp4_down", "ink_nvfp4_down", "contract_inkling2_experts_upstream", 64, 0),
    rec("inkling2 upstream ink_mxfp8_gate_up", "ink_mxfp8_gate_up", "contract_inkling2_experts_upstream", 64, 0),
    rec("inkling2 upstream ink_mxfp8_down", "ink_mxfp8_down", "contract_inkling2_experts_upstream", 64, 0),
    rec("inkling2 planted NVFP4 gate_up dropping a NaN x", "tf_ctl_ink2_nvfp4_nan", "contract_inkling2_experts_controls", 64, 0),
    rec("inkling2 planted NVFP4 gate_up writing an input", "tf_ctl_ink2_nvfp4_write", "contract_inkling2_experts_controls", 64, 0),
    rec("inkling2 planted NVFP4 gate_up losing its last k group", "tf_ctl_ink2_nvfp4_tail", "contract_inkling2_experts_controls", 64, 0),
    rec("inkling2 planted NVFP4 gate_up summing in half precision", "tf_ctl_ink2_nvfp4_half", "contract_inkling2_experts_controls", 64, 0),
    rec("inkling2 planted NVFP4 gate_up summing a step's tiles last to first", "tf_ctl_ink2_nvfp4_order", "contract_inkling2_experts_controls", 64, 0),
    rec("inkling2 planted NVFP4 gate_up cutting its weights to bf16", "tf_ctl_ink2_nvfp4_trunc", "contract_inkling2_experts_controls", 64, 0),
    rec("inkling2 planted MXFP8 gate_up summing its blocks last to first", "tf_ctl_ink2_mxfp8_order", "contract_inkling2_experts_controls", 64, 0),
    rec("inkling2 planted NVFP4 gate_up with gate and up unrounded", "ink2_nvfp4_gate_up", "contract_inkling2_experts_act_round", 64, 0),
    rec("inkling2 planted NVFP4 gate_up with the activation cut to bf16 by truncation", "ink2_nvfp4_gate_up", "contract_inkling2_experts_act_trunc", 64, 0),
    rec("inkling2 planted NVFP4 gate_up with the activation with its first product rounded to bf16", "ink2_nvfp4_gate_up", "contract_inkling2_experts_act_mid", 64, 0),
    rec("inkling2 planted ink2_eo_scatter reading the next row's slot", "ink2_eo_scatter", "contract_inkling2_experts_scatter", 64, 0),
    rec("inkling2 planted ink2_exp_combine summing its slots last to first", "ink2_exp_combine", "contract_inkling2_experts_combine", 64, 0),
    rec("inkling2 experts probe tanh", "probe_tanh", "contract_inkling2_experts_probe", 16, 0),
    rec("inkling2 experts probe sigmoid", "probe_sigmoid", "contract_inkling2_experts_probe", 16, 0),
    rec("inkling2 experts probe divide by 4", "probe_div4", "contract_inkling2_experts_probe", 16, 0),
    rec("inkling2 experts probe divide by 25", "probe_div25", "contract_inkling2_experts_probe", 16, 0),
};
