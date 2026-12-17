//! Inkling 2's XPU experts launches: decode kernels, the frozen baseline, planted builds, probes and the prompt GEMMs.
const limits = @import("xpu_limits.zig");
const Record = @import("xpu_records.zig").Record;

const native = limits.Format.native;

fn rec(comptime name: []const u8, comptime symbol: []const u8, comptime image: []const u8, comptime threads: u32, comptime slm: u32) Record {
    return .{
        .launch = .{ .name = name, .symbol = symbol, .image = image, .format = native, .threads = .{ threads, 1, 1 }, .slm = slm, .sub_group = 16, .grf = 128 },
        .usage = .{.{ .threads = .{ threads, 1, 1 }, .slm = slm, .sub_group = 16, .grf = 128 }},
    };
}

const decode_records = [_]Record{
    rec("inkling2 ink2_grp", "ink2_grp", "inkling2_experts", 16, 0),
    rec("inkling2 ink2_grp_rows", "ink2_grp_rows", "inkling2_experts", 64, 576),
    rec("inkling2 ink2_eo_scatter", "ink2_eo_scatter", "inkling2_experts", 64, 0),
    rec("inkling2 ink2_exp_combine", "ink2_exp_combine", "inkling2_experts", 64, 0),
    rec("inkling2 ink2_exp_rows", "ink2_exp_rows", "inkling2_experts", 64, 0),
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

/// An nGEN prompt GEMM (ink2_exp_prompt.hpp): no work-group size in .ze_info, 256 registers, local memory when shared.
const Gemm = struct { short: []const u8, symbol: []const u8, threads: u32, slm: u32 };
const gemms = [_]Gemm{
    .{ .short = "gu_p", .symbol = "ink2_pn_gate_up", .threads = 128, .slm = 0 },
    .{ .short = "dn_p", .symbol = "ink2_pn_down", .threads = 128, .slm = 0 },
    .{ .short = "gu_s", .symbol = "ink2_pn_gate_up_s", .threads = 256, .slm = 32768 },
    .{ .short = "dn_s", .symbol = "ink2_pn_down_s", .threads = 256, .slm = 32768 },
    .{ .short = "gu_m", .symbol = "ink2_pm_gate_up_s", .threads = 256, .slm = 32768 },
    .{ .short = "dn_m", .symbol = "ink2_pm_down_s", .threads = 256, .slm = 32768 },
};
const planted = [_]struct { u8, u8 }{ .{ 0, '1' }, .{ 0, '2' }, .{ 0, '3' }, .{ 2, '1' }, .{ 2, '2' }, .{ 1, '2' }, .{ 4, '1' }, .{ 5, '1' } };

fn gemmRec(comptime name: []const u8, comptime gm: Gemm, comptime image: []const u8) Record {
    return .{
        .launch = .{ .name = name, .symbol = gm.symbol, .image = image, .format = native, .threads = .{ gm.threads, 1, 1 }, .slm = gm.slm, .sub_group = 16, .grf = 256 },
        .usage = .{.{ .threads = .{ 0, 0, 0 }, .slm = gm.slm, .sub_group = 16, .grf = 256 }}, // nGEN: group size unset
    };
}

const prompt_records = blk: {
    var out: [2 * gemms.len + planted.len]Record = undefined;
    var n: usize = 0;
    for ([_][]const u8{ "mini", "tiny" }) |geo| for (gemms) |gm| {
        out[n] = gemmRec("inkling2 prompt " ++ gm.symbol ++ ", " ++ geo ++ " geometry", gm, "inkling2_exp_p_" ++ geo ++ "_" ++ gm.short);
        n += 1;
    };
    for (planted) |pl| {
        const gm = gemms[pl[0]];
        out[n] = gemmRec("inkling2 planted prompt " ++ gm.symbol ++ ", fault " ++ &[_]u8{pl[1]}, gm, "contract_inkling2_exp_p_tiny_" ++ gm.short ++ "_c" ++ &[_]u8{pl[1]});
        n += 1;
    }
    break :blk out;
};

pub const records = decode_records ++ prompt_records;
