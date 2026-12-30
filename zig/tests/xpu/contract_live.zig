//! Gate 5 on XPU: the card's own properties against the BMG-G31 row, and every loaded kernel's against its record.
const std = @import("std");
const core = @import("core");
const xpu = @import("xpu");
const images = @import("xpu_contract_images");
const rig_ = @import("contract_rig.zig");

const limits = core.xpu_limits;
const records = core.xpu_records;

fn isControl(r: records.Record) bool {
    return std.mem.startsWith(u8, r.launch.name, "control");
}

fn imageOf(name: []const u8) ?rig_.Image {
    if (std.mem.eql(u8, name, "glue")) return .glue;
    if (std.mem.eql(u8, name, "tp")) return .tp;
    if (std.mem.eql(u8, name, "decode")) return .decode;
    if (std.mem.eql(u8, name, "drafter128")) return .drafter128;
    if (std.mem.eql(u8, name, "contract_attn_upstream")) return .attn_upstream;
    if (std.mem.eql(u8, name, "contract_merge_upstream")) return .merge_upstream;
    if (std.mem.eql(u8, name, "contract_gate_controls")) return .gate;
    if (std.mem.eql(u8, name, "contract_controls")) return .controls;
    if (std.mem.eql(u8, name, "flashnext_fp8")) return .flashnext_fp8;
    if (std.mem.eql(u8, name, "flashnext_ultra")) return .flashnext_ultra;
    if (std.mem.eql(u8, name, "tfq6")) return .tfq6;
    if (std.mem.eql(u8, name, "inkling2_attention")) return .inkling2;
    if (std.mem.eql(u8, name, "contract_inkling2_upstream")) return .inkling2_upstream;
    if (std.mem.eql(u8, name, "contract_inkling2_controls")) return .inkling2_controls;
    if (std.mem.eql(u8, name, "inkling2_attention_tiny_sliding")) return .tiny_s;
    if (std.mem.eql(u8, name, "inkling2_attention_tiny_global")) return .tiny_g;
    if (std.mem.eql(u8, name, "contract_inkling2_upstream_tiny_sliding")) return .up_tiny_s;
    if (std.mem.eql(u8, name, "contract_inkling2_upstream_tiny_global")) return .up_tiny_g;
    if (std.mem.eql(u8, name, "contract_inkling2_controls_tiny_global")) return .ctl_tiny_g;
    if (std.mem.eql(u8, name, "contract_probe")) return .builtins;
    if (std.mem.eql(u8, name, "contract_probe_glue")) return .probe_glue;
    if (std.mem.eql(u8, name, "contract_inkling2_prep_rsqrt")) return .prep_rsqrt;
    if (std.mem.eql(u8, name, "contract_inkling2_prep_sqrt")) return .prep_sqrt;
    if (std.mem.eql(u8, name, "inkling2_loop")) return .loop;
    if (std.mem.eql(u8, name, "contract_inkling2_loop_upstream")) return .loop_up;
    if (std.mem.eql(u8, name, "contract_probe_loop")) return .probe_loop;
    if (std.mem.eql(u8, name, "contract_inkling2_loop_c_sum")) return .l_sum;
    if (std.mem.eql(u8, name, "contract_inkling2_loop_c_part")) return .l_part;
    if (std.mem.eql(u8, name, "contract_inkling2_loop_c_block")) return .l_block;
    if (std.mem.eql(u8, name, "contract_inkling2_loop_c_round")) return .l_round;
    if (std.mem.eql(u8, name, "contract_inkling2_loop_c_recip")) return .l_recip;
    if (std.mem.eql(u8, name, "contract_inkling2_loop_c_score")) return .l_score;
    if (std.mem.eql(u8, name, "contract_inkling2_loop_c_state")) return .l_state;
    if (std.mem.eql(u8, name, "contract_inkling2_loop_c_term")) return .l_term;
    if (std.mem.eql(u8, name, "contract_inkling2_loop_c_math")) return .l_math;
    if (std.mem.eql(u8, name, "contract_inkling2_loop_c_cr0")) return .l_cr0;
    if (std.mem.eql(u8, name, "inkling2_dspark")) return .dsp;
    if (std.mem.eql(u8, name, "contract_inkling2_dspark_upstream")) return .dsp_up;
    if (std.mem.eql(u8, name, "contract_probe_dspark")) return .probe_dsp;
    if (std.mem.eql(u8, name, "contract_inkling2_dspark_c_sum")) return .ds_sum;
    if (std.mem.eql(u8, name, "contract_inkling2_dspark_c_add")) return .ds_add;
    if (std.mem.eql(u8, name, "contract_inkling2_dspark_c_silu")) return .ds_silu;
    if (std.mem.eql(u8, name, "contract_inkling2_dspark_c_gate")) return .ds_gate;
    if (std.mem.eql(u8, name, "contract_inkling2_dspark_c_tie")) return .ds_tie;
    if (std.mem.eql(u8, name, "contract_inkling2_dspark_c_merge")) return .ds_merge;
    if (std.mem.eql(u8, name, "contract_inkling2_dspark_c_math")) return .ds_math;
    if (std.mem.eql(u8, name, "inkling2_glue")) return .glue2;
    if (std.mem.eql(u8, name, "inkling2_glue_tiny")) return .glue2_tiny;
    if (std.mem.eql(u8, name, "contract_inkling2_glue_upstream")) return .glue2_up;
    if (std.mem.eql(u8, name, "contract_inkling2_glue_c_sum")) return .c_sum;
    if (std.mem.eql(u8, name, "contract_inkling2_glue_c_round")) return .c_round;
    if (std.mem.eql(u8, name, "contract_inkling2_glue_c_recip")) return .c_recip;
    if (std.mem.eql(u8, name, "contract_inkling2_glue_c_tie")) return .c_tie;
    if (std.mem.eql(u8, name, "contract_inkling2_glue_c_slice")) return .c_slice;
    if (std.mem.eql(u8, name, "contract_inkling2_glue_c_fold")) return .c_fold;
    if (std.mem.eql(u8, name, "contract_inkling2_glue_c_math")) return .c_math;
    if (std.mem.eql(u8, name, "inkling2_proj_p")) return .pp;
    if (std.mem.eql(u8, name, "contract_inkling2_proj_p_slices")) return .pp_slices;
    if (std.mem.eql(u8, name, "contract_inkling2_proj_p_trunc")) return .pp_trunc;
    if (std.mem.eql(u8, name, "contract_inkling2_proj_p_denorm")) return .pp_denorm;
    inline for (.{ "experts", "experts_upstream", "experts_controls", "experts_probe", "experts_act_round", "experts_act_trunc", "experts_act_mid", "experts_scatter", "experts_combine" }) |t| {
        const full = if (std.mem.eql(u8, t, "experts")) "inkling2_experts" else "contract_inkling2_" ++ t;
        if (std.mem.eql(u8, name, full)) return @field(rig_.Image, t);
    }
    if (std.mem.eql(u8, name, "inkling2_vision")) return .vit;
    if (std.mem.eql(u8, name, "contract_inkling2_vision_c_kblock")) return .vit_kblock;
    if (std.mem.eql(u8, name, "contract_inkling2_vision_c_round")) return .vit_round;
    if (std.mem.eql(u8, name, "contract_inkling2_vision_c_sum")) return .vit_sum;
    if (std.mem.eql(u8, name, "contract_inkling2_vision_c_score")) return .vit_score;
    if (std.mem.eql(u8, name, "contract_inkling2_vision_c_sign")) return .vit_sign;
    if (std.mem.eql(u8, name, "contract_inkling2_vision_c_merge")) return .vit_merge;
    if (std.mem.eql(u8, name, "contract_inkling2_vision_c_pos")) return .vit_pos;
    if (std.mem.eql(u8, name, "contract_probe_vision")) return .vit_probe;
    return null;
}

/// The runner's nGEN image of that name, if it is one.
fn ngenIndex(name: []const u8) ?usize {
    for (images.ngen_names, 0..) |n, i| if (std.mem.eql(u8, n, name)) return i;
    return null;
}

/// Gate 5 for an nGEN image
fn liveNgen(a: std.mem.Allocator, dev: *rig_.Dev, rec: records.Record, i: usize, t: @TypeOf(limits.xe[0]), control: bool) !usize {
    var out: std.ArrayList(u8) = .empty;
    defer out.deinit(a);
    var m = try xpu.Module.loadNative(&dev.ctx, images.ngen_blobs[i]);
    defer m.unload();
    const sym = try a.allocSentinel(u8, rec.launch.symbol.len, 0);
    defer a.free(sym);
    @memcpy(sym, rec.launch.symbol);
    var k = try m.kernelAt(sym);
    defer k.deinit();
    const kp = try dev.properties(k);
    const u = rec.usage[0];
    const loaded = limits.Loaded{
        .threads = if (kp.requiredGroupSize[0] == 0) u.threads else kp.requiredGroupSize,
        .sub_group = if (kp.requiredSubgroupSize == 0) u.sub_group else kp.requiredSubgroupSize,
        .max_sub_group = if (kp.maxSubgroupSize == 0) u.sub_group else kp.maxSubgroupSize,
        .slm = kp.localMemSize,
        .spill = kp.spillMemSize,
        .args = kp.numKernelArgs,
    };
    const problems = try limits.liveKernel(rec.launch, u, loaded, 8, t, &out, a);
    const fits = try limits.fits(rec.launch, t, &out, a);
    const word = if (control) (if (problems == 0 and fits != 0) "RED " else "MISSED") else if (problems != 0 or fits != 0) "FAIL" else "PASS";
    std.debug.print("{s} limits live {s}: sub-group {d}, {d} SLM bytes, {d} spill bytes, {d} private bytes, {d} arguments{s}", .{
        word, rec.launch.name, loaded.sub_group, loaded.slm, loaded.spill, kp.privateMemSize, loaded.args, if (out.items.len > 0) ": " else "\n",
    });
    if (out.items.len > 0) std.debug.print("{s}", .{out.items});
    if (control) return if (problems != 0 or fits == 0) 1 else 0;
    return problems + fits;
}

/// The arguments the launcher sets for a symbol, as the source's parameter list holds them.
fn argsOf(image: rig_.Image, symbol: []const u8) u32 {
    const frozen = image == .inkling2_upstream or image == .up_tiny_s or image == .up_tiny_g;
    const table = [_]struct { []const u8, u32 }{
        .{ "ink2_gate_down", 12 },
        .{ "ink2_gate_out", 11 },
        .{ "ink2_gate_out_p", 11 },
        .{ "ink2_message", 11 },
        .{ "probe_tanh", 3 },
        .{ "probe_exp2", 3 },
        .{ "probe_cos", 3 },
        .{ "probe_sin", 3 },
        .{ "probe_tanh4", 3 },
        .{ "dsp_mix", 6 },
        .{ "dsp_addnorm", 6 },
        .{ "dsp_embed", 6 },
        .{ "dsp_prep", 13 },
        .{ "dsp_attn", 9 },
        .{ "dsp_merge", 4 },
        .{ "dsp_silu", 4 },
        .{ "dsp_rnn_in", 6 },
        .{ "dsp_gates", 4 },
        .{ "dsp_step_a", 6 },
        .{ "dsp_step_b", 6 },
        .{ "ink2_embed", 6 },
        .{ "ink2_mix", 17 },
        .{ "ink2_mix_norm", 16 },
        .{ "ink2_conv", 23 },
        .{ "ink2_conv_keep", 8 },
        .{ "ink2_topk", 7 },
        .{ "ink2_softcap", 9 },
        .{ "ink2_top1", 5 },
        .{ "ink2_dense", 9 },
        .{ "ink2_proj", 10 },
        .{ "ink2_proj_p", 10 },
        .{ "ink2_prep", 20 },
        .{ "ink2_rel_table", 3 },
        .{ "ink2_attn", if (frozen) 17 else 14 }, // the baseline's carries sink, gate and out
        .{ "ink2_attn_pq", if (frozen) 18 else 15 },
        .{ "ink2_attn_pf", 13 }, // the prompt's fold: sink, gate and out in, no partials
        .{ "ink2_merge", 10 },
        .{ "tf_ctl_ink2_attn_ptrunc", 14 },
        .{ "tf_ctl_ink2_attn_kblock", 14 },
        .{ "tf_ctl_ink2_attn_pf_chunks", 13 },
        .{ "tf_ctl_ink2_attn_pf_chunk", 13 },
        .{ "tf_ctl_ink2_attn_pf_kblock", 13 },
        .{ "tf_ctl_ink2_attn_pf_sink", 13 },
        .{ "tf_ctl_ink2_attn_pf_gate", 13 },
        .{ "tf_ctl_ink2_attn_pf_dead", 13 },
        .{ "probe_exp", 3 },
        .{ "probe_log", 3 },
        .{ "ink2_grp", 3 },
        .{ "ink2_grp_rows", 4 },
        .{ "ink2_eo_scatter", 6 },
        .{ "ink2_exp_combine", 5 },
        .{ "ink2_exp_rows", 4 },
        .{ "ink2_nvfp4_gate_up", 11 },
        .{ "ink2_nvfp4_down", 11 },
        .{ "ink2_mxfp8_gate_up", 11 },
        .{ "ink2_mxfp8_down", 11 },
        .{ "ink_nvfp4_gate_up", 9 },
        .{ "ink_nvfp4_down", 9 },
        .{ "ink_mxfp8_gate_up", 9 },
        .{ "ink_mxfp8_down", 9 },
        .{ "tf_ctl_ink2_nvfp4_nan", 11 },
        .{ "tf_ctl_ink2_nvfp4_write", 11 },
        .{ "tf_ctl_ink2_nvfp4_tail", 11 },
        .{ "tf_ctl_ink2_nvfp4_half", 11 },
        .{ "tf_ctl_ink2_nvfp4_order", 11 },
        .{ "tf_ctl_ink2_nvfp4_trunc", 11 },
        .{ "tf_ctl_ink2_mxfp8_order", 11 },
        .{ "probe_tanh", 3 },
        .{ "probe_sigmoid", 3 },
        .{ "probe_div4", 3 },
        .{ "probe_div25", 3 },
        .{ "probe_rsqrt", 3 },
        .{ "tfq6_unpack_tile", 7 },
        .{ "tfq6_a8_prepare", 5 },
        .{ "tfq6_a8_project", 15 },
        .{ "tfq6_slot_prepare", 9 },
        .{ "tfq6_slot_project", 11 },
        .{ "tfq6_routed_sum", 8 },
        .{ "tfq6_add_shared", 3 },
        .{ "fn_hc_writeback_only", 4 },
        .{ "fn_rmsnorm_rows", 6 },
        .{ "fn_ple_conv", 8 },
        .{ "fn_qsa_scores", 6 },
        .{ "fn_qsa_select", 6 },
        .{ "fn_hc_writeback_norm", 7 },
        .{ "fn_ple_gate", 8 },
        .{ "fn_gdn_front", 11 },
        .{ "fn_gdn_rows", 10 },
        .{ "fn_gdn_norm", 7 },
        .{ "fn_attn_prep", 15 },
        .{ "fn_qsa_pool", 7 },
        .{ "fn_attn_sparse", 12 },
        .{ "fn_attn_merge", 7 },
        .{ "fn_attn_gate", 5 },
        .{ "fn_route_topk", 3 },
        .{ "fn_ultra_dense", 6 },
        .{ "fn_ultra_hc_down", 5 },
        .{ "fn_ultra_hc_upmix", 4 },
        .{ "probe_softcap", 4 },
        .{ "probe_erf", 3 },
        .{ "vit_pack", 3 },
        .{ "vit_gemm", 9 },
        .{ "vit_embed", 9 },
        .{ "vit_ln", 6 },
        .{ "vit_qkv", 14 },
        .{ "vit_score", 10 },
        .{ "vit_softmax", 2 },
        .{ "vit_pv", 9 },
        .{ "vit_bias_gelu", 5 },
        .{ "vit_gelu_rows", 2 },
        .{ "vit_residual", 6 },
        .{ "add_rmsnorm", 14 },
        .{ "add_rmsnorm_dec", 14 },
        .{ "gated_norm", 12 },
        .{ "swiglu", 7 },
        .{ "argmax", 3 },
        .{ "topk_part", 6 },
        .{ "topk_merge", 6 },
        .{ "embed", 6 },
        .{ "tp2_allreduce_f16", 4 },
        .{ "tp4_allreduce_f16", 6 },
        .{ "tp2_rs_f16", 5 },
        .{ "tp4_rs_f16", 7 },
        .{ "tp2_allreduce_bf16", 4 },
        .{ "tp4_allreduce_bf16", 6 },
        .{ "tp2_allreduce_f32", 4 },
        .{ "tp4_allreduce_f32", 6 },
        .{ "tp4_rs_f32", 7 },
        .{ "attn_decode", 13 },
        .{ "attn_decode1", 13 },
        .{ "dscore4", 11 },
        .{ "dchain_s", 10 },
        .{ "tf_ctl_attn_exp_lanes", 13 },
        .{ "attn_merge", 8 },
        .{ "attn_pref", 12 },
        .{ "attn_pref8", 13 },
        .{ "attn_tail", 14 },
        .{ "attn_merge2", 13 },
        .{ "tf_ctl_attn_drop_slice", 8 },
        .{ "tf_ctl_attn_merge_unguarded", 8 },
        .{ "fn_moe_up_1", 10 },
        .{ "fn_moe_up_dpas", 11 },
        .{ "fn_moe_down_1", 7 },
        .{ "fn_moe_down_dpas", 7 },
        .{ "fn_gdn_rows_prefill", 10 },
        .{ "fn_split_columns", 3 },
        .{ "fn_moe_combine_pair", 8 },
    };
    for (table) |e| if (std.mem.eql(u8, e[0], symbol)) return e[1];
    return 1; // gate 5's controls take one output pointer
}

/// Gate 5 on this card: the device's limits against its row, each loaded kernel against its record, each control red.
pub fn live(a: std.mem.Allocator, dev: *rig_.Dev) !usize {
    var n: usize = 0;
    const p = dev.ctx.gpu.props;
    const t = limits.selectLiveXe(p.deviceId) orelse {
        std.debug.print("N/A  limits live 0x{x}: unregistered PCI id (known: bmg-g31 0xe223, bmg-g21 0xe211)\n", .{p.deviceId});
        return 0;
    };
    var out: std.ArrayList(u8) = .empty;
    defer out.deinit(a);
    const device = limits.Device{
        .deviceId = p.deviceId,
        .numEUsPerSubslice = p.numEUsPerSubslice,
        .numThreadsPerEU = p.numThreadsPerEU,
        .physicalEUSimdWidth = p.physicalEUSimdWidth,
        .numSlices = p.numSlices,
        .numSubslicesPerSlice = p.numSubslicesPerSlice,
    };
    const row = try limits.liveRow(device, t, &out, a);
    n += row;
    const cores = @as(u64, device.numSlices) * device.numSubslicesPerSlice;
    std.debug.print("{s} limits live {s}: PCI id 0x{x}, {d} EUs a Xe-core, {d} threads an EU, SIMD {d}, {d} Xe-cores{s}", .{
        if (row == 0) "PASS" else "FAIL", t.name,                     device.deviceId, device.numEUsPerSubslice,
        device.numThreadsPerEU,           device.physicalEUSimdWidth, cores,           if (out.items.len > 0) ": " else "\n",
    });
    if (out.items.len > 0) std.debug.print("{s}", .{out.items});
    const built = dev.controls != null;
    if (!built) std.debug.print("N/A  limits live contract_controls: the driver does not build the image ({t}); gate 5's table holds its limits\n", .{dev.controls_err.?});
    for (records.records ++ records.controls) |rec| {
        out.clearRetainingCapacity();
        const control = isControl(rec);
        if (!rec.compiled) {
            const fits = try limits.fits(rec.launch, t, &out, a);
            if (control and fits == 0) n += 1;
            if (!control) n += fits;
            const word = if (control) (if (fits != 0) "RED " else "MISSED") else if (fits != 0) "FAIL" else "PASS";
            std.debug.print("{s} limits live {s}: declared only, ocloc does not build it for this device{s}", .{
                word, rec.launch.name, if (out.items.len > 0) ": " else "\n",
            });
            if (out.items.len > 0) std.debug.print("{s}", .{out.items});
            continue;
        }
        if (ngenIndex(rec.launch.image)) |i| {
            n += try liveNgen(a, dev, rec, i, t, control);
            continue;
        }
        const img = imageOf(rec.launch.image) orelse return error.UnknownImage;
        if (!built and img == .controls) continue;
        const sym = try a.allocSentinel(u8, rec.launch.symbol.len, 0);
        defer a.free(sym);
        @memcpy(sym, rec.launch.symbol);
        var k = try dev.probe(img, sym);
        defer k.deinit();
        const kp = try dev.properties(k);
        // a pending receipt: the declaration stands for the record, and the line below reports the compile's spill
        const u = if (rec.later_pending) limits.XpuUsage{ .threads = rec.launch.threads, .slm = rec.launch.slm, .sub_group = rec.launch.sub_group, .grf = rec.launch.grf, .spill = kp.spillMemSize } else rec.usage[0];
        const loaded = limits.Loaded{
            .threads = if (kp.requiredGroupSize[0] == 0) u.threads else kp.requiredGroupSize,
            .sub_group = if (kp.requiredSubgroupSize == 0) u.sub_group else kp.requiredSubgroupSize,
            .max_sub_group = if (kp.maxSubgroupSize == 0) u.sub_group else kp.maxSubgroupSize,
            .slm = kp.localMemSize,
            .spill = kp.spillMemSize,
            .args = kp.numKernelArgs,
        };
        const problems = try limits.liveKernel(rec.launch, u, loaded, argsOf(img, rec.launch.symbol), t, &out, a);
        const fits = try limits.fits(rec.launch, t, &out, a);
        if (control and (problems != 0 or fits == 0)) n += 1;
        if (!control) n += problems + fits;
        const word = if (control) (if (problems == 0 and fits != 0) "RED " else "MISSED") else if (problems != 0 or fits != 0) "FAIL" else "PASS";
        const items = @as(u64, loaded.threads[0]) * loaded.threads[1] * loaded.threads[2];
        std.debug.print("{s} limits live {s}: {d} work-items required, sub-group {d} (the kernel's most {d}), " ++
            "{d} SLM bytes, {d} spill bytes, {d} private bytes, {d} arguments{s}", .{
            word,       rec.launch.name, items,             loaded.sub_group, loaded.max_sub_group,
            loaded.slm, loaded.spill,    kp.privateMemSize, loaded.args,      if (out.items.len > 0) ": " else "\n",
        });
        if (out.items.len > 0) std.debug.print("{s}", .{out.items});
    }
    return n;
}
