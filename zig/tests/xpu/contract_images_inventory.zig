//! The XPU contract images' inventory: xpu_contract.zig copies what it embeds, prebuilt or generated.
const std = @import("std");
const core = @import("core");
const prompt_cases = @import("contract_inkling2_experts_prompt_cases.zig");

/// Every name the generated `xpu_contract_images.zig` embeds.
pub const embedded = [_][]const u8{ "glue", "tp", "decode", "drafter128", "contract_attn_upstream", "contract_merge_upstream", "contract_controls", "contract_gate_controls", "flashnext_fp8", "flashnext35_gdnexact", "flashnext35_ctrlfast", "flashnext_ultra", "tfq6", "inkling2_attention", "contract_inkling2_upstream", "contract_inkling2_controls", "contract_probe", "contract_inkling2_prep_rsqrt", "contract_inkling2_prep_sqrt", "inkling2_glue", "inkling2_glue_tiny", "contract_inkling2_glue_upstream", "contract_inkling2_glue_c_sum", "contract_inkling2_glue_c_round", "contract_inkling2_glue_c_recip", "contract_inkling2_glue_c_tie", "contract_inkling2_glue_c_slice", "contract_probe_glue", "contract_inkling2_glue_c_fold", "contract_inkling2_glue_c_math", "inkling2_experts", "contract_inkling2_experts_upstream", "contract_inkling2_experts_controls", "contract_inkling2_experts_probe", "contract_inkling2_experts_act_round", "contract_inkling2_experts_act_trunc", "contract_inkling2_experts_act_mid", "contract_inkling2_experts_combine", "contract_inkling2_experts_scatter", "inkling2_loop", "contract_inkling2_loop_upstream", "contract_probe_loop", "contract_inkling2_loop_c_sum", "contract_inkling2_loop_c_part", "contract_inkling2_loop_c_block", "contract_inkling2_loop_c_round", "contract_inkling2_loop_c_recip", "contract_inkling2_loop_c_score", "contract_inkling2_loop_c_state", "contract_inkling2_loop_c_term", "contract_inkling2_loop_c_math", "contract_inkling2_loop_c_cr0", "inkling2_dspark", "contract_inkling2_dspark_upstream", "contract_probe_dspark", "contract_inkling2_dspark_c_sum", "contract_inkling2_dspark_c_add", "contract_inkling2_dspark_c_silu", "contract_inkling2_dspark_c_gate", "contract_inkling2_dspark_c_tie", "contract_inkling2_dspark_c_merge", "contract_inkling2_dspark_c_math", "inkling2_vision", "contract_inkling2_vision_c_kblock", "contract_inkling2_vision_c_round", "contract_inkling2_vision_c_sum", "contract_inkling2_vision_c_score", "contract_inkling2_vision_c_sign", "contract_inkling2_vision_c_merge", "contract_inkling2_vision_c_pos", "contract_probe_vision", "inkling2_attention_tiny_sliding", "inkling2_attention_tiny_global", "contract_inkling2_upstream_tiny_sliding", "contract_inkling2_upstream_tiny_global", "contract_inkling2_controls_tiny_global" };

/// The names the generated branch compiles with ocloc, from xpu_contract.zig's own lists.
pub const generated = [_][]const u8{ "glue", "tp", "contract_controls", "contract_gate_controls", "decode", "drafter128", "contract_attn_upstream", "contract_merge_upstream", "flashnext_fp8", "flashnext35_gdnexact", "flashnext35_ctrlfast", "flashnext_ultra", "tfq6", "inkling2_attention", "contract_inkling2_upstream", "contract_inkling2_controls", "contract_probe", "contract_inkling2_prep_rsqrt", "contract_inkling2_prep_sqrt", "inkling2_glue", "inkling2_glue_tiny", "contract_inkling2_glue_upstream", "contract_inkling2_glue_c_sum", "contract_inkling2_glue_c_round", "contract_inkling2_glue_c_recip", "contract_inkling2_glue_c_tie", "contract_inkling2_glue_c_slice", "contract_probe_glue", "contract_inkling2_glue_c_fold", "contract_inkling2_glue_c_math", "inkling2_experts", "contract_inkling2_experts_upstream", "contract_inkling2_experts_controls", "contract_inkling2_experts_probe", "contract_inkling2_experts_act_round", "contract_inkling2_experts_act_trunc", "contract_inkling2_experts_act_mid", "contract_inkling2_experts_combine", "contract_inkling2_experts_scatter", "inkling2_loop", "contract_inkling2_loop_upstream", "contract_probe_loop", "contract_inkling2_loop_c_sum", "contract_inkling2_loop_c_part", "contract_inkling2_loop_c_block", "contract_inkling2_loop_c_round", "contract_inkling2_loop_c_recip", "contract_inkling2_loop_c_score", "contract_inkling2_loop_c_state", "contract_inkling2_loop_c_term", "contract_inkling2_loop_c_math", "contract_inkling2_loop_c_cr0", "inkling2_dspark", "contract_inkling2_dspark_upstream", "contract_probe_dspark", "contract_inkling2_dspark_c_sum", "contract_inkling2_dspark_c_add", "contract_inkling2_dspark_c_silu", "contract_inkling2_dspark_c_gate", "contract_inkling2_dspark_c_tie", "contract_inkling2_dspark_c_merge", "contract_inkling2_dspark_c_math", "inkling2_vision", "contract_inkling2_vision_c_kblock", "contract_inkling2_vision_c_round", "contract_inkling2_vision_c_sum", "contract_inkling2_vision_c_score", "contract_inkling2_vision_c_sign", "contract_inkling2_vision_c_merge", "contract_inkling2_vision_c_pos", "contract_probe_vision", "inkling2_attention_tiny_sliding", "inkling2_attention_tiny_global", "contract_inkling2_upstream_tiny_sliding", "contract_inkling2_upstream_tiny_global", "contract_inkling2_controls_tiny_global" };

/// Every nGEN image embedded in generated source, built apart from ocloc ones: projections then experts.
pub const ngen = [_][]const u8{ "inkling2_proj_p", "contract_inkling2_proj_p_slices", "contract_inkling2_proj_p_trunc", "contract_inkling2_proj_p_denorm", "inkling2_exp_p_mini_gu_p", "inkling2_exp_p_mini_dn_p", "inkling2_exp_p_mini_gu_s", "inkling2_exp_p_mini_dn_s", "inkling2_exp_p_mini_gu_m", "inkling2_exp_p_mini_dn_m", "inkling2_exp_p_tiny_gu_p", "inkling2_exp_p_tiny_dn_p", "inkling2_exp_p_tiny_gu_s", "inkling2_exp_p_tiny_dn_s", "inkling2_exp_p_tiny_gu_m", "inkling2_exp_p_tiny_dn_m", "inkling2_exp_p_ckpt_gu_p", "inkling2_exp_p_ckpt_dn_p", "inkling2_exp_p_ckpt_gu_s", "inkling2_exp_p_ckpt_dn_s", "inkling2_exp_p_ckpt_gu_m", "inkling2_exp_p_ckpt_dn_m", "contract_inkling2_exp_p_tiny_gu_p_c1", "contract_inkling2_exp_p_tiny_gu_p_c2", "contract_inkling2_exp_p_tiny_gu_p_c3", "contract_inkling2_exp_p_tiny_gu_s_c1", "contract_inkling2_exp_p_tiny_gu_s_c2", "contract_inkling2_exp_p_tiny_dn_p_c2", "contract_inkling2_exp_p_tiny_gu_m_c1", "contract_inkling2_exp_p_tiny_dn_m_c1" };

test "xpu contract inventory: every embedded image is copied by both branches" {
    for (embedded) |name| {
        var found = false;
        for (generated) |g| if (std.mem.eql(u8, name, g)) {
            found = true;
        };
        try std.testing.expectEqual(true, found);
    }
    for (generated) |name| {
        var found = false;
        for (embedded) |e| if (std.mem.eql(u8, name, e)) {
            found = true;
        };
        try std.testing.expectEqual(true, found);
    }
}

test "xpu contract inventory: the builder's embed list matches the inventory" {
    // xpu_contract.zig passes its module's embed names: an @embedFile with no inventory row, or the reverse, fails
    const names = @import("xpu_contract_inventory_options").embeds;
    try std.testing.expectEqual(embedded.len, names.len);
    for (embedded, names) |e, n| try std.testing.expectEqualStrings(e, n);
}

test "xpu contract inventory: the builder's nGEN images match the inventory" {
    const names = @import("xpu_contract_inventory_options").ngen;
    try std.testing.expectEqual(ngen.len, names.len);
    for (ngen, names) |e, n| try std.testing.expectEqualStrings(e, n);
}

test "xpu contract inventory: each built or served prompt experts image has a limit record and contract cases" {
    for (ngen) |name| {
        if (std.mem.indexOf(u8, name, "inkling2_exp_p_") == null) continue;
        var found = false;
        for (core.xpu_records.records) |r| found = found or std.mem.eql(u8, r.launch.image, name);
        if (!found) std.debug.print("no limit record for {s}\n", .{name});
        try std.testing.expect(found);
    }
    // the drivers load these by name: each geometry they can serve, in both formats against both comparisons
    for (served_geometries) |geo| {
        for ([_][]const u8{ "gu_p", "dn_p", "gu_s", "dn_s", "gu_m", "dn_m" }) |kind| {
            var buf: [64]u8 = undefined;
            const image = try std.fmt.bufPrint(&buf, "inkling2_exp_p_{s}_{s}", .{ @tagName(geo), kind });
            var built = false;
            for (ngen) |n| built = built or std.mem.eql(u8, n, image);
            try std.testing.expect(built);
        }
        for ([_]prompt_cases.Fmt{ .nvfp4, .mxfp8 }) |fmt| {
            for ([_]prompt_cases.Mode{ .reference, .decode }) |mode| {
                var found = false;
                for (prompt_cases.registrations) |o| {
                    found = found or (o.geo == geo and o.fmt == fmt and o.mode == mode and o.plant == .none);
                }
                try std.testing.expect(found);
            }
        }
    }
}

/// xpu_experts_config.promptImage's names: Mini and the checkpoint's geometry.
const served_geometries = [_]prompt_cases.Geo{ .mini, .ckpt };
