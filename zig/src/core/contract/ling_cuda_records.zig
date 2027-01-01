//! Ling-3.1/3.3-flash's own launches: ling_glue's (including CSA indexer) and ling_act's.
const registry = @import("registry.zig");

/// nvcc 13.0 usage (five-SM fatbins) where measured; 13.2 pending, 13.3 in measurements/pending_133.zig.
pub const records = [_]registry.CudaRecord{
    .{ .launch = .{ .name = "ling_act tf_ling_swiglu_512", .symbol = "tf_ling_swiglu_512", .image = "ling_act", .threads = 128, .min_sm = 80 }, .usage = .{ .{ .regs = 23, .static = 0, .bound = 128 }, .{ .regs = 23, .static = 0, .bound = 128 }, .{ .regs = 23, .static = 0, .bound = 128 }, .{ .regs = 22, .static = 0, .bound = 128 }, .{ .regs = 22, .static = 0, .bound = 128 } }, .later_pending = true },
    .{ .launch = .{ .name = "ling_act tf_ling_swiglu_64", .symbol = "tf_ling_swiglu_64", .image = "ling_act", .threads = 64, .min_sm = 80 }, .usage = .{ .{ .regs = 20, .static = 8, .bound = 64 }, .{ .regs = 20, .static = 8, .bound = 64 }, .{ .regs = 20, .static = 8, .bound = 64 }, .{ .regs = 20, .static = 8, .bound = 64 }, .{ .regs = 20, .static = 8, .bound = 64 } }, .later_pending = true },
    .{ .launch = .{ .name = "ling_glue tf_ling_add", .symbol = "tf_ling_add", .image = "ling_glue", .threads = 256 }, .usage = .{ .{ .regs = 10, .static = 0, .bound = 0 }, .{ .regs = 10, .static = 0, .bound = 0 }, .{ .regs = 10, .static = 0, .bound = 0 }, .{ .regs = 12, .static = 0, .bound = 0 }, .{ .regs = 12, .static = 0, .bound = 0 } }, .later_pending = true },
    .{ .launch = .{ .name = "ling_glue tf_ling_reduce", .symbol = "tf_ling_reduce", .image = "ling_glue", .threads = 256, .min_sm = 80 }, .usage = registry.none, .later_pending = true },
    .{ .launch = .{ .name = "ling_glue tf_ling_reduce_add", .symbol = "tf_ling_reduce_add", .image = "ling_glue", .threads = 256, .min_sm = 80 }, .usage = registry.none, .later_pending = true },
    .{ .launch = .{ .name = "ling_glue tf_ling_ep_filter", .symbol = "tf_ling_ep_filter", .image = "ling_glue", .threads = 256, .min_sm = 80 }, .usage = registry.none, .later_pending = true },
    .{ .launch = .{ .name = "ling_glue tf_ling_pattn", .symbol = "tf_ling_pattn", .image = "ling_glue", .threads = 256, .dynamic = 81920, .opt_in = true, .min_sm = 80 }, .usage = .{ .{ .regs = 218, .static = 0, .bound = 256 }, .{ .regs = 218, .static = 0, .bound = 256 }, .{ .regs = 218, .static = 0, .bound = 256 }, .{ .regs = 238, .static = 0, .bound = 256 }, .{ .regs = 238, .static = 0, .bound = 256 } }, .later_pending = true },
    .{ .launch = .{ .name = "ling_glue tf_ling_combine", .symbol = "tf_ling_combine", .image = "ling_glue", .threads = 256 }, .usage = .{ .{ .regs = 32, .static = 0, .bound = 0 }, .{ .regs = 40, .static = 0, .bound = 0 }, .{ .regs = 40, .static = 0, .bound = 0 }, .{ .regs = 38, .static = 0, .bound = 0 }, .{ .regs = 40, .static = 0, .bound = 0 } }, .later_pending = true },
    .{ .launch = .{ .name = "ling_glue tf_ling_copy_rows", .symbol = "tf_ling_copy_rows", .image = "ling_glue", .threads = 256 }, .usage = .{ .{ .regs = 40, .static = 0, .bound = 0 }, .{ .regs = 40, .static = 0, .bound = 0 }, .{ .regs = 40, .static = 0, .bound = 0 }, .{ .regs = 40, .static = 0, .bound = 0 }, .{ .regs = 40, .static = 0, .bound = 0 } }, .later_pending = true },
    .{ .launch = .{ .name = "ling_glue tf_ling_csa_update_keys", .symbol = "tf_ling_csa_update_keys", .image = "ling_glue", .threads = 128, .min_sm = 80 }, .usage = registry.none, .later_pending = true },
    .{ .launch = .{ .name = "ling_glue tf_ling_csa_score", .symbol = "tf_ling_csa_score", .image = "ling_glue", .threads = 128, .min_sm = 80 }, .usage = registry.none, .later_pending = true },
    .{ .launch = .{ .name = "ling_glue tf_ling_csa_topk_expand", .symbol = "tf_ling_csa_topk_expand", .image = "ling_glue", .threads = 256, .min_sm = 80 }, .usage = registry.none, .later_pending = true },
    .{ .launch = .{ .name = "ling_glue tf_ling_dspark_kv_ring_write", .symbol = "tf_ling_dspark_kv_ring_write", .image = "ling_glue", .threads = 256, .min_sm = 80 }, .usage = registry.none, .later_pending = true },
    .{ .launch = .{ .name = "ling_glue tf_ling_dspark_mla_attn", .symbol = "tf_ling_dspark_mla_attn", .image = "ling_glue", .threads = 256, .min_sm = 80 }, .usage = registry.none, .later_pending = true },
    .{ .launch = .{ .name = "ling_glue tf_ling_dspark_mla_merge", .symbol = "tf_ling_dspark_mla_merge", .image = "ling_glue", .threads = 256, .min_sm = 80 }, .usage = registry.none, .later_pending = true },
    .{ .launch = .{ .name = "ling_glue tf_ling_dspark_markov_top1", .symbol = "tf_ling_dspark_markov_top1", .image = "ling_glue", .threads = 256, .min_sm = 80 }, .usage = registry.none, .later_pending = true },
    .{ .launch = .{ .name = "ling_glue tf_ling_dspark_pick_merge", .symbol = "tf_ling_dspark_pick_merge", .image = "ling_glue", .threads = 256, .min_sm = 80 }, .usage = registry.none, .later_pending = true },
    .{ .launch = .{ .name = "ling_glue tf_ling_dspark_conf", .symbol = "tf_ling_dspark_conf", .image = "ling_glue", .threads = 256, .min_sm = 80 }, .usage = registry.none, .later_pending = true },
    .{ .launch = .{ .name = "ling_glue tf_ling_mrope", .symbol = "tf_ling_mrope", .image = "ling_glue", .threads = 32, .min_sm = 80 }, .usage = registry.none, .later_pending = true },
    .{ .launch = .{ .name = "ling_glue tf_ling_splice_rows", .symbol = "tf_ling_splice_rows", .image = "ling_glue", .threads = 256, .min_sm = 80 }, .usage = registry.none, .later_pending = true },
    .{ .launch = .{ .name = "ling_glue tf_ling_fitq2_rot_in", .symbol = "tf_ling_fitq2_rot_in", .image = "ling_glue", .threads = 128, .min_sm = 80 }, .usage = registry.none, .later_pending = true },
    .{ .launch = .{ .name = "ling_glue tf_ling_fitq2_moe_pack", .symbol = "tf_ling_fitq2_moe_pack", .image = "ling_glue", .threads = 256, .min_sm = 80 }, .usage = registry.none, .later_pending = true },
    .{ .launch = .{ .name = "ling_glue tf_ling_fitq2_moe_gu_c7", .symbol = "tf_ling_fitq2_moe_gu_c7", .image = "ling_glue", .threads = 256, .min_sm = 80 }, .usage = registry.none, .later_pending = true },
    .{ .launch = .{ .name = "ling_glue tf_ling_fitq2_moe_gu_any", .symbol = "tf_ling_fitq2_moe_gu_any", .image = "ling_glue", .threads = 256, .min_sm = 80 }, .usage = registry.none, .later_pending = true },
    .{ .launch = .{ .name = "ling_glue tf_ling_fitq2_moe_gu_epilogue", .symbol = "tf_ling_fitq2_moe_gu_epilogue", .image = "ling_glue", .threads = 128, .min_sm = 80 }, .usage = registry.none, .later_pending = true },
    .{ .launch = .{ .name = "ling_glue tf_ling_fitq2_moe_dn_c7", .symbol = "tf_ling_fitq2_moe_dn_c7", .image = "ling_glue", .threads = 256, .min_sm = 80 }, .usage = registry.none, .later_pending = true },
    .{ .launch = .{ .name = "ling_glue tf_ling_fitq2_moe_dn_any", .symbol = "tf_ling_fitq2_moe_dn_any", .image = "ling_glue", .threads = 256, .min_sm = 80 }, .usage = registry.none, .later_pending = true },
    .{ .launch = .{ .name = "ling_glue tf_ling_fitq2_moe_dn_epilogue", .symbol = "tf_ling_fitq2_moe_dn_epilogue", .image = "ling_glue", .threads = 128, .min_sm = 80 }, .usage = registry.none, .later_pending = true },
    .{ .launch = .{ .name = "ling_glue tf_ling_fitq2_combine", .symbol = "tf_ling_fitq2_combine", .image = "ling_glue", .threads = 256, .min_sm = 80 }, .usage = registry.none, .later_pending = true },
    .{ .launch = .{ .name = "ling_glue tf_ling_rmsnorm_2560", .symbol = "tf_ling_rmsnorm_2560", .image = "ling_glue", .threads = 256, .min_sm = 80 }, .usage = registry.none, .later_pending = true },
    .{ .launch = .{ .name = "ling_glue tf_ling_mask_vocab", .symbol = "tf_ling_mask_vocab", .image = "ling_glue", .threads = 256, .min_sm = 80 }, .usage = registry.none, .later_pending = true },
    .{ .launch = .{ .name = "ling_glue tf_ling_bikda", .symbol = "tf_ling_bikda", .image = "ling_glue", .threads = 256, .min_sm = 80 }, .usage = registry.none, .later_pending = true },
    .{ .launch = .{ .name = "ling_glue tf_ling_llada3_shortlist", .symbol = "tf_ling_llada3_shortlist", .image = "ling_glue", .threads = 256, .min_sm = 80 }, .usage = registry.none, .later_pending = true },
    .{ .launch = .{ .name = "exl3_linear tf_exl3_linear_5_1_2", .symbol = "tf_exl3_linear_5_1_2", .image = "exl3_linear", .threads = 64, .dynamic = 8192, .min_sm = 80 }, .usage = registry.none, .later_pending = true },
    .{ .launch = .{ .name = "exl3_linear tf_exl3_linear_5_1_4", .symbol = "tf_exl3_linear_5_1_4", .image = "exl3_linear", .threads = 128, .dynamic = 16384, .min_sm = 80 }, .usage = registry.none, .later_pending = true },
    .{ .launch = .{ .name = "exl3_linear tf_exl3_linear_5_1_8", .symbol = "tf_exl3_linear_5_1_8", .image = "exl3_linear", .threads = 256, .dynamic = 32768, .min_sm = 80 }, .usage = registry.none, .later_pending = true },
};

test "Ling CUDA: every launch is in the live registry and fits every SM" {
    const t = @import("std").testing;
    for (records) |r| {
        var found: usize = 0;
        for (registry.all_cuda) |active| found += @intFromBool(@import("std").mem.eql(u8, active.launch.name, r.launch.name));
        try t.expectEqual(@as(usize, 1), found);
        if (r.usage[0].regs > 0) {
            try t.expectEqual(@as(usize, 0), try registry.checkCuda(t.allocator, &.{r}, true));
        }
        const usage_133 = registry.usageFor(r, .{ .major = 13, .minor = 3 });
        for (usage_133) |u| try t.expect(u.regs > 0);
        try t.expectEqual(@as(usize, 0), try registry.checkCuda(t.allocator, &.{.{ .launch = r.launch, .usage = usage_133 }}, true));
    }
}
