//! ERNIE 5.5 CUDA launch records: MultiMax, DSA keys/lists, mHC, HCA and the router.
const registry = @import("registry.zig");

fn bulk(comptime wide: bool, comptime fused: bool) registry.CudaRecord {
    const off: @import("limits.zig").Usage = .{ .regs = 0, .static = 0 };
    return .{
        .launch = .{
            .name = "ernie5_5 FP8G bulk " ++ (if (wide) "fp32" else "bf16") ++ (if (fused) " fused" else " plain"),
            .symbol = @import("std").fmt.comptimePrint("_ZN7tf_qmmf10ernie_bulkILb{d}ELb{d}EEEvPK13__nv_bfloat16PKhS5_fPvPfiiiiiii", .{ @intFromBool(wide), @intFromBool(fused) }),
            .image = "qmmf",
            .threads = 256,
            .dynamic = if (fused) 99968 else 75392,
            .opt_in = true,
            .min_sm = 121,
        },
        .usage = .{ off, off, off, off, .{ .regs = if (fused) 250 else 174, .static = 0, .bound = 256 } },
        .later_pending = true,
    };
}

/// nvcc 13.0's usage (nvcc -cubin per SM at the image's flags), the compiler of the release fatbins.
pub const cuda = [_]registry.CudaRecord{
    bulk(false, false),
    bulk(false, true),
    bulk(true, true),
    .{ .launch = .{ .name = "ernie5_5 hca tf_ernie55_out_gate", .symbol = "tf_ernie55_out_gate", .image = "ernie5_5_hca", .threads = 256 }, .usage = .{ .{ .regs = 31, .static = 0, .bound = 256 }, .{ .regs = 31, .static = 0, .bound = 256 }, .{ .regs = 31, .static = 0, .bound = 256 }, .{ .regs = 31, .static = 0, .bound = 256 }, .{ .regs = 31, .static = 0, .bound = 256 } } },
    .{ .launch = .{ .name = "ernie5_5 hca tf_ernie55_inv_rope", .symbol = "tf_ernie55_inv_rope", .image = "ernie5_5_hca", .threads = 256 }, .usage = .{ .{ .regs = 32, .static = 0, .bound = 256 }, .{ .regs = 34, .static = 0, .bound = 256 }, .{ .regs = 34, .static = 0, .bound = 256 }, .{ .regs = 34, .static = 0, .bound = 256 }, .{ .regs = 34, .static = 0, .bound = 256 } } },
    .{ .launch = .{ .name = "ernie5_5 hca tf_ernie55_inv_rope_heads", .symbol = "tf_ernie55_inv_rope_heads", .image = "ernie5_5_hca", .threads = 256 }, .usage = .{ .{ .regs = 30, .static = 0, .bound = 256 }, .{ .regs = 31, .static = 0, .bound = 256 }, .{ .regs = 31, .static = 0, .bound = 256 }, .{ .regs = 38, .static = 0, .bound = 256 }, .{ .regs = 38, .static = 0, .bound = 256 } } },
    .{ .launch = .{ .name = "ernie5_5 hca tf_ernie55_vha", .symbol = "tf_ernie55_vha", .image = "ernie5_5_hca", .threads = 256 }, .usage = .{ .{ .regs = 74, .static = 8192, .bound = 256 }, .{ .regs = 74, .static = 8192, .bound = 256 }, .{ .regs = 74, .static = 8192, .bound = 256 }, .{ .regs = 64, .static = 8192, .bound = 256 }, .{ .regs = 64, .static = 8192, .bound = 256 } } },
    .{ .launch = .{ .name = "ernie5_5 hca tf_ernie55_vha_z_part", .symbol = "tf_ernie55_vha_z_part", .image = "ernie5_5_hca", .threads = 256 }, .usage = .{ .{ .regs = 48, .static = 4096, .bound = 256 }, .{ .regs = 48, .static = 4096, .bound = 256 }, .{ .regs = 48, .static = 4096, .bound = 256 }, .{ .regs = 54, .static = 4096, .bound = 256 }, .{ .regs = 54, .static = 4096, .bound = 256 } } },
    .{ .launch = .{ .name = "ernie5_5 hca tf_ernie55_vha_out_part", .symbol = "tf_ernie55_vha_out_part", .image = "ernie5_5_hca", .threads = 256 }, .usage = .{ .{ .regs = 48, .static = 4096, .bound = 256 }, .{ .regs = 46, .static = 4096, .bound = 256 }, .{ .regs = 46, .static = 4096, .bound = 256 }, .{ .regs = 64, .static = 4096, .bound = 256 }, .{ .regs = 64, .static = 4096, .bound = 256 } } },
    .{ .launch = .{ .name = "ernie5_5 hca tf_ernie55_vha_gathered", .symbol = "tf_ernie55_vha_gathered", .image = "ernie5_5_hca", .threads = 256 }, .usage = .{ .{ .regs = 50, .static = 4096, .bound = 256 }, .{ .regs = 48, .static = 4096, .bound = 256 }, .{ .regs = 48, .static = 4096, .bound = 256 }, .{ .regs = 64, .static = 4096, .bound = 256 }, .{ .regs = 64, .static = 4096, .bound = 256 } } },
    .{ .launch = .{ .name = "ernie5_5 hca tf_ernie55_vha_gathered_back", .symbol = "tf_ernie55_vha_gathered_back", .image = "ernie5_5_hca", .threads = 256 }, .usage = .{ .{ .regs = 40, .static = 4096, .bound = 256 }, .{ .regs = 48, .static = 4096, .bound = 256 }, .{ .regs = 48, .static = 4096, .bound = 256 }, .{ .regs = 48, .static = 4096, .bound = 256 }, .{ .regs = 48, .static = 4096, .bound = 256 } } },
    .{ .launch = .{ .name = "ernie5_5 hca_attn tf_ernie55_hca_chunks", .symbol = "tf_ernie55_hca_chunks", .image = "ernie5_5_hca_attn", .threads = 256, .dynamic = 83328, .opt_in = true, .min_sm = 80 }, .usage = .{ .{ .regs = 64, .static = 0, .bound = 256 }, .{ .regs = 64, .static = 0, .bound = 256 }, .{ .regs = 64, .static = 0, .bound = 256 }, .{ .regs = 123, .static = 0, .bound = 256 }, .{ .regs = 123, .static = 0, .bound = 256 } } },
    .{ .launch = .{ .name = "ernie5_5 hca tf_ernie55_hca_compress", .symbol = "tf_ernie55_hca_compress", .image = "ernie5_5_hca", .threads = 256 }, .usage = .{ .{ .regs = 32, .static = 32, .bound = 256 }, .{ .regs = 40, .static = 32, .bound = 256 }, .{ .regs = 40, .static = 32, .bound = 256 }, .{ .regs = 40, .static = 32, .bound = 256 }, .{ .regs = 40, .static = 32, .bound = 256 } } },
    .{ .launch = .{ .name = "ernie5_5 mhc tf_ernie55_hc_head", .symbol = "tf_ernie55_hc_head", .image = "ernie5_5_mhc", .threads = 256 }, .usage = .{ .{ .regs = 34, .static = 196, .bound = 256 }, .{ .regs = 40, .static = 196, .bound = 256 }, .{ .regs = 40, .static = 196, .bound = 256 }, .{ .regs = 40, .static = 196, .bound = 256 }, .{ .regs = 40, .static = 196, .bound = 256 } } },
    .{ .launch = .{ .name = "ernie5_5 mhc tf_ernie55_mhc_post", .symbol = "tf_ernie55_mhc_post", .image = "ernie5_5_mhc", .threads = 256 }, .usage = .{ .{ .regs = 48, .static = 0, .bound = 256 }, .{ .regs = 47, .static = 0, .bound = 256 }, .{ .regs = 47, .static = 0, .bound = 256 }, .{ .regs = 48, .static = 0, .bound = 256 }, .{ .regs = 48, .static = 0, .bound = 256 } } },
    .{ .launch = .{ .name = "ernie5_5 index tf_ernie55_index_key", .symbol = "tf_ernie55_index_key", .image = "ernie5_5_index", .threads = 32 }, .usage = .{ .{ .regs = 30, .static = 0, .bound = 32 }, .{ .regs = 34, .static = 0, .bound = 32 }, .{ .regs = 32, .static = 0, .bound = 32 }, .{ .regs = 34, .static = 0, .bound = 32 }, .{ .regs = 34, .static = 0, .bound = 32 } } },
    .{ .launch = .{ .name = "ernie5_5 head tf_ernie55_multimax", .symbol = "tf_ernie55_multimax", .image = "ernie5_5_head", .threads = 256 }, .usage = .{ .{ .regs = 12, .static = 0, .bound = 256 }, .{ .regs = 12, .static = 0, .bound = 256 }, .{ .regs = 12, .static = 0, .bound = 256 }, .{ .regs = 12, .static = 0, .bound = 256 }, .{ .regs = 12, .static = 0, .bound = 256 } } },
    .{ .launch = .{ .name = "ernie5_5 index tf_ernie55_window_merge", .symbol = "tf_ernie55_window_merge", .image = "ernie5_5_index", .threads = 256 }, .usage = .{ .{ .regs = 30, .static = 4, .bound = 256 }, .{ .regs = 30, .static = 4, .bound = 256 }, .{ .regs = 30, .static = 4, .bound = 256 }, .{ .regs = 40, .static = 4, .bound = 256 }, .{ .regs = 40, .static = 4, .bound = 256 } } },
    .{ .launch = .{ .name = "ernie5_5 mhc tf_ernie55_mhc_pre", .symbol = "tf_ernie55_mhc_pre", .image = "ernie5_5_mhc", .threads = 256 }, .usage = .{ .{ .regs = 40, .static = 948, .bound = 256 }, .{ .regs = 40, .static = 948, .bound = 256 }, .{ .regs = 40, .static = 948, .bound = 256 }, .{ .regs = 40, .static = 948, .bound = 256 }, .{ .regs = 40, .static = 948, .bound = 256 } } },
    .{ .launch = .{ .name = "ernie5_5 mhc tf_ernie55_mhc_mix", .symbol = "tf_ernie55_mhc_mix", .image = "ernie5_5_mhc", .threads = 256 }, .usage = .{ .{ .regs = 26, .static = 32, .bound = 256 }, .{ .regs = 26, .static = 32, .bound = 256 }, .{ .regs = 26, .static = 32, .bound = 256 }, .{ .regs = 27, .static = 32, .bound = 256 }, .{ .regs = 27, .static = 32, .bound = 256 } } },
    .{ .launch = .{ .name = "ernie5_5 mhc tf_ernie55_mhc_pre_mixed", .symbol = "tf_ernie55_mhc_pre_mixed", .image = "ernie5_5_mhc", .threads = 256 }, .usage = .{ .{ .regs = 40, .static = 148, .bound = 256 }, .{ .regs = 47, .static = 148, .bound = 256 }, .{ .regs = 47, .static = 148, .bound = 256 }, .{ .regs = 40, .static = 148, .bound = 256 }, .{ .regs = 40, .static = 148, .bound = 256 } } },
    .{ .launch = .{ .name = "ernie5_5 mhc tf_ernie55_mhc_pre_broadcast", .symbol = "tf_ernie55_mhc_pre_broadcast", .image = "ernie5_5_mhc", .threads = 256 }, .usage = .{ .{ .regs = 32, .static = 948, .bound = 256 }, .{ .regs = 40, .static = 948, .bound = 256 }, .{ .regs = 40, .static = 948, .bound = 256 }, .{ .regs = 40, .static = 948, .bound = 256 }, .{ .regs = 40, .static = 948, .bound = 256 } } },
    .{ .launch = .{ .name = "ernie5_5 moe tf_ernie55_route", .symbol = "tf_ernie55_route", .image = "ernie5_5_moe", .threads = 64 }, .usage = .{ .{ .regs = 40, .static = 5272, .bound = 64 }, .{ .regs = 45, .static = 5272, .bound = 64 }, .{ .regs = 45, .static = 5272, .bound = 64 }, .{ .regs = 50, .static = 5272, .bound = 64 }, .{ .regs = 50, .static = 5272, .bound = 64 } } },
    .{ .launch = .{ .name = "ernie5_5 dspark tf_ernie55_dsp_tap", .symbol = "tf_ernie55_dsp_tap", .image = "ernie5_5_dspark", .threads = 256 }, .usage = .{ .{ .regs = 32, .static = 0, .bound = 256 }, .{ .regs = 40, .static = 0, .bound = 256 }, .{ .regs = 40, .static = 0, .bound = 256 }, .{ .regs = 40, .static = 0, .bound = 256 }, .{ .regs = 40, .static = 0, .bound = 256 } } },
    .{ .launch = .{ .name = "ernie5_5 head tf_ernie55_dsp_pick", .symbol = "tf_ernie55_dsp_pick", .image = "ernie5_5_head", .threads = 1024 }, .usage = .{ .{ .regs = 19, .static = 260, .bound = 1024 }, .{ .regs = 18, .static = 260, .bound = 1024 }, .{ .regs = 18, .static = 260, .bound = 1024 }, .{ .regs = 42, .static = 260, .bound = 1024 }, .{ .regs = 52, .static = 260, .bound = 1024 } } },
    .{ .launch = .{ .name = "ernie5_5 head tf_ernie55_dsp_pick_half", .symbol = "tf_ernie55_dsp_pick_half", .image = "ernie5_5_head", .threads = 1024 }, .usage = .{ .{ .regs = 19, .static = 256, .bound = 1024 }, .{ .regs = 18, .static = 256, .bound = 1024 }, .{ .regs = 18, .static = 256, .bound = 1024 }, .{ .regs = 44, .static = 256, .bound = 1024 }, .{ .regs = 52, .static = 256, .bound = 1024 } } },
    .{ .launch = .{ .name = "ernie5_5 head tf_ernie55_dsp_join", .symbol = "tf_ernie55_dsp_join", .image = "ernie5_5_head", .threads = 256 }, .usage = .{ .{ .regs = 18, .static = 4, .bound = 256 }, .{ .regs = 18, .static = 4, .bound = 256 }, .{ .regs = 18, .static = 4, .bound = 256 }, .{ .regs = 16, .static = 4, .bound = 256 }, .{ .regs = 16, .static = 4, .bound = 256 } } },
    .{ .launch = .{ .name = "ernie5_5 index tf_ernie55_hca_lists", .symbol = "tf_ernie55_hca_lists", .image = "ernie5_5_index", .threads = 256 }, .usage = .{ .{ .regs = 26, .static = 0, .bound = 256 }, .{ .regs = 26, .static = 0, .bound = 256 }, .{ .regs = 26, .static = 0, .bound = 256 }, .{ .regs = 34, .static = 0, .bound = 256 }, .{ .regs = 34, .static = 0, .bound = 256 } } },
    .{ .launch = .{ .name = "ernie5_5 moe tf_ernie55_moe_own", .symbol = "tf_ernie55_moe_own", .image = "ernie5_5_moe", .threads = 256 }, .usage = .{ .{ .regs = 10, .static = 0, .bound = 256 }, .{ .regs = 10, .static = 0, .bound = 256 }, .{ .regs = 10, .static = 0, .bound = 256 }, .{ .regs = 12, .static = 0, .bound = 256 }, .{ .regs = 12, .static = 0, .bound = 256 } } },
    .{ .launch = .{ .name = "ernie5_5 moe tf_ernie55_moe_combine", .symbol = "tf_ernie55_moe_combine", .image = "ernie5_5_moe", .threads = 256 }, .usage = .{ .{ .regs = 32, .static = 0, .bound = 256 }, .{ .regs = 38, .static = 0, .bound = 256 }, .{ .regs = 38, .static = 0, .bound = 256 }, .{ .regs = 40, .static = 0, .bound = 256 }, .{ .regs = 40, .static = 0, .bound = 256 } } },
    .{ .launch = .{ .name = "ernie5_5 head tf_ernie55_draw", .symbol = "tf_ernie55_draw", .image = "ernie5_5_head", .threads = 1024 }, .usage = .{ .{ .regs = 16, .static = 260, .bound = 1024 }, .{ .regs = 15, .static = 260, .bound = 1024 }, .{ .regs = 15, .static = 260, .bound = 1024 }, .{ .regs = 40, .static = 260, .bound = 1024 }, .{ .regs = 46, .static = 260, .bound = 1024 } } },
};

test "ERNIE 5.5 CUDA: every launch is in the live registry and fits every SM" {
    const t = @import("std").testing;
    for (cuda) |r| {
        var found: usize = 0;
        for (registry.all_cuda) |active| found += @intFromBool(@import("std").mem.eql(u8, active.launch.name, r.launch.name));
        try t.expectEqual(@as(usize, 1), found);
        try t.expectEqual(@as(usize, 0), try registry.checkCuda(t.allocator, &.{r}, true));
    }
}
