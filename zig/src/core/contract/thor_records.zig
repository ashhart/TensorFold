//! AGX Thor (sm_110) kernel launches: launched on compute capability 11.0 alone (only_sm = 110).
//! On sm_80/86/89/120/121 they are not launched (N/A); on sm_110 limits are checked against the compiled cubins.
const std = @import("std");
const limits = @import("limits.zig");
const registry = @import("registry.zig");
const CudaRecord = registry.CudaRecord;

fn experts(comptime symbol: []const u8, dynamic: u32) CudaRecord {
    return .{ .launch = .{ .name = "thor_experts " ++ symbol, .symbol = symbol, .image = "thor_experts", .threads = 896, .dynamic = dynamic, .opt_in = true, .only_sm = 110 }, .usage = registry.none };
}

fn expertsT(comptime symbol: []const u8, threads: u32, dynamic: u32) CudaRecord {
    return .{ .launch = .{ .name = "thor_experts " ++ symbol, .symbol = symbol, .image = "thor_experts", .threads = threads, .dynamic = dynamic, .opt_in = dynamic > 48 * 1024, .only_sm = 110 }, .usage = registry.none };
}

fn lane(comptime symbol: []const u8) CudaRecord {
    return .{ .launch = .{ .name = "thor_lane " ++ symbol, .symbol = symbol, .image = "thor_lane", .threads = 256, .only_sm = 110 }, .usage = registry.none };
}

fn gdn(comptime symbol: []const u8) CudaRecord {
    return .{ .launch = .{ .name = "thor_gdn " ++ symbol, .symbol = symbol, .image = "thor_gdn", .threads = 384, .dynamic = 222320, .opt_in = true, .only_sm = 110 }, .usage = registry.none };
}

fn gdnPre(comptime symbol: []const u8) CudaRecord {
    return .{ .launch = .{ .name = "thor_gdn " ++ symbol, .symbol = symbol, .image = "thor_gdn", .threads = 128, .only_sm = 110 }, .usage = registry.none };
}

fn hc(comptime symbol: []const u8, threads: u32, dynamic: u32) CudaRecord {
    return .{ .launch = .{ .name = "thor_hc " ++ symbol, .symbol = symbol, .image = "thor_hc", .threads = threads, .dynamic = dynamic, .opt_in = dynamic > 48 * 1024, .only_sm = 110 }, .usage = registry.none };
}

fn sel(comptime symbol: []const u8, threads: u32) CudaRecord {
    return .{ .launch = .{ .name = "thor_select " ++ symbol, .symbol = symbol, .image = "thor_select", .threads = threads, .only_sm = 110 }, .usage = registry.none };
}

fn attn(comptime symbol: []const u8, threads: u32, dynamic: u32) CudaRecord {
    return .{ .launch = .{ .name = "thor_attn " ++ symbol, .symbol = symbol, .image = "thor_attn", .threads = threads, .dynamic = dynamic, .opt_in = true, .only_sm = 110 }, .usage = registry.none };
}

fn scores(comptime symbol: []const u8, dynamic: u32) CudaRecord {
    return .{ .launch = .{ .name = "thor_scores " ++ symbol, .symbol = symbol, .image = "thor_scores", .threads = 320, .dynamic = dynamic, .opt_in = true, .only_sm = 110 }, .usage = registry.none };
}

fn unionPre(comptime symbol: []const u8) CudaRecord {
    return .{ .launch = .{ .name = "thor_union " ++ symbol, .symbol = symbol, .image = "thor_union", .threads = 512, .only_sm = 110 }, .usage = registry.none };
}

pub const cuda = [_]CudaRecord{
    experts("tf_thor_up16_p1", 133120),
    experts("tf_thor_down16_p1", 133120),
    experts("tf_thor_up16_p2", 133120),
    experts("tf_thor_down16_p2", 133120),
    experts("tf_thor_up16_p1_x", 133120),
    experts("tf_thor_down16_p1_x", 133120),
    experts("tf_thor_up16_p1_g", 212992),
    experts("tf_thor_down16_p1_g", 212992),
    experts("tf_thor_up16_p1_m", 133120),
    experts("tf_thor_down16_p1_m", 133120),
    experts("tf_thor_up16_p1_gm", 212992),
    experts("tf_thor_down16_p1_gm", 212992),
    experts("tf_thor_up16_p1_e", 133120),
    experts("tf_thor_down16_p1_e", 133120),
    experts("tf_thor_up16_p1_ge", 212992),
    experts("tf_thor_down16_p1_ge", 212992),
    experts("tf_thor_up16_p1_me", 133120),
    experts("tf_thor_down16_p1_me", 133120),
    experts("tf_thor_up16_p1_gme", 212992),
    experts("tf_thor_down16_p1_gme", 212992),
    experts("tf_thor_up64_p1", 179200),
    experts("tf_thor_down64_p1", 179200),
    experts("tf_thor_up64_p2", 179200),
    experts("tf_thor_down64_p2", 179200),
    experts("tf_thor_up64_p1_x", 179200),
    experts("tf_thor_down64_p1_x", 179200),
    experts("tf_thor_up64_p1_e", 179200),
    experts("tf_thor_down64_p1_e", 179200),
    experts("tf_thor_up64_p1_ea", 179200),
    experts("tf_thor_down64_p1_ea", 179200),
    experts("tf_thor_up64_p1_eb", 208896),
    experts("tf_thor_down64_p1_eb", 208896),
    experts("tf_thor_up64_p1_ek", 208896),
    experts("tf_thor_up64_p1_ekp", 208896),
    experts("tf_thor_down64_p1_ea16", 179200),
    experts("tf_thor_down64_p1_eb16", 208896),
    experts("tf_thor_down64_p1_ea16p", 179200),
    experts("tf_thor_down64_p1_eb16p", 208896),
    expertsT("tf_thor_up_exp", 608, 172032),
    expertsT("tf_thor_down_exp", 608, 204800),
    expertsT("tf_thor_down_exp16", 608, 204800),
    expertsT("tf_thor_quant_nvfp4_rows", 128, 0),
    expertsT("tf_thor_up_w4a4", 768, 227328),
    expertsT("tf_thor_down_w4a4", 480, 184320),
    expertsT("tf_thor_down_w4a4_16", 480, 184320),
    lane("tf_thor_lane_unpack_mxfp8"),
    lane("tf_thor_lane_unpack_bf16"),
    lane("tf_thor_lane_repack_mxfp8"),
    lane("tf_thor_lane_quant_mxfp8"),
    gdn("tf_thor_gdn"),
    gdnPre("tf_thor_gdn_qk"),
    gdn("tf_thor_gdn_trace"),
    gdn("tf_thor_gdn_chain"),
    hc("tf_thor_hc_tile", 256, 0),
    hc("tf_thor_hc_down", 448, 4 * 55296 + 4 * 256 + 16 * 8 + 8),
    hc("tf_thor_hc_upmix", 320, 2 * 49152 + 5 * 8 + 8),
    hc("tf_thor_hc_wb_slices", 256, 0),
    hc("tf_thor_hc_wb_moe", 256, 0),
    hc("tf_thor_hc_wb_moe16", 256, 0),
    hc("tf_thor_hc_y16_widen", 256, 0),
    hc("tf_thor_hc_tile_d8_bf16", 256, 0),
    hc("tf_thor_hc_tile_d8_mx8", 256, 0),
    hc("tf_thor_hc_down_d8", 448, 3 * 67584 + 3 * 256 + 10 * 8 + 8),
    hc("tf_thor_hc_upmix_d8", 320, 2 * 49152 + 7 * 8 + 8),
    hc("tf_thor_hc_wb_slices_d8", 256, 0),
    hc("tf_thor_hc_wb_moe_d8", 256, 0),
    hc("tf_thor_hc_wb_moe16_d8", 256, 0),
    hc("tf_thor_hc_y16_widen_d8", 256, 0),
    sel("tf_thor_select_128_8", 128),
    sel("tf_thor_select_128_16", 128),
    sel("tf_thor_select_256_16", 256),
    sel("tf_thor_select_256_32", 256),
    sel("tf_thor_select_512_32", 512),
    sel("tf_thor_select_512_64", 512),
    attn("tf_thor_attn", 128, 4 * (16 * 528 + 64 * 144) + 16 * 72 * 2 + 4 * 64 * 4),
    attn("tf_thor_union_d8", 512, 2048 * 4 + 2048 * 4 + 16 * 1028 * 4 + 16 * 4),
    attn("tf_thor_attn_tc_d8", 288, (3 + 2) * (64 * 256 * 2) + 2 * (128 * 64 * 2) + 19 * 8 + 16),
    scores("tf_thor_scores", 2 * 256 * 128 + 4 * 2 * 128 * 128 + 13 * 8 + 8),
    unionPre("tf_thor_union"),
};

test "Thor launches count on sm_110 alone and are not launched on release SMs" {
    for (cuda) |r| {
        for (limits.sms, r.usage) |t, u| {
            try std.testing.expectEqual(registry.TargetDecision.not_launched, registry.targetDecision(r, t, u));
        }
        try std.testing.expectEqual(registry.TargetDecision.applicable, registry.targetDecision(r, limits.thor, .{ .regs = 64, .static = 1024, .bound = r.launch.threads }));
    }
    try std.testing.expectEqual(@as(usize, 0), try registry.checkCuda(std.testing.allocator, &cuda, true));
}
