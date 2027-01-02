//! Gate 5 measurements from strict HIP code objects, AMDGPU LLVM 21. Only gfx1151 runs these bodies.
const limits = @import("limits.zig");
const Record = @import("hip_records.zig").Record;

fn trap(bound: u32, sgprs: u32) limits.HipUsage {
    return .{ .vgprs = 0, .sgprs = sgprs, .lds = 0, .private = 0, .bound = bound, .wave = 32, .served = false };
}

/// In limits.rdna order: gfx1030, gfx1100, gfx1151 and gfx1201. Non-selected images compile to s_trap.
fn launch(comptime image: []const u8, comptime symbol: []const u8, threads: u32, vgprs: u32, sgprs: u32, lds: u32) Record {
    return .{
        .launch = .{ .name = image ++ " " ++ symbol, .symbol = symbol, .image = image, .threads = threads, .dynamic = 0 },
        .usage = .{
            trap(threads, 0),
            trap(threads, 1),
            .{ .vgprs = vgprs, .sgprs = sgprs, .lds = lds, .private = 0, .bound = threads, .wave = 32 },
            trap(threads, 0),
        },
    };
}

pub const records = [_]Record{
    launch("nemochonk_mxfp4", "nc_router_topk", 32, 66, 32, 0),
    launch("nemochonk_mxfp4", "nc_route_plan", 512, 24, 13, 2176),
    launch("nemochonk_mxfp4", "nc_xp_gather_x", 128, 32, 43, 0),
    launch("nemochonk_mxfp4", "nc_xp_w1", 128, 113, 32, 0),
    launch("nemochonk_mxfp4", "nc_xp_w2", 128, 118, 30, 0),
    launch("nemochonk_mxfp4", "nc_xp_w1_wmma", 256, 119, 64, 16384),
    launch("nemochonk_mxfp4", "nc_xp_w2_wmma", 256, 120, 60, 24576),
    launch("nemochonk_mxfp4", "nc_xp_w1_swiglu", 256, 10, 14, 0),
    launch("nemochonk_mxfp4", "nc_xp_w2_combine", 256, 12, 44, 32),

    launch("nemochonk_dense", "nc_dense_bf16", 128, 111, 58, 0),
    launch("nemochonk_dense", "nc_dense_f32", 128, 111, 58, 0),
    launch("nemochonk_dense", "nc_lm_head", 128, 111, 58, 0),
    launch("nemochonk_dense", "nc_dense_bf16_wmma", 512, 108, 79, 32768),
    launch("nemochonk_dense", "nc_dense_f32_wmma", 512, 94, 75, 32768),
    launch("nemochonk_dense", "nc_rms_norm", 256, 12, 22, 32),
    launch("nemochonk_dense", "nc_embed_wide", 256, 11, 17, 0),
    launch("nemochonk_dense", "nc_wide_read_norm", 256, 41, 43, 64),
    launch("nemochonk_dense", "nc_wide_write_read", 256, 80, 59, 96),
    launch("nemochonk_dense", "nc_wide_write", 256, 15, 22, 0),

    launch("nemochonk_gdp", "tf_nc_gdp_dec", 512, 99, 82, 3088),
    launch("nemochonk_gdp", "tf_nc_gdp_chunk_qkv", 128, 62, 60, 128),
    launch("nemochonk_gdp", "tf_nc_gdp_onorm", 128, 8, 16, 0),
    launch("nemochonk_gdp", "tf_nc_gdp_chunk_wy", 128, 92, 34, 27136),
    launch("nemochonk_gdp", "tf_nc_gdp_chunk_recur", 128, 161, 45, 30720),

    launch("nemochonk_dsa", "tf_nc_dsa_kv_ix_write", 256, 10, 24, 48),
    launch("nemochonk_dsa", "tf_nc_dsa_ix_scores", 128, 116, 48, 0),
    launch("nemochonk_dsa", "tf_nc_dsa_kv_compact", 256, 13, 24, 20480),
    launch("nemochonk_dsa", "tf_nc_dsa_mqa_direct", 256, 74, 29, 8192),
    launch("nemochonk_dsa", "tf_nc_dsa_mqa_prefill", 256, 75, 29, 16384),
    launch("nemochonk_dsa", "tf_nc_dsa_mqa_attend", 256, 74, 34, 8192),
    launch("nemochonk_dsa", "tf_nc_dsa_mqa_merge", 256, 8, 20, 0),
    launch("nemochonk_dsa", "tf_nc_dsa_ix_topk", 256, 19, 43, 1064),
    launch("nemochonk_dsa", "tf_nc_dsa_ix_topk_init", 256, 19, 43, 1064),
    launch("nemochonk_dsa", "tf_nc_dsa_ix_topk_hist", 256, 9, 22, 1024),
    launch("nemochonk_dsa", "tf_nc_dsa_ix_topk_pick", 256, 9, 18, 1024),
    launch("nemochonk_dsa", "tf_nc_dsa_ix_topk_count", 256, 17, 22, 64),
    launch("nemochonk_dsa", "tf_nc_dsa_ix_topk_scatter", 256, 17, 45, 32),
};
