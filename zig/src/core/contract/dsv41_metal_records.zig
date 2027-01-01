//! DeepSeek V4.1's Metal launches: the family's record modules chained, so registry.zig stays one screen per family.
const M = @import("limits.zig").MetalLaunch;

const oqh = [_]M{
    .{ .name = "dsv41 oqh dense dense16 tf_dsv41_oqh_dense16", .threads = 256, .tg_memory = 16384, .reserved = 256 },
    .{ .name = "dsv41 oqh wide tf_dsv41_oqh_wide", .threads = 256, .tg_memory = 16384, .reserved = 256 },
    .{ .name = "dsv41 oqh tile plan tf_dsv41_oqh_tiles", .threads = 512, .tg_memory = 7696, .reserved = 512 },
    .{ .name = "dsv41 oqh routed tile tf_dsv41_oqh_tile", .threads = 256, .tg_memory = 16384, .reserved = 256 },
    .{ .name = "dsv41 oqh rotate tf_dsv41_oqh_rotate", .threads = 256, .tg_memory = 4096, .reserved = 256 },
    .{ .name = "dsv41 oqh four rows tf_dsv41_oqh_quad", .threads = 256, .tg_memory = 16384, .reserved = 256 },
    .{ .name = "dsv41 oqh dense and routed tf_dsv41_oqh", .threads = 256, .tg_memory = 16384, .reserved = 256 },
    .{ .name = "dsv41 oqh paired dense tf_dsv41_oqh_pair", .threads = 256, .tg_memory = 32768, .reserved = 256 },
    .{ .name = "dsv41 oqh clipped activation tf_dsv41_oqh_act", .threads = 128, .tg_memory = 0, .reserved = 128 },
    .{ .name = "dsv41 oqh expert sum tf_dsv41_oqh_sum", .threads = 128, .tg_memory = 0, .reserved = 128 },
    .{ .name = "dsv41 oqh auxiliary tf_dsv41_oqh_aux", .threads = 32, .tg_memory = 0, .reserved = 32 },
};

const head = oqh ++ @import("dsv41_fp8_records.zig").records ++ @import("dsv41_fp8_mma_records.zig").records ++
    @import("dsv41_fp8_tile_records.zig").records ++
    @import("dsv41_topk512_records.zig").records ++ @import("dsv41_attn_records.zig").records ++
    @import("dsv41_experts_records.zig").records ++ @import("dsv41_index_records.zig").records ++
    @import("dsv41_engram_records.zig").records ++ @import("dsv41_glue_records.zig").records ++
    @import("dsv41_compress_records.zig").records ++ @import("dsv41_cand_records.zig").records ++
    @import("dsv41_xmma_records.zig").records ++ @import("dsv41_mv_records.zig").records ++
    @import("dsv41_mv_mma_records.zig").records ++ @import("dsv41_x3_records.zig").records ++
    @import("dsv41_hc_records.zig").records;

pub const records = head ++ @import("dsv41_fold_records.zig").records ++ @import("dsv41_glue_tmp_records.zig").records ++
    @import("dsv41_fused_records.zig").records ++ @import("dsv41_route_records.zig").records ++
    @import("dsv41_dspark_records.zig").records ++
    @import("dsv41_vision_records.zig").records ++ @import("dsv41_exl3_records.zig").records ++
    @import("dsv41_exl3_rows_records.zig").records ++ @import("dsv41_exl3_fast_records.zig").records ++
    @import("dsv41_exl3_tensorops_records.zig").records ++
    @import("dsv41_exl3_fast_decode_records.zig").records ++
    @import("dsv41_exl3_exact_records.zig").records ++
    @import("dsv41_ozaki_records.zig").records ++
    @import("dsv41_exl3_round_records.zig").records;
