const std = @import("std");
const Rule = @import("environment.zig").Rule;

pub const rules = [_]Rule{
    .{ .name = "TF_NEMOCHONK_MOE_COMPACT", .scope = .metal, .kind = .flag, .forms = "0 or 1 (default 0; 1 enables experimental c4x2 Metal expert storage compaction, which may change tokens)" },
    .{ .name = "TF_NEMOCHONK_MTP", .scope = .metal, .also = .cuda, .kind = .flag, .forms = "0 or 1 (default 1 when MTP weights exist)" },
    .{ .name = "TF_NEMOCHONK_PRIVATE_EXPERTS", .scope = .metal, .kind = .flag, .forms = "0 or 1 (default 1 when host RAM >= 128 GiB)" },
    .{ .name = "TF_NEMOCHONK_GRAPHS", .scope = .cuda, .kind = .flag, .forms = "0 or 1 (default 1)" },
    .{ .name = "TF_NEMOCHONK_TP_GRAPHS", .scope = .cuda, .kind = .flag, .forms = "0 or 1 (default 1; CUDA TP=2 graph capture and replay)" },
    .{ .name = "TF_NEMOCHONK_SHORTLIST", .scope = .cuda, .kind = .flag, .forms = "0 or 1 (default 1)" },
    .{ .name = "TF_NEMOCHONK_DFLASH2_SHORTLIST", .scope = .metal, .kind = .flag, .forms = "0 or 1 (default 1; uses exact BF16 ASCII_64K shortlist inside DFlash2 drafter only)" },
    .{ .name = "TF_NEMOCHONK_DFLASH2_LBF11_NAX", .scope = .metal, .kind = .flag, .forms = "0 or 1 (default 1; uses bit-exact Metal 4 LBF11 NAX for 6..16-row DFlash2 projections)" },
    .{ .name = "TF_NEMOCHONK_DFLASH2_TREE", .scope = .metal, .kind = .flag, .forms = "0 or 1 (default 1; 0 forces linear chain DFlash2)" },
    .{ .name = "TF_NEMOCHONK_DFLASH2_RAW_TAP", .scope = .metal, .kind = .flag, .forms = "0 or 1 (default auto from drafter config; 1 forces un-normalized wide_residual_readout taps)" },
    .{ .name = "TF_NEMOCHONK_ADAPTIVE_TOPK", .scope = .cuda, .kind = .flag, .forms = "0 or 1 (default 0, L8 fold of routed tails beyond the first two and last blocks)" },
    .{ .name = "TF_ROCE_MAX_KB", .scope = .cuda, .kind = .u32, .min = 1, .max = std.math.maxInt(u32) / 1024, .forms = "a whole KiB cap from 1 to 4194303 (default 4096; largest per-rank gather carried by RoCE)" },
    .{ .name = "TF_NEMOCHONK_IX_MMA_LONG_CTX", .scope = .cuda, .kind = .flag, .forms = "0 or 1 (default 0; 1 raises DSA indexer score scratch above 512K context to >=16 rows for MMA, which may change score bits)" },
};

pub fn cases(comptime Case: type) []const Case {
    return &.{
        .{ .name = "TF_NEMOCHONK_MOE_COMPACT", .raw = "0", .n = 0 },
        .{ .name = "TF_NEMOCHONK_MOE_COMPACT", .raw = "1", .n = 1 },
        .{ .name = "TF_NEMOCHONK_MTP", .raw = "0", .n = 0 },
        .{ .name = "TF_NEMOCHONK_MTP", .raw = "1", .n = 1 },
        .{ .name = "TF_NEMOCHONK_PRIVATE_EXPERTS", .raw = "0", .n = 0 },
        .{ .name = "TF_NEMOCHONK_PRIVATE_EXPERTS", .raw = "1", .n = 1 },
        .{ .name = "TF_NEMOCHONK_GRAPHS", .raw = "0", .n = 0 },
        .{ .name = "TF_NEMOCHONK_GRAPHS", .raw = "1", .n = 1 },
        .{ .name = "TF_NEMOCHONK_TP_GRAPHS", .raw = "0", .n = 0 },
        .{ .name = "TF_NEMOCHONK_TP_GRAPHS", .raw = "1", .n = 1 },
        .{ .name = "TF_NEMOCHONK_SHORTLIST", .raw = "0", .n = 0 },
        .{ .name = "TF_NEMOCHONK_SHORTLIST", .raw = "1", .n = 1 },
        .{ .name = "TF_NEMOCHONK_DFLASH2_SHORTLIST", .raw = "0", .n = 0 },
        .{ .name = "TF_NEMOCHONK_DFLASH2_SHORTLIST", .raw = "1", .n = 1 },
        .{ .name = "TF_NEMOCHONK_DFLASH2_LBF11_NAX", .raw = "0", .n = 0 },
        .{ .name = "TF_NEMOCHONK_DFLASH2_LBF11_NAX", .raw = "1", .n = 1 },
        .{ .name = "TF_NEMOCHONK_DFLASH2_TREE", .raw = "0", .n = 0 },
        .{ .name = "TF_NEMOCHONK_DFLASH2_TREE", .raw = "1", .n = 1 },
        .{ .name = "TF_NEMOCHONK_DFLASH2_RAW_TAP", .raw = "0", .n = 0 },
        .{ .name = "TF_NEMOCHONK_DFLASH2_RAW_TAP", .raw = "1", .n = 1 },
        .{ .name = "TF_NEMOCHONK_ADAPTIVE_TOPK", .raw = "0", .n = 0 },
        .{ .name = "TF_NEMOCHONK_ADAPTIVE_TOPK", .raw = "1", .n = 1 },
        .{ .name = "TF_ROCE_MAX_KB", .raw = "1", .n = 1 },
        .{ .name = "TF_ROCE_MAX_KB", .raw = "4096", .n = 4096 },
        .{ .name = "TF_ROCE_MAX_KB", .raw = "4194303", .n = 4194303 },
        .{ .name = "TF_NEMOCHONK_IX_MMA_LONG_CTX", .raw = "0", .n = 0 },
        .{ .name = "TF_NEMOCHONK_IX_MMA_LONG_CTX", .raw = "1", .n = 1 },
    };
}
