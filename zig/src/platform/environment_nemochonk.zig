//! NemoChonk registry rows and valid cases, split from environment.zig to keep it under 600 lines.
const Rule = @import("environment.zig").Rule;

pub const rules = [_]Rule{
    .{ .name = "TF_NEMOCHONK_MTP", .scope = .metal, .also = .cuda, .kind = .flag, .forms = "0 or 1 (default 1 when MTP weights exist)" },
    .{ .name = "TF_NEMOCHONK_PRIVATE_EXPERTS", .scope = .metal, .kind = .flag, .forms = "0 or 1 (default 1 when host RAM >= 128 GiB)" },
    .{ .name = "TF_NEMOCHONK_GRAPHS", .scope = .cuda, .kind = .flag, .forms = "0 or 1 (default 1)" },
    .{ .name = "TF_NEMOCHONK_SHORTLIST", .scope = .cuda, .kind = .flag, .forms = "0 or 1 (default 1)" },
    .{ .name = "TF_NEMOCHONK_ADAPTIVE_TOPK", .scope = .cuda, .kind = .flag, .forms = "0 or 1 (default 0, L8 fold of routed tails beyond the first two and last blocks)" },
};

pub fn cases(comptime Case: type) []const Case {
    return &.{
        .{ .name = "TF_NEMOCHONK_MTP", .raw = "0", .n = 0 },
        .{ .name = "TF_NEMOCHONK_MTP", .raw = "1", .n = 1 },
        .{ .name = "TF_NEMOCHONK_PRIVATE_EXPERTS", .raw = "0", .n = 0 },
        .{ .name = "TF_NEMOCHONK_PRIVATE_EXPERTS", .raw = "1", .n = 1 },
        .{ .name = "TF_NEMOCHONK_GRAPHS", .raw = "0", .n = 0 },
        .{ .name = "TF_NEMOCHONK_GRAPHS", .raw = "1", .n = 1 },
        .{ .name = "TF_NEMOCHONK_SHORTLIST", .raw = "0", .n = 0 },
        .{ .name = "TF_NEMOCHONK_SHORTLIST", .raw = "1", .n = 1 },
        .{ .name = "TF_NEMOCHONK_ADAPTIVE_TOPK", .raw = "0", .n = 0 },
        .{ .name = "TF_NEMOCHONK_ADAPTIVE_TOPK", .raw = "1", .n = 1 },
    };
}
