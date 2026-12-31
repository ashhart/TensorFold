//! Flash Next TP rules (TF_FLASHNEXT_TP_HOST_NAP, TF_FLASHNEXT_TP_SHARED_DRAWS, TF_FLASHNEXT_TP_SHARED_MTP).
pub fn rules(comptime Rule: type) @TypeOf(Rules(Rule).all) {
    return Rules(Rule).all;
}

fn Rules(comptime Rule: type) type {
    return struct {
        const all = [_]Rule{
            .{ .name = "TF_FLASHNEXT_TP_HOST_NAP", .scope = .metal, .kind = .flag, .blank_default = false, .forms = "0 or 1 (default 0; 1: the Flash Next TP pair's idle request waits nap up to 1 ms and its step spins 1 ms; tokens unchanged)" },
            .{ .name = "TF_FLASHNEXT_TP_SHARED_DRAWS", .scope = .flashnext, .kind = .flag, .blank_default = false, .forms = "0 or 1 (default 0; 1: at CUDA TP=2 rank 0 draws a shared verify group's rows at once from the pass's scores)" },
            .{ .name = "TF_FLASHNEXT_TP_SHARED_MTP", .scope = .flashnext, .kind = .flag, .blank_default = false, .forms = "0 or 1 (default 0; 1: at CUDA TP=2 with multiple lanes, retain Flash Next's untimed shared MTP drafting policy)" },
        };
    };
}

pub fn cases(comptime Case: type) []const Case {
    return &.{
        .{ .name = "TF_FLASHNEXT_TP_HOST_NAP", .raw = "0", .n = 0 },
        .{ .name = "TF_FLASHNEXT_TP_HOST_NAP", .raw = "1", .n = 1 },
        .{ .name = "TF_FLASHNEXT_TP_SHARED_DRAWS", .raw = "0", .n = 0 },
        .{ .name = "TF_FLASHNEXT_TP_SHARED_DRAWS", .raw = "1", .n = 1 },
        .{ .name = "TF_FLASHNEXT_TP_SHARED_MTP", .raw = "0", .n = 0 },
        .{ .name = "TF_FLASHNEXT_TP_SHARED_MTP", .raw = "1", .n = 1 },
    };
}
