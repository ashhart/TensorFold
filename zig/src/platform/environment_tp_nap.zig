//! The TF_FLASHNEXT_TP_HOST_NAP rule and its valid-value rows, separate from the main environment table.
pub fn rules(comptime Rule: type) @TypeOf(Rules(Rule).all) {
    return Rules(Rule).all;
}

fn Rules(comptime Rule: type) type {
    return struct {
        const all = [_]Rule{
            .{ .name = "TF_FLASHNEXT_TP_HOST_NAP", .scope = .metal, .kind = .flag, .blank_default = false, .forms = "0 or 1 (default 0; 1: the Flash Next TP pair's idle request waits nap up to 1 ms and its step spins 1 ms; tokens unchanged)" },
        };
    };
}

pub fn cases(comptime Case: type) []const Case {
    return &.{
        .{ .name = "TF_FLASHNEXT_TP_HOST_NAP", .raw = "0", .n = 0 },
        .{ .name = "TF_FLASHNEXT_TP_HOST_NAP", .raw = "1", .n = 1 },
    };
}
