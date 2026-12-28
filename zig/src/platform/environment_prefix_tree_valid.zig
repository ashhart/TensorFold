//! Valid parse cases for the prefix_tree_cow serving ledger's opt-in rows.
const std = @import("std");

pub fn cases(comptime Case: type) @TypeOf(Cases(Case).all) {
    return Cases(Case).all;
}

fn Cases(comptime Case: type) type {
    return struct {
        pub const all = [_]Case{
            .{ .name = "TENSORFOLD_PREFIX_TREE", .raw = "0", .n = 0 },
            .{ .name = "TENSORFOLD_PREFIX_TREE", .raw = "1", .n = 1 },
            .{ .name = "TENSORFOLD_PREFIX_TREE_PAGES", .raw = " 4096 ", .n = 4096 },
        };
    };
}
