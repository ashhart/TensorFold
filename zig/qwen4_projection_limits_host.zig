//! Declaration-only checks for every newly registered projection launch.
const std = @import("std");
const wo = @import("src/core/weight_only.zig");
const records = @import("src/core/contract/weight_only_fast_records.zig");
test {
    _ = records;
    _ = @import("src/core/contract/projection_tile_records.zig");
}
test "weight-only fast limits: the launch records name every fast and argmax kind in order" {
    try std.testing.expectEqual(records.fast_kinds.len, wo.fast_kind_count);
    for (std.enums.values(wo.FastKind), records.fast_kinds) |kind, name|
        try std.testing.expectEqualStrings(@tagName(kind), name);
    try std.testing.expectEqual(records.argmax_kinds.len, wo.argmax_kind_count);
    for (std.enums.values(wo.ArgmaxKind), records.argmax_kinds) |kind, name|
        try std.testing.expectEqualStrings(@tagName(kind), name);
}
