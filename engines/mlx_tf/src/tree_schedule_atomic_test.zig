const std = @import("std");
const tree = @import("tree_steps.zig");

test "FX114 exhausted tree slots preserve the entire output buffer" {
    const parents = [_]i32{ -1, 0, 0, 1, 1, 3, 3, 5, 5, 7, 7, 9, 9, 11, 11, 13, 13, 15, 15, 17, 17 };
    var output: [128]u32 = @splat(0xDEADBEEF);
    try std.testing.expectError(error.TooManyBranchSlots, tree.compileTreeSteps(&parents, &output));
    for (output) |word| try std.testing.expectEqual(@as(u32, 0xDEADBEEF), word);
}

test "FX114 successful tree schedules retain exact packed words and trailing guards" {
    var output: [5]u32 = @splat(0xDEADBEEF);
    try std.testing.expectEqual(@as(u32, 0), try tree.compileTreeSteps(&.{ -1, 0, 1 }, &output));
    try std.testing.expectEqualSlices(u32, &.{ 0, 1, 2, 0xDEADBEEF, 0xDEADBEEF }, &output);
    try std.testing.expectEqual(@as(u32, 1), try tree.compileTreeSteps(&.{ -1, 0, 0 }, &output));
    try std.testing.expectEqualSlices(u32, &.{ 0x01000000, 1, 0x00010002, 0xDEADBEEF, 0xDEADBEEF }, &output);
    const saved = output;
    try std.testing.expectError(error.BadParent, tree.compileTreeSteps(&.{ -1, 3 }, &output));
    try std.testing.expectEqualSlices(u32, &saved, &output);
    try std.testing.expectError(error.StepsTooSmall, tree.compileTreeSteps(&.{ -1, 0 }, output[0..1]));
    try std.testing.expectEqualSlices(u32, &saved, &output);
}
