//! The Kolibri-1 layer tests' input guards without a GPU: a short IDs fixture and a stray token ID are refused by name.
const std = @import("std");
const layer = @import("kolibri_layer_tests.zig");
const ref = @import("kolibri_ref.zig");
const t = std.testing;

fn fixture(comptime n: usize) [n]u32 {
    var ids: [n]u32 = undefined;
    for (&ids, 0..) |*v, i| v.* = @intCast(1000 + i % 30000);
    return ids;
}

test "kolibri ids: the reference cases read 2,100 IDs, so a 2,048-ID fixture is refused and a 2,100-ID one passes" {
    try t.expectEqual(@as(usize, 2100), layer.referenceNeeds());
    const short = fixture(2048);
    const enough = fixture(2100);
    try expectShort(layer.needIds(&short, layer.referenceNeeds()));
    try layer.needIds(&enough, layer.referenceNeeds());
    // the layers command reads its window's 1,200 rows and the full layer's 3,000 from the start
    try expectShort(layer.needIds(&enough, @max(layer.window_rows, layer.reach_rows)));
    try layer.needIds(&fixture(3000), @max(layer.window_rows, layer.reach_rows));
}

test "kolibri ids: every token must name an embedding row, by the vocabulary and by the mapped tensor" {
    const hidden = 8;
    try ref.checkTokens(&.{ 0, 5, 99 }, 100, 100 * 2 * hidden, hidden);
    try t.expectError(error.KolibriTokenPastVocab, ref.checkTokens(&.{ 0, 100 }, 100, 100 * 2 * hidden, hidden));
    // a mapped embedding shorter than the vocabulary bounds the IDs too
    try t.expectError(error.KolibriTokenPastVocab, ref.checkTokens(&.{60}, 100, 50 * 2 * hidden, hidden));
}

fn unguarded(ids: []const u32, needs: usize) error{KolibriIdsTooShort}!void {
    _ = ids;
    _ = needs;
}

test "kolibri ids control: with the guard removed, the 2,048-ID refusal goes red" {
    const short = fixture(2048);
    try t.expectError(error.TestExpectedError, expectShort(unguarded(&short, layer.referenceNeeds())));
}

fn expectShort(result: anyerror!void) !void {
    if (result) |_| {
        return error.TestExpectedError;
    } else |err| try t.expectEqual(error.KolibriIdsTooShort, err);
}
