//! The production staging helper, with independent full-tile/tail words and no CUDA SDK or device.
const std = @import("std");

extern "c" fn rowdot_stage_loads() c_int;
extern "c" fn rowdot_stage_empty() c_int;

test "rowdot staging preserves every input and weight word through three lookahead tiles" {
    try std.testing.expectEqual(@as(c_int, 0), rowdot_stage_loads());
}

test "rowdot staging never reads absent next tiles, empty K or fully masked rows" {
    try std.testing.expectEqual(@as(c_int, 0), rowdot_stage_empty());
}

test "rowdot staging retains the frozen tile baseline and unrelated prompt tail bytes" {
    const source = @embedFile("kernels/cuda/inkling2/rows.cu");
    const split = std.mem.indexOf(u8, source, "#include \"rowdot_stage.cuh\"").?;
    const tail = std.mem.indexOf(u8, source, "// A warp a (row, 128-column block)").?;
    const hex = std.fmt.bytesToHex;
    var digest: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(source[0..split], &digest, .{});
    try std.testing.expectEqualStrings("91d5c1084e152ffa7e57d3ec15d8b6e2ff6a588cbea558bc86f86a0a7f1634e6", &hex(digest, .lower));
    std.crypto.hash.sha2.Sha256.hash(source[tail..], &digest, .{});
    try std.testing.expectEqualStrings("539e71a10dd484aeb05faacba80beaa123424e4d35c19fb0237611d9844f17de", &hex(digest, .lower));
}
