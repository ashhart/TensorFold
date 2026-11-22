//! Assembled runtime libraries match their reviewed source pins.
const std = @import("std");
const ink = @import("inkling2_metal");
const ks = @import("kernel_sources");
fn equal(source: []const u8, bytes: usize, expected: []const u8) !void {
    var hash: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(source, &hash, .{});
    try std.testing.expectEqual(bytes, source.len);
    try std.testing.expectEqualStrings(expected, &std.fmt.bytesToHex(hash, .lower));
}
fn expectConsistentPositionInputs(declaration: []const u8) !void {
    const open = std.mem.indexOfScalar(u8, declaration, '(').?;
    const close = std.mem.indexOf(u8, declaration, ") {").?;
    var params = std.mem.splitScalar(u8, declaration[open + 1 .. close], ',');
    var width: ?u8 = null;
    while (params.next()) |param| {
        const positional = std.mem.indexOf(u8, param, "thread_position_in_") != null or
            std.mem.indexOf(u8, param, "threadgroup_position_in_grid") != null or
            std.mem.indexOf(u8, param, "threads_per_") != null;
        if (!positional) continue;
        const text = std.mem.trim(u8, param, " \n\t");
        const next: u8 = if (std.mem.startsWith(u8, text, "uint2 ")) 2 else if (std.mem.startsWith(u8, text, "uint3 ")) 3 else 1;
        try std.testing.expect(width == null or width.? == next);
        width = next;
    }
}

test "every assembled glue kernel uses one scalar or vector width for positional inputs" {
    var rest = ink.glue;
    while (std.mem.indexOf(u8, rest, "kernel void ")) |start| {
        rest = rest[start + "kernel void ".len ..];
        try expectConsistentPositionInputs(rest);
        if (std.mem.startsWith(u8, rest, "tf_inkling2_cached_ar(")) {
            try std.testing.expectEqual(@as(usize, 0), std.mem.count(u8, ink.glue, "uint t [[thread_position_in_threadgroup]], uint2 at [[threadgroup_position_in_grid]]"));
        }
    }
}
test "every current generated Inkling and LFM2 library matches its reviewed source pins" {
    try equal(ink.attention, 28563, "0969f2367a5955f0215ee82017fe536b85d5b9a5f763942383a4f90d1cda6f60");
    try equal(ink.prompt_attention, 39890, "ce3b2cef772881b9462b1d92eb7cb4cf72d8d8083a3487f161c8e45de35ba6dc");
    try equal(ink.prompt_attention_pre_m5, 39914, "c87dd97c9c163da7e8cd46f771498b1f3976fbe6d0b34d18a12505f4c9b70069");
    try equal(ink.glue, 42623, "0f4564349cd972c641812ab3d1fc71da085b88a045f28c794ecd35ff9718def7");
    try equal(ink.experts, 40741, "5dff5235b0ff5b3c033113043969c3b4d857a9c1751733c5824f6967b0c0db10");
    try equal(ink.experts_units, 75820, "62306b93de9cbfe1ce27ea205762986ae76ca12dbcdc6b18ad65c8e2b322ebc4");
    try equal(ink.experts_mma, 54957, "dd04bd9b6cd695404966f9b182831a35a987fb7db81aaf44ee6c440d231bca86");
    try equal(ink.dense_mma, 5389, "6d0b015dd66035efbd110ae4d8dd690ca677ed9c500a83837aee7269161b334a");
    try equal(ink.dense_tiled, 4324, "cdddebd86d265d9a79fd93b80894266750ca267e7ffeb76c481e6e73ab03c3ee");
    try equal(ink.loop, 18092, "7c721243e573ffd29ae6c3a594a193f760f8ce0672446e0c9b590842a3ef3793");
    try equal(ink.loop_mma, 23241, "bcb090e30b221ce5978dcc9ec28d8b163d1665b264543cfee848cd4ffb95c095");
    try equal(ink.runtime, 7891, "9f3cff7027ad7b6b5229956688ae2f4b5e00af30e0bd1761a94f0c4c81fa7b01");
    try equal(ink.tree, 4183, "03cd2b1384788b46a6de79aacc8edcc854f9a978c81ac3cd2336ae979aab7d69");
    try equal(ink.inkling2_dspark, 34958, "280e181c0ea975da90252417352bd2cbbde2a653951e4e12ecb3dc436b882cb9");
    try equal(ink.inkling2_dspark_units, 21503, "1c9084aefb3891c2388f368469b11ae1f2a683bb66471d3c92c88fb924351ad9");
    try equal(ink.inkling2_dspark_pre_m5, 34982, "ed6e11de7d7f14e4821132f3598c7fee0c63f1b211682726911769b2cd042932");
    try equal(ink.vision, 40124, "f3bccee002e5b0d7572dc25316538b384e397a4f5dba3f4ac99839e434d848c6");
    try equal(ink.inkling2_dflash2, 22370, "74a5e9a2324b5875a754e931243203bf19b426758fe6a2a524c62f6809f96dbd");
    try equal(ink.sample, 10443, "747835e5a84d76d7d838958e2677aa5af62e4ebf2e612520bfc759e967d44c81");
    try equal(ks.inkling2_glue, 27978, "584e06e726d4fc7a74212a04c2cdd3b589b5425871498479ce9597b5d167f65b");
    try equal(ks.inkling2_sample, 10443, "747835e5a84d76d7d838958e2677aa5af62e4ebf2e612520bfc759e967d44c81");
    try equal(ks.lfm2_prompt_masked.source, 16617, "5b5edd3224410f5bebb192cb2781692e21a17baad26be73b8e842f2bee92b0f0");
    try equal(ks.inkling2_runtime, 7891, "9f3cff7027ad7b6b5229956688ae2f4b5e00af30e0bd1761a94f0c4c81fa7b01");
}
