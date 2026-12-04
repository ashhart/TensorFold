//! Pinned main library identities, plus the explicitly rebased DFlash2 libraries.
const std = @import("std");
const ink = @import("inkling2_metal");
const ks = @import("kernel_sources");
fn equal(source: []const u8, bytes: usize, expected: []const u8) !void {
    var hash: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(source, &hash, .{});
    try std.testing.expectEqual(bytes, source.len);
    try std.testing.expectEqualStrings(expected, &std.fmt.bytesToHex(hash, .lower));
}
fn extended(source: []const u8, main_bytes: usize, main_hash: []const u8) !void {
    try std.testing.expectEqual(main_bytes + 7865, source.len);
    try equal(source[0..main_bytes], main_bytes, main_hash);
    try equal(source[main_bytes..], 7865, "44070decd6bce6652ac3139adcfdb2bfef059c16b055d1945cb14acc4914db7c");
}
fn expectConsistentPositionInputs(declaration: []const u8) !void {
    const open = std.mem.indexOfScalar(u8, declaration, '(').?;
    var close = open + 1;
    var depth: usize = 1;
    while (close < declaration.len and depth != 0) : (close += 1) {
        if (declaration[close] == '(') depth += 1;
        if (declaration[close] == ')') depth -= 1;
    }
    try std.testing.expectEqual(@as(usize, 0), depth);
    var params = std.mem.splitScalar(u8, declaration[open + 1 .. close - 1], ',');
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
    rest = ink.glue;
    while (std.mem.indexOf(u8, rest, "[[kernel,")) |start| {
        const at = std.mem.indexOfPos(u8, rest, start, "void ").?;
        rest = rest[at + "void ".len ..];
        try expectConsistentPositionInputs(rest);
    }
}
test "position widths cover prototypes and multiline definitions and refuse mixed vectors" {
    try expectConsistentPositionInputs("prototype(uint3, uint, uint);");
    try expectConsistentPositionInputs("templated(uint3 g [[threadgroup_position_in_grid]], uint3 p [[thread_position_in_grid]])\n{}");
    try std.testing.expectError(error.TestUnexpectedResult, expectConsistentPositionInputs("bad(uint3 g [[threadgroup_position_in_grid]], uint2 p [[thread_position_in_grid]]) {}"));
}
test "unchanged libraries and old prompt prefixes equal main; new depth suffix is pinned" {
    try equal(ink.attention, 28563, "0969f2367a5955f0215ee82017fe536b85d5b9a5f763942383a4f90d1cda6f60");
    try extended(ink.prompt_attention, 39462, "7b0b4ae1ff79d5c59d11c1805e7f87ab74a3daf77828b44b517450b46603acfa");
    try extended(ink.prompt_attention_pre_m5, 39486, "7feed44fa0e99da0576712e381e5bc999bef362923ebe8f255813a3c45420596");
    try equal(ink.glue, 47218, "95a35aec011522752bffc2d682180591db1b7927223036e742bf2cc13a248b04");
    try equal(ink.experts, 40741, "5dff5235b0ff5b3c033113043969c3b4d857a9c1751733c5824f6967b0c0db10");
    try equal(ink.experts_mma, 54957, "dd04bd9b6cd695404966f9b182831a35a987fb7db81aaf44ee6c440d231bca86");
    try equal(ink.dense_mma, 5389, "6d0b015dd66035efbd110ae4d8dd690ca677ed9c500a83837aee7269161b334a");
    try equal(ink.dense_tiled, 4324, "cdddebd86d265d9a79fd93b80894266750ca267e7ffeb76c481e6e73ab03c3ee");
    try equal(ink.loop, 18092, "7c721243e573ffd29ae6c3a594a193f760f8ce0672446e0c9b590842a3ef3793");
    try equal(ink.loop_mma, 23241, "bcb090e30b221ce5978dcc9ec28d8b163d1665b264543cfee848cd4ffb95c095");
    try equal(ink.runtime, 7891, "9f3cff7027ad7b6b5229956688ae2f4b5e00af30e0bd1761a94f0c4c81fa7b01");
    try equal(ink.tree, 4183, "03cd2b1384788b46a6de79aacc8edcc854f9a978c81ac3cd2336ae979aab7d69");
    try equal(ink.inkling2_dspark, 34958, "280e181c0ea975da90252417352bd2cbbde2a653951e4e12ecb3dc436b882cb9");
    try equal(ink.inkling2_dspark_pre_m5, 34982, "ed6e11de7d7f14e4821132f3598c7fee0c63f1b211682726911769b2cd042932");
    try equal(ink.vision, 40124, "f3bccee002e5b0d7572dc25316538b384e397a4f5dba3f4ac99839e434d848c6");
    try equal(ink.inkling2_dflash2, 24617, "97ecd25c5c6cddb4434b5ee3659d7350b912a7c196eb3c3c15dbbd62aee53026");
    try equal(ink.inkling2_dflash2_fast, 18466, "9e0e807660a4fb1c2be258f7681beddf839f719f9a5f1ff1011dfd4d735910e7");
    try std.testing.expectEqualStrings(ks.inkling2.inkling2_dflash2_fast, ink.inkling2_dflash2_fast);
    try equal(ink.inkling2_dflash2_fast_pre_m5, 18490, "64ae54458a4296a30c3c1c3d16e0efc41069ac25c98bf5320a32a0d793ac4ccd");
    try std.testing.expectEqualStrings(ks.inkling2.inkling2_dflash2_fast_pre_m5, ink.inkling2_dflash2_fast_pre_m5);
    try equal(ink.sample, 10443, "747835e5a84d76d7d838958e2677aa5af62e4ebf2e612520bfc759e967d44c81");
    try equal(ks.inkling2_glue, 26731, "93ef5c160698f9d4faa17efe377c6c4370ea7b52ec1fda8ed7c4f6edfb0c9627");
    try equal(ks.inkling2_sample, 10443, "747835e5a84d76d7d838958e2677aa5af62e4ebf2e612520bfc759e967d44c81");
    try equal(ks.lfm2_prompt_masked.source, 16617, "5b5edd3224410f5bebb192cb2781692e21a17baad26be73b8e842f2bee92b0f0");
    try equal(ks.inkling2_runtime, 7891, "9f3cff7027ad7b6b5229956688ae2f4b5e00af30e0bd1761a94f0c4c81fa7b01");
}
