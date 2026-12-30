//! #11577: MXFP4/FP8 experts, FP8 tiles, the prompt indexer and prompt rows run 805796615's code and dispatch.
const std = @import("std");
const sources = @import("kernel_sources");

const has = struct {
    fn in(src: []const u8, needle: []const u8) bool {
        return std.mem.indexOf(u8, src, needle) != null;
    }
}.in;

const moe = @embedFile("moe.zig");
const fast = @embedFile("prompt_layer_fast.zig");
const prompt_layer = @embedFile("prompt_layer.zig");
const xdec = @embedFile("experts_mxfp4_dec.zig");
const xnax = @embedFile("experts_mxfp4_nax.zig");
const mma = @embedFile("fp8_mma.zig");
const forward = @embedFile("forward.zig");
const prompt = @embedFile("prompt.zig");
const boot = @import("boot.zig");
const unpack = @import("xnax_unpack_test.zig");

/// SHA-256 of a kernel's code lines (no `//` line) on 805796615: #11525 reordered bodies no call-site needle sees.
fn sameAsReference(text: []const u8, want: *const [64]u8) !void {
    var h: std.crypto.hash.sha2.Sha256 = .init(.{});
    var lines = std.mem.splitScalar(u8, text, '\n');
    while (lines.next()) |line| if (!std.mem.startsWith(u8, std.mem.trimStart(u8, line, " \t"), "//")) {
        h.update(line);
        h.update("\n");
    };
    try std.testing.expectEqualStrings(want, &std.fmt.bytesToHex(h.finalResult(), .lower));
}

test "#11577 MXFP4/FP8: xdec, xnax and fp8_mma run 805796615's kernel code, byte for byte but proven 0-ULP xdec/xnax" {
    try sameAsReference(sources.dsv41.xdec, "048d2aa63389d789aceb9c5dceb58e2fd8d886d1a3ab22dfe26d91612d4ca991");
    try sameAsReference(sources.dsv41.xnax, "619fd2a732a0f53f956cde85095802be4e79dd27366a0de4e55f36debcc51c91");
    // the shift-only unpack put back to xnax_fp4_pair is 805796615's xnax again (xnax_unpack_test: the same bits)
    const back = try std.mem.replaceOwned(u8, std.testing.allocator, sources.dsv41.xnax, unpack.shift_unpack, unpack.pair_unpack);
    defer std.testing.allocator.free(back);
    try sameAsReference(back, "47a0355f4526767b388057e6274935d312a510bcfe8daafd77174880bb60cc4f");
    try sameAsReference(sources.dsv41.fp8_mma, "eb912f36e5a0db70ec6c4e0163345099a37fc7635158879235db429549b68881");
    try std.testing.expect(!@hasDecl(sources.dsv41, "fp8_mma_dual"));
}

test "#11577 MXFP4/FP8: 805796615's xdec, xnax and 128-row FP8 dispatch, and no xdec on the unplanned decode" {
    try std.testing.expect(has(xdec, "tierOf(c.rows)") and !has(xdec, "down_threads"));
    try std.testing.expectEqual(@as(usize, 2), std.mem.count(u8, xdec, "if (c.rows > 16) {"));
    try std.testing.expectEqual(@as(usize, 1), std.mem.count(u8, moe, "pipelines.xdec.encodeUp("));
    try std.testing.expectEqual(@as(usize, 2), std.mem.count(u8, moe, "ex.upCoded("));
    try std.testing.expect(has(xnax, "pub const threads: u32 = 256;") and !has(xnax, "small_tile_rows"));
    try std.testing.expect(!has(prompt_layer, "R * K >= 128") and !has(fast, "R * x.c.topk >= 128"));
    try std.testing.expect(has(mma, "(c.rows + 127) / 128, 1), mtl.Size.of(256, 1, 1)"));
    try std.testing.expect(has(mma, "(c.rows + 127) / 128, batch), mtl.Size.of(256, 1, 1)"));
    try std.testing.expect(!has(mma, "encodeDual") and !has(mma, "dual_bf16"));
    try std.testing.expect(!has(fast, "mma.encodeDual("));
}

test "#11577 prompt indexer: 805796615's library, bf16 Q and the ordered head sum, not the INT8 fma head fold" {
    const src = sources.dsv41.index;
    try sameAsReference(src, "816e3121028b69231ea8812cbbedd8ad55fdf4562cd4407e8602cb3598061c08");
    try std.testing.expect(has(src, "tf_dsv41_ix_unpack_q_bf16") and has(src, "tf_dsv41_ix_scores_nax_direct_128"));
    try std.testing.expect(!has(src, "tf_dsv41_ix_scores_nax_i8_32x32") and !has(src, "tf_dsv41_ix_unpack_q_i8"));
    try std.testing.expect(!has(fast, "q_i8") and !has(fast, "use_big"));
}

test "#11577 FP8 decode: shared w1/w3 by projBatch, the Engram wkv on the tile or row kernel, no projDual" {
    try std.testing.expect(!has(moe, "x.projDual("));
    try std.testing.expect(!has(forward, "x.proj(e, b.emb, w.wkv"));
}

test "#11577 prompt rows: 805796615's chunks (8192 at most by default) and seg 30 first runs with no 4096 floor" {
    const gib: u64 = 1 << 30;
    for ([_]u32{ 4096, 8192, 16384, 262144 }) |limit| for ([_]u64{ 64 * gib, 384 * gib, 512 * gib }) |ram| {
        const pc = boot.defaultPromptChunk(true, ram, limit);
        try std.testing.expect(pc.chunk <= 8192 and pc.seg == 30);
    };
    try std.testing.expect(!has(prompt, "m = 4096"));
}
