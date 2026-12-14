//! Independent byte identity receipt for the reviewed assembled libraries.
const std = @import("std");
const ink = @import("inkling2_metal");
const ks = @import("kernel_sources");
const phase_owner = @import("inkling2_phase_owners_host.zig");
fn equal(source: []const u8, bytes: usize, expected: []const u8) !void {
    var hash: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(source, &hash, .{});
    try std.testing.expectEqual(bytes, source.len);
    try std.testing.expectEqualStrings(expected, &std.fmt.bytesToHex(hash, .lower));
}
fn extendedWith(source: []const u8, main_bytes: usize, main_hash: []const u8, add_bytes: usize, add_hash: []const u8) !void {
    try std.testing.expectEqual(main_bytes + add_bytes, source.len);
    try equal(source[0..main_bytes], main_bytes, main_hash);
    try equal(source[main_bytes..], add_bytes, add_hash);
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

fn librarySpan(source: []const u8, start: []const u8, end: []const u8) ![]const u8 {
    const first = std.mem.indexOf(u8, source, start) orelse return error.MetalSourceMissing;
    const last = std.mem.indexOfPos(u8, source, first + start.len, end) orelse return error.MetalSourceMissing;
    return source[first..last];
}

test "assembled loop gates keep storage in kernel scope and position inputs in one vector form" {
    const helper = try librarySpan(ink.loop, "inline void ink_loop_gates(", "[[max_total_threads_per_threadgroup(256)]]\nkernel void tf_inkling2_loop_gates(");
    var lines = std.mem.splitScalar(u8, helper, '\n');
    while (lines.next()) |raw| {
        const line = std.mem.trim(u8, raw, " \t");
        const array = std.mem.startsWith(u8, line, "threadgroup ") and std.mem.indexOfScalar(u8, line, '[') != null;
        try std.testing.expect(!array);
    }
    for ([_][]const u8{ "threadgroup float* sums", "threadgroup float* inverse", "threadgroup float4* zeta4", "threadgroup uint4* normalized_words" }) |parameter| {
        try std.testing.expect(std.mem.indexOf(u8, helper, parameter) != null);
    }
    const single = try librarySpan(ink.loop, "kernel void tf_inkling2_loop_gates(", "[[max_total_threads_per_threadgroup(256)]]\nkernel void tf_inkling2_loop_gates_roles(");
    const roles = try librarySpan(ink.loop, "kernel void tf_inkling2_loop_gates_roles(", "[[max_total_threads_per_threadgroup(256)]]\nkernel void tf_inkling2_loop_norm(");
    for ([_][]const u8{ single, roles }) |kernel| {
        for ([_][]const u8{ "threadgroup float sums[2 * 8], inverse[2];", "threadgroup float4 zeta4[INKLING_LOOP_RANK / 4];", "threadgroup uint4 normalized_words[2 * INKLING_LOOP_H / 8];" }) |declaration| {
            try std.testing.expect(std.mem.indexOf(u8, kernel, declaration) != null);
        }
    }
    const header_end = std.mem.indexOfScalar(u8, roles, '{') orelse return error.MetalSourceMissing;
    const header = roles[0..header_end];
    try std.testing.expect(std.mem.indexOf(u8, header, "uint3 t [[thread_position_in_threadgroup]]") != null);
    try std.testing.expect(std.mem.indexOf(u8, header, "uint t [[thread_position_in_threadgroup]]") == null);
}
test "unchanged libraries and old prompt prefixes equal main; new depth suffix is pinned" {
    try extendedWith(ink.attention, 28563, "0969f2367a5955f0215ee82017fe536b85d5b9a5f763942383a4f90d1cda6f60", 4956, "fde4d381acc29e6035df13ac249f5e038d6aa76f118ced858fe377bb58ed5e01");
    try equal(ink.prompt_attention, 47872, "184882a669294b3f0d6a5dbfc2085cddb47867ff71911efc070c12e652868761");
    try equal(ink.prompt_attention_pre_m5, 47896, "c182621c183b1a33b8ea3ebc34bb2995b72d5028b7fcf8de2d90f5a37177e618");
    try equal(ink.glue, 51347, "eeb96d4d1a9c056dcc49efdd050e5a46ff6b0ae2f2adf7ced91b51d9c793d502");
    try equal(ink.experts, 40741, "5dff5235b0ff5b3c033113043969c3b4d857a9c1751733c5824f6967b0c0db10");
    try equal(ink.experts_units, 75820, "62306b93de9cbfe1ce27ea205762986ae76ca12dbcdc6b18ad65c8e2b322ebc4");
    try equal(ink.experts_mma, 54957, "dd04bd9b6cd695404966f9b182831a35a987fb7db81aaf44ee6c440d231bca86");
    try equal(ink.dense_mma, 5389, "6d0b015dd66035efbd110ae4d8dd690ca677ed9c500a83837aee7269161b334a");
    try equal(ink.dense_tiled, 13947, "fff3ea42444f09a9dd72e01ad529daa4fcbde61124ffd5bdb0c11b2386a3b32d");
    try equal(ink.loop, 23276, "a2ff3b3901994f2f9b7a2fa35a60f6352b0c5e6e2dcca378459c9d65e09de3ce");
    try equal(ink.loop_mma, 28425, "afff41e7bd3576edf3b156f89d7200b235ac7bfdb20342df268badb37b82f3e3");
    try equal(ink.runtime, 7891, "9f3cff7027ad7b6b5229956688ae2f4b5e00af30e0bd1761a94f0c4c81fa7b01");
    try equal(ink.tree, 4183, "03cd2b1384788b46a6de79aacc8edcc854f9a978c81ac3cd2336ae979aab7d69");
    try phase_owner.equal(ink.inkling2_dspark, .dspark, 34958, "280e181c0ea975da90252417352bd2cbbde2a653951e4e12ecb3dc436b882cb9");
    try equal(ink.inkling2_dspark_units, 21503, "1c9084aefb3891c2388f368469b11ae1f2a683bb66471d3c92c88fb924351ad9");
    try phase_owner.equal(ink.inkling2_dspark_pre_m5, .dspark, 34982, "ed6e11de7d7f14e4821132f3598c7fee0c63f1b211682726911769b2cd042932");
    try equal(ink.vision, 40124, "f3bccee002e5b0d7572dc25316538b384e397a4f5dba3f4ac99839e434d848c6");
    try phase_owner.equal(ink.inkling2_dflash2, .dflash, 22370, "74a5e9a2324b5875a754e931243203bf19b426758fe6a2a524c62f6809f96dbd");
    try equal(ink.sample, 10443, "747835e5a84d76d7d838958e2677aa5af62e4ebf2e612520bfc759e967d44c81");
    try equal(ks.inkling2_glue, 27084, "2156f0af99830ddf87b307fc14fe057e53c0bfa08fa930f270494a540bb5f029");
    try equal(ks.inkling2_sample, 10443, "747835e5a84d76d7d838958e2677aa5af62e4ebf2e612520bfc759e967d44c81");
    try equal(ks.lfm2_prompt_masked.source, 16617, "5b5edd3224410f5bebb192cb2781692e21a17baad26be73b8e842f2bee92b0f0");
    try equal(ks.inkling2_runtime, 7891, "9f3cff7027ad7b6b5229956688ae2f4b5e00af30e0bd1761a94f0c4c81fa7b01");
}

test "phase source ownership: changed exact branches and legacy arithmetic fail their independent guards" {
    const a = std.testing.allocator;
    const old_hash = "280e181c0ea975da90252417352bd2cbbde2a653951e4e12ecb3dc436b882cb9";
    const exact_fault = try std.mem.replaceOwned(u8, a, ink.inkling2_dspark, "phase_words[phase_at]", "phase_words[phase_at + 2ul]");
    defer a.free(exact_fault);
    try std.testing.expectError(error.UnexpectedPhaseSource, phase_owner.equal(exact_fault, .dspark, 34958, old_hash));
    const legacy_fault = try std.mem.replaceOwned(u8, a, ink.inkling2_dspark, "keys[at] = bfloat(d < 64u ?", "keys[at] = bfloat(d < 63u ?");
    defer a.free(legacy_fault);
    try std.testing.expectError(error.LegacySourceMismatch, phase_owner.equal(legacy_fault, .dspark, 34958, old_hash));
}
