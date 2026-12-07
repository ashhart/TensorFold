//! GLM DSA host checks without a device: prompt and decode kernel choice, E4M3 decode, loader cleanup, load limits.
const std = @import("std");

test {
    _ = @import("src/core/exlr8_prompt_pick.zig");
    _ = @import("src/core/exlr8_decode_pick.zig");
    _ = @import("src/core/exlr8_e4m3_pack.zig");
    _ = @import("src/core/load_limit_gb.zig");
    _ = @import("src/core/tp_settings.zig");
    _ = @import("src/families/glm_dsa/fast_prompt.zig");
    _ = @import("src/families/glm_dsa/fast_decode.zig");
    _ = @import("src/families/glm_dsa/workers.zig");
    _ = @import("src/families/glm_dsa/hf_store.zig");
    _ = @import("src/families/glm_dsa/ane_fallback.zig");
}

const nan_lo = "(((lo + 0x00010001u) & 0x00800080u) * 0x83u)";
const nan_hi = "(((hi + 0x00010001u) & 0x00800080u) * 0x83u)";

fn count(text: []const u8, needle: []const u8) usize {
    return std.mem.count(u8, text, needle);
}

test "E4M3 Metal sources: the packed expansion keeps NaN codes and decodes before scaling, as the host mirror checks" {
    const dense = @embedFile("kernels/metal/core/exlr8_dense.metal");
    const mesh = @embedFile("kernels/metal/core/exlr8_dense_mesh.metal");
    const prompt = @embedFile("kernels/metal/core/exlr8_dense_prompt.metal");
    try std.testing.expectEqual(@as(usize, 1), count(dense, nan_lo));
    try std.testing.expectEqual(@as(usize, 1), count(dense, nan_hi));
    try std.testing.expect(count(dense, "return float4(tf_e4m3x4_scaled(q)) * 256.0f;") == 1);
    // scales multiply decoded values; none is folded with the 2^-8 code factor first
    for ([_][]const u8{ dense, mesh }) |text| try std.testing.expectEqual(@as(usize, 0), count(text, "] * 256.0f"));
    // main's decoders stay on the default dense paths
    try std.testing.expectEqual(@as(usize, 2), count(dense, "w[n] = tf_e4m3((q >> (8 * n)) & 0xFFu) * s;"));
    const main_prompt = "w[n] = tf_e4m3(((n < 4 ? q.x : q.y) >> (8 * (n % 4))) & 0xFFu) * s;";
    try std.testing.expectEqual(@as(usize, 1), count(prompt, main_prompt));
    try std.testing.expectEqual(@as(usize, 0), count(prompt, "0x007F007Fu"));
}

test "E4M3 Metal sources: every GLM DSA family expansion keeps NaN codes and decodes before scaling" {
    const files = .{ "apex_fast", "decode_fast", "fp8_moe", "fp8_moe_prompt", "mla", "mla_prompt" };
    inline for (files) |name| {
        const text = @embedFile("kernels/metal/glm_dsa/" ++ name ++ ".metal");
        try std.testing.expect(count(text, "0x007F007Fu") > 0);
        try std.testing.expectEqual(count(text, "0x007F007Fu"), 2 * count(text, "lo + 0x00010001u"));
        try std.testing.expectEqual(count(text, "lo + 0x00010001u"), count(text, "hi + 0x00010001u"));
        // the expanded codes are restored to their values (times 256) before any block scale applies
        try std.testing.expect(count(text, ") * 256.0f") > 0);
        // only the opt-in half stages fold 256 into a half scale; no other scale is multiplied by 256
        const half_staged = count(text, "] * 256.0f) : half(0.0h)") + count(text, "half(down_s[");
        try std.testing.expectEqual(half_staged, count(text, "] * 256.0f"));
    }
    const moe_prompt = @embedFile("kernels/metal/glm_dsa/fp8_moe_prompt.metal");
    try std.testing.expectEqual(@as(usize, 3), count(moe_prompt, "] * 256.0f"));
}

/// `text` as the Metal compiler sees it without `macro`: every `#if...macro...` region dropped, its `#else` part kept.
fn without(a: std.mem.Allocator, text: []const u8, macro: []const u8) ![]u8 {
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(a);
    var state: enum { keep, drop, keep_else } = .keep;
    var lines = std.mem.splitScalar(u8, text, '\n');
    var first = true;
    while (lines.next()) |line| {
        if (state == .keep and std.mem.startsWith(u8, line, "#if") and std.mem.indexOf(u8, line, macro) != null) {
            state = .drop;
            continue;
        }
        if (state == .drop and std.mem.startsWith(u8, line, "#else")) {
            state = .keep_else;
            continue;
        }
        if (state != .keep and std.mem.startsWith(u8, line, "#endif")) {
            state = .keep;
            continue;
        }
        if (state == .drop) continue;
        if (!first) try out.append(a, '\n');
        first = false;
        try out.appendSlice(a, line);
    }
    return out.toOwnedSlice(a);
}

test "EXLR8 dense decode library: without the fast decode opt-in it is main's source byte for byte" {
    const a = std.testing.allocator;
    const library = @embedFile("kernels/metal/core/exlr8_codebooks.h") ++ @embedFile("kernels/metal/core/exlr8_dense_v4.h") ++
        @embedFile("kernels/metal/core/exlr8_dense.metal") ++ @embedFile("kernels/metal/core/exlr8_dense_mesh.metal");
    const default = try without(a, library, "TF_EXLR8_FAST_DENSE");
    defer a.free(default);
    var digest: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(default, &digest, .{});
    // sha256 of main's codebooks, dense_v4 and dense sources, concatenated as the library compiles them
    try std.testing.expectEqualStrings("7263a849eab395c2175f14b3fc32b2834375edf37314ae3916cc313fa2821b23", &std.fmt.bytesToHex(digest, .lower));
    try std.testing.expectEqualStrings("#define TF_EXLR8_FAST_DENSE 1\n", @import("src/core/exlr8_decode_pick.zig").define);
}

test "GLM add-and-norm: without the fast decode opt-in only main's 256-thread strided sum is compiled" {
    const a = std.testing.allocator;
    const glue = try without(a, @embedFile("kernels/metal/glm_dsa/glue.metal"), "TF_GLM_DSA_FAST_DECODE");
    defer a.free(glue);
    const at = std.mem.indexOf(u8, glue, "kernel void glm_add_rms(") orelse return error.MissingKernel;
    const end = std.mem.indexOfPos(u8, glue, at, "\n}\n") orelse return error.MissingKernel;
    const body = glue[at..end];
    try std.testing.expectEqual(@as(usize, 0), count(body, "float4"));
    try std.testing.expectEqual(@as(usize, 1), count(body, "s = fma(v, v, s);"));
}
