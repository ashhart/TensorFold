//! Shared Living Weights pocket kernels expand to the exact token streams of the per-family files they replaced.
const std = @import("std");
const ks = @import("sources.zig");

const Macro = struct { name: []const u8, value: []const u8 };

fn isIdent(c: u8) bool {
    return std.ascii.isAlphanumeric(c) or c == '_';
}

fn find(macros: []const Macro, name: []const u8) ?usize {
    for (macros, 0..) |m, i| if (std.mem.eql(u8, m.name, name)) return i;
    return null;
}

/// Preprocesses the pocket sources' directive subset and joins the remaining tokens with single spaces.
fn expand(a: std.mem.Allocator, src: []const u8) ![]u8 {
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(a);
    var macros: [4]Macro = undefined;
    var defined: usize = 0;
    var skip: usize = 0;
    var depth: usize = 0;
    var lines = std.mem.splitScalar(u8, src, '\n');
    while (lines.next()) |raw| {
        const line = std.mem.trim(u8, raw, " \t\r");
        if (std.mem.startsWith(u8, line, "#")) {
            var words = std.mem.tokenizeAny(u8, line[1..], " \t");
            const directive = words.next() orelse return error.EmptyDirective;
            const arg = words.next() orelse "";
            if (std.mem.eql(u8, directive, "ifdef") or std.mem.eql(u8, directive, "ifndef")) {
                depth += 1;
                const on = (find(macros[0..defined], arg) != null) == std.mem.eql(u8, directive, "ifdef");
                if (skip == 0 and !on) skip = depth;
            } else if (std.mem.eql(u8, directive, "endif")) {
                if (depth == 0) return error.UnbalancedEndif;
                if (skip == depth) skip = 0;
                depth -= 1;
            } else if (skip != 0 or std.mem.eql(u8, directive, "include")) {
                continue;
            } else if (std.mem.eql(u8, directive, "define")) {
                if (defined == macros.len) return error.TooManyMacros;
                macros[defined] = .{ .name = arg, .value = words.rest() };
                defined += 1;
            } else if (std.mem.eql(u8, directive, "undef")) {
                if (find(macros[0..defined], arg)) |at| {
                    macros[at] = macros[defined - 1];
                    defined -= 1;
                }
            } else return error.UnsupportedDirective;
            continue;
        }
        if (skip != 0) continue;
        const code = line[0 .. std.mem.indexOf(u8, line, "//") orelse line.len];
        var words = std.mem.tokenizeAny(u8, code, " \t");
        while (words.next()) |word| {
            if (out.items.len != 0) try out.append(a, ' ');
            var i: usize = 0;
            while (i < word.len) {
                var end = i + 1;
                if (isIdent(word[i])) while (end < word.len and isIdent(word[end])) : (end += 1) {};
                const at = if (std.ascii.isDigit(word[i])) null else find(macros[0..defined], word[i..end]);
                try out.appendSlice(a, if (at) |m| macros[m].value else word[i..end]);
                i = end;
            }
        }
    }
    if (depth != 0) return error.UnterminatedIfdef;
    return out.toOwnedSlice(a);
}

fn expectDigest(source: []const u8, hex: *const [64]u8, kernels: []const []const u8) !void {
    const tokens = try expand(std.testing.allocator, source);
    defer std.testing.allocator.free(tokens);
    var digest: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(tokens, &digest, .{});
    try std.testing.expectEqualStrings(hex, &std.fmt.bytesToHex(digest, .lower));
    try std.testing.expectEqual(kernels.len, std.mem.count(u8, tokens, "kernel void "));
    for (kernels) |name| {
        const decl = try std.mem.concat(std.testing.allocator, u8, &.{ "kernel void ", name, "(" });
        defer std.testing.allocator.free(decl);
        try std.testing.expectEqual(@as(usize, 1), std.mem.count(u8, tokens, decl));
    }
}

test "pocket token expansion keeps directives, comments and macro names out of the stream" {
    const src = "#define A x_in\n#ifdef B\nB y;\n#endif\n#ifndef B\nA  (A1); // A\n#endif\n#undef B\n#undef A\nA;\n";
    const tokens = try expand(std.testing.allocator, src);
    defer std.testing.allocator.free(tokens);
    try std.testing.expectEqualStrings("x_in (A1); A;", tokens);
    try std.testing.expectError(error.UnterminatedIfdef, expand(std.testing.allocator, "#ifdef A\n"));
}

test "GLM, DeepSeek V4.1 and Qwen3.5 pocket libraries keep their pre-dedup symbols and token streams" {
    const glm = "ad9af848bf4ea59172c6460880e48c88b45a616c1096e598af78b16a2ba13d28";
    const dsv41 = "eb3bd86583603998a446599b4a40399c9c18978f56321606dc69d4495f24154c";
    const q35 = "45f370c3cdb233274c8c93c0755d71b8a3e341671e8d726f8c43413de44c5da3";
    try expectDigest(ks.glm_pocket, glm, &.{ "tf_glm_pocket_in", "tf_glm_pocket_out" });
    try expectDigest(ks.dsv41.pocket, dsv41, &.{ "tf_dsv41_pocket_in", "tf_dsv41_pocket_out" });
    try expectDigest(ks.qwen3_5_moe_pocket, q35, &.{ "tf_q35_moe_pocket_in", "tf_q35_moe_pocket_out" });
    try std.testing.expectEqual(@as(usize, 1), std.mem.count(u8, ks.qwen3_5_moe_pocket, "#include <metal_stdlib>"));
}
