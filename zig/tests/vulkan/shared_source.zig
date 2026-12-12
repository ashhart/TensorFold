//! Each Vulkan record's shared bytes against the shared storage its shader source declares under the build's defines.
const std = @import("std");
const contract = @import("contract");

const decode = @embedFile("sdpa_decode_native_comp");
const prefill = @embedFile("sdpa_prefill_tile_comp");
const build_text = @embedFile("vulkan_build_zig");

/// A recorded image: its source, file name in the build, and the defines zig/build/vulkan.zig compiles it with.
const Variant = struct { name: []const u8, file: []const u8, source: []const u8, defines: []const []const u8 };

const variants = [_]Variant{
    .{ .name = "sdpa_global_bf16", .file = "sdpa_decode_native.comp", .source = decode, .defines = &.{"GLOBAL_SCORES"} },
    .{ .name = "sdpa_global_f32", .file = "sdpa_decode_native.comp", .source = decode, .defines = &.{ "GLOBAL_SCORES", "F32_Q", "F32_OUT" } },
    .{ .name = "prefill_scores", .file = "sdpa_prefill_tile.comp", .source = prefill, .defines = &.{"TILE_SCORES"} },
    .{ .name = "prefill_softmax", .file = "sdpa_prefill_tile.comp", .source = prefill, .defines = &.{"TILE_SOFTMAX"} },
    .{ .name = "prefill_values", .file = "sdpa_prefill_tile.comp", .source = prefill, .defines = &.{"TILE_VALUES"} },
    .{ .name = "prefill_scores_bad", .file = "sdpa_prefill_tile.comp", .source = prefill, .defines = &.{ "TILE_SCORES", "TILE_CONTROL" } },
    .{ .name = "prefill_softmax_bad", .file = "sdpa_prefill_tile.comp", .source = prefill, .defines = &.{ "TILE_SOFTMAX", "TILE_CONTROL" } },
    .{ .name = "prefill_values_bad", .file = "sdpa_prefill_tile.comp", .source = prefill, .defines = &.{ "TILE_VALUES", "TILE_CONTROL" } },
};

fn defined(defines: []const []const u8, name: []const u8) bool {
    for (defines) |d| if (std.mem.eql(u8, d, name)) return true;
    return false;
}

/// `defined(X)` after a directive, or the bare name after #ifdef/#ifndef.
fn condition(rest: []const u8, defines: []const []const u8) !bool {
    const t = std.mem.trim(u8, rest, " \t");
    if (std.mem.startsWith(u8, t, "defined(") and std.mem.endsWith(u8, t, ")")) return defined(defines, t["defined(".len .. t.len - 1]);
    return error.UnsupportedDirective;
}

fn scalarBytes(ty: []const u8) !u32 {
    const four = [_][]const u8{ "float", "int", "uint" };
    const two = [_][]const u8{ "uint16_t", "int16_t", "float16_t" };
    for (four) |x| if (std.mem.eql(u8, ty, x)) return 4;
    for (two) |x| if (std.mem.eql(u8, ty, x)) return 2;
    return error.UnknownSharedType;
}

/// An array length written as a product of integer literals (a name the checker cannot see is refused).
fn length(expr: []const u8) !u32 {
    var n: u32 = 1;
    var it = std.mem.tokenizeAny(u8, expr, " *");
    while (it.next()) |tok| n *= std.fmt.parseInt(u32, std.mem.trimEnd(u8, tok, "u"), 10) catch return error.UnresolvedLength;
    return n;
}

/// The bytes of every `shared` declaration that survives #ifdef/#ifndef/#if/#elif/#else under `defines`.
pub fn declared(source: []const u8, defines: []const []const u8) !u32 {
    var live: [16]bool = undefined; // this level's branch is compiled
    var taken: [16]bool = undefined; // some branch at this level was
    var depth: usize = 0;
    var bytes: u32 = 0;
    var lines = std.mem.splitScalar(u8, source, '\n');
    while (lines.next()) |raw| {
        const line = std.mem.trim(u8, raw, " \t\r");
        const outer = depth == 0 or live[depth - 1];
        if (std.mem.startsWith(u8, line, "#ifdef ") or std.mem.startsWith(u8, line, "#ifndef ") or std.mem.startsWith(u8, line, "#if ")) {
            const negate = std.mem.startsWith(u8, line, "#ifndef ");
            const name = std.mem.trim(u8, line[std.mem.indexOfScalar(u8, line, ' ').?..], " \t");
            const c = if (std.mem.startsWith(u8, line, "#if ")) try condition(name, defines) else defined(defines, name) != negate;
            if (depth == live.len) return error.TooDeep;
            live[depth] = outer and c;
            taken[depth] = c;
            depth += 1;
        } else if (std.mem.startsWith(u8, line, "#elif ")) {
            if (depth == 0) return error.UnbalancedDirective;
            const c = !taken[depth - 1] and try condition(line["#elif ".len..], defines);
            live[depth - 1] = (depth == 1 or live[depth - 2]) and c;
            taken[depth - 1] = taken[depth - 1] or c;
        } else if (std.mem.startsWith(u8, line, "#else")) {
            if (depth == 0) return error.UnbalancedDirective;
            live[depth - 1] = (depth == 1 or live[depth - 2]) and !taken[depth - 1];
            taken[depth - 1] = true;
        } else if (std.mem.startsWith(u8, line, "#endif")) {
            if (depth == 0) return error.UnbalancedDirective;
            depth -= 1;
        } else if (std.mem.startsWith(u8, line, "#include")) {
            if (outer) return error.IncludeNotChecked;
        } else if (outer and std.mem.startsWith(u8, line, "shared ")) {
            const decl = std.mem.trimEnd(u8, line["shared ".len..], ";");
            const space = std.mem.indexOfScalar(u8, decl, ' ') orelse return error.BadSharedDeclaration;
            const size = try scalarBytes(decl[0..space]);
            const n = if (std.mem.indexOfScalar(u8, decl, '[')) |open| try length(decl[open + 1 .. std.mem.lastIndexOfScalar(u8, decl, ']') orelse return error.BadSharedDeclaration]) else 1;
            bytes += size * n;
        }
    }
    if (depth != 0) return error.UnbalancedDirective;
    return bytes;
}

/// The build's own line for a variant: the same file and defines (zig fmt spaces only a list of several).
fn inBuild(a: std.mem.Allocator, v: Variant) !bool {
    var list: std.ArrayList(u8) = .empty;
    defer list.deinit(a);
    for (v.defines, 0..) |d, i| try list.print(a, "{s}\"-D{s}\"", .{ if (i == 0) "" else ", ", d });
    const defines = if (v.defines.len == 1) try std.fmt.allocPrint(a, "&.{{{s}}}", .{list.items}) else try std.fmt.allocPrint(a, "&.{{ {s} }}", .{list.items});
    defer a.free(defines);
    const line = try std.fmt.allocPrint(a, ".name = \"{s}\", .src = \"zig/kernels/vulkan/{s}\", .defines = {s} }}", .{ v.name, v.file, defines });
    defer a.free(line);
    return std.mem.indexOf(u8, build_text, line) != null;
}

test "vulkan shared source: every record with shared storage equals its shader's declared bytes under the build's defines" {
    var checked: usize = 0;
    for (contract.vulkan_records.records) |r| {
        const v = for (variants) |x| {
            if (std.mem.eql(u8, x.name, r.launch.name)) break x;
        } else {
            if (r.launch.shared_bytes != 0) std.debug.print("{s}: shared bytes with no source row\n", .{r.launch.name});
            try std.testing.expectEqual(@as(u32, 0), r.launch.shared_bytes);
            continue;
        };
        try std.testing.expect(try inBuild(std.testing.allocator, v));
        const want = try declared(v.source, v.defines);
        if (want != r.launch.shared_bytes) std.debug.print("{s}: record {d} shared bytes, source declares {d}\n", .{ r.launch.name, r.launch.shared_bytes, want });
        try std.testing.expectEqual(want, r.launch.shared_bytes);
        checked += 1;
    }
    try std.testing.expectEqual(variants.len, checked);
}

test "vulkan shared source: the global-score image's scalar is counted and the shared score array is not" {
    try std.testing.expectEqual(@as(u32, 2052), try declared(decode, &.{"GLOBAL_SCORES"}));
    try std.testing.expectError(error.UnresolvedLength, declared(decode, &.{})); // scores[kStreamKeys]: not a literal
    try std.testing.expectEqual(@as(u32, 24576), try declared(prefill, &.{"TILE_SCORES"}));
    try std.testing.expectEqual(@as(u32, 0), try declared(prefill, &.{}));
}

test "vulkan shared source: branches, nesting and scalars count as a compiler keeps them" {
    const src =
        \\shared float a[2 * 4u];
        \\#ifdef X
        \\shared uint16_t b[3];
        \\#ifndef Y
        \\shared float c;
        \\#endif
        \\#elif defined(Z)
        \\shared float d[5];
        \\#else
        \\shared int e;
        \\#endif
    ;
    try std.testing.expectEqual(@as(u32, 32 + 6 + 4), try declared(src, &.{"X"}));
    try std.testing.expectEqual(@as(u32, 32 + 6), try declared(src, &.{ "X", "Y" }));
    try std.testing.expectEqual(@as(u32, 32 + 20), try declared(src, &.{"Z"}));
    try std.testing.expectEqual(@as(u32, 32 + 4), try declared(src, &.{}));
    try std.testing.expectError(error.UnknownSharedType, declared("shared vec4 v[2];", &.{}));
    try std.testing.expectError(error.UnbalancedDirective, declared("#ifdef X\n", &.{}));
}
