//! Metal allows threadgroup variables only in `kernel` functions; an M3 refuses a library declaring one elsewhere.
const std = @import("std");
const kernels = @import("qwen35_family").kernels;

const Found = struct { line: usize, function: []const u8 };

/// `source` with comments, string and character literals and preprocessor lines blanked to spaces.
fn code(a: std.mem.Allocator, source: []const u8) ![]u8 {
    const out = try a.dupe(u8, source);
    var i: usize = 0;
    var line_start = true;
    while (i < out.len) : (i += 1) {
        const c = out[i];
        if (line_start and c == '#') {
            // a directive runs to its last unescaped newline
            while (i < out.len and !(out[i] == '\n' and (i == 0 or out[i - 1] != '\\'))) : (i += 1) out[i] = ' ';
            line_start = true;
            continue;
        }
        if (c == '\n') {
            line_start = true;
            continue;
        }
        if (!std.ascii.isWhitespace(c)) line_start = false;
        if (std.mem.startsWith(u8, out[i..], "//")) {
            while (i < out.len and out[i] != '\n') : (i += 1) out[i] = ' ';
            line_start = true;
        } else if (std.mem.startsWith(u8, out[i..], "/" ++ "*")) {
            const end = (std.mem.indexOfPos(u8, out, i + 2, "*/") orelse out.len - 2) + 2;
            for (out[i..end]) |*x| x.* = if (x.* == '\n') '\n' else ' ';
            i = end - 1;
        } else if (c == '"' or c == '\'') {
            out[i] = ' ';
            i += 1;
            while (i < out.len and out[i] != c) : (i += 1) {
                if (out[i] == '\\' and i + 1 < out.len) {
                    out[i] = ' ';
                    i += 1;
                }
                out[i] = ' ';
            }
            if (i < out.len) out[i] = ' ';
        }
    }
    return out;
}

fn isIdent(c: u8) bool {
    return std.ascii.isAlphanumeric(c) or c == '_';
}

/// Whether `text` holds `word` on its own (not inside a longer name).
fn hasWord(text: []const u8, word: []const u8) bool {
    var at: usize = 0;
    while (std.mem.indexOfPos(u8, text, at, word)) |i| : (at = i + 1) {
        if (i > 0 and isIdent(text[i - 1])) continue;
        if (i + word.len < text.len and isIdent(text[i + word.len])) continue;
        return true;
    }
    return false;
}

/// Every `threadgroup` variable declared inside a function body that is not a `kernel`.
fn outsideKernels(a: std.mem.Allocator, source: []const u8) !std.ArrayList(Found) {
    const c = try code(a, source);
    var found: std.ArrayList(Found) = .empty;
    // each open block: a kernel's or another function's body, a namespace, or a block inside a function
    const Block = enum { space, kernel, function, inner };
    var blocks: std.ArrayList(Block) = .empty;
    var head: usize = 0; // where the text since the last `;`, `{` or `}` begins
    var function: Block = .space;
    var function_head: []const u8 = "";
    var line: usize = 1;
    var i: usize = 0;
    while (i < c.len) : (i += 1) {
        switch (c[i]) {
            '\n' => line += 1,
            ';' => head = i + 1,
            '{' => {
                const header = std.mem.trim(u8, c[head..i], " \t\r\n");
                const kind: Block = if (function != .space) .inner else if (hasWord(header, "namespace")) .space else if (hasWord(header, "kernel")) .kernel else if (std.mem.indexOfScalar(u8, header, '(') != null) .function else .inner;
                if (kind == .kernel or kind == .function) {
                    function = kind;
                    function_head = header;
                }
                try blocks.append(a, kind);
                head = i + 1;
            },
            '}' => {
                const kind = blocks.pop() orelse return error.UnbalancedMetal;
                if (kind == .kernel or kind == .function) function = .space;
                head = i + 1;
            },
            't' => if (function != .space and std.mem.startsWith(u8, c[i..], "threadgroup") and
                (i + 11 >= c.len or !isIdent(c[i + 11])) and (i == 0 or !isIdent(c[i - 1])))
            {
                // a declaration starts its statement; a parameter, cast or pointer type does not
                const before = std.mem.trimEnd(u8, c[head..i], " \t\r\n");
                if (before.len == 0 and function == .function) try found.append(a, .{ .line = line, .function = function_head });
            },
            else => {},
        }
    }
    if (blocks.items.len != 0) return error.UnbalancedMetal;
    return found;
}

/// The function's name: the identifier just before its parameter list.
fn nameOf(header: []const u8) []const u8 {
    var end = std.mem.indexOfScalar(u8, header, '(') orelse return header;
    while (end > 0 and std.ascii.isWhitespace(header[end - 1])) end -= 1;
    var start = end;
    while (start > 0 and isIdent(header[start - 1])) start -= 1;
    return header[start..end];
}

test "Qwen3.5 Metal libraries: every threadgroup variable is declared in a kernel function" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    var bad: usize = 0;
    for (kernels.libraries) |lib| {
        const found = try outsideKernels(arena.allocator(), lib.source);
        for (found.items) |f| {
            bad += 1;
            std.debug.print("library of {s} ({d} bytes), line {d}: threadgroup declared in non-kernel function {s}\n", .{ lib.functions[0], lib.source.len, f.line, nameOf(f.function) });
        }
    }
    bad += (try outsideKernels(arena.allocator(), @import("kernel_sources").qwen35_head_pair)).items.len; // loaded beside them
    try std.testing.expectEqual(@as(usize, 0), bad);
}

test "Qwen3.5 Metal libraries control: a helper's threadgroup array is found, a kernel's or a parameter is not" {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const source =
        \\#include <metal_stdlib>
        \\#define TILE(x) x
        \\using namespace metal;
        \\template<int S>
        \\inline void helper(threadgroup float* red, uint lane) {
        \\  // threadgroup float in_a_comment[4];
        \\  threadgroup_barrier(mem_flags::mem_threadgroup);
        \\  red[lane] = (threadgroup float*)nullptr == nullptr ? 1.0f : 0.0f;
        \\}
        \\inline void bad(uint lane) {
        \\  if (lane == 0) {
        \\    threadgroup float red[S > 1 ? 64 : 1];
        \\  }
        \\}
        \\kernel void ok(uint lane [[thread_index_in_simdgroup]]) {
        \\  threadgroup float red[64], sums[2];
        \\  helper<2>(red, lane);
        \\}
        \\[[kernel, max_total_threads_per_threadgroup(256)]] void also_ok(uint t [[thread_position_in_threadgroup]]) {
        \\  threadgroup uint picks[8];
        \\}
    ;
    const found = try outsideKernels(a, source);
    try std.testing.expectEqual(@as(usize, 1), found.items.len);
    try std.testing.expectEqual(@as(usize, 12), found.items[0].line);
    try std.testing.expectEqualStrings("bad", nameOf(found.items[0].function));
}

test "Qwen3.5 Metal qmm entries share one parameterized template across all 7 shapes" {
    const qwen35 = @import("kernel_sources").qwen35;
    var qmm_count: usize = 0;
    for (qwen35.all, 0..) |kernel, i| {
        if (!std.mem.startsWith(u8, kernel.key, "qmm_")) continue;
        qmm_count += 1;
        for (qwen35.all[i + 1 ..]) |other| {
            try std.testing.expect(!std.mem.eql(u8, kernel.function, other.function));
        }
        try std.testing.expect(std.mem.indexOf(u8, kernel.source, "template <int K, int N, int S, int NT>") != null);
        var host_buf: [256]u8 = undefined;
        const host_needle = try std.fmt.bufPrint(&host_buf, "[[host_name(\"{s}\")]]", .{kernel.function});
        try std.testing.expectEqual(@as(usize, 1), std.mem.count(u8, kernel.source, host_needle));
        const tail = kernel.key["qmm_".len..];
        const sep = std.mem.indexOfScalar(u8, tail, '_').?;
        const n = try std.fmt.parseInt(usize, tail[0..sep], 10);
        const k = try std.fmt.parseInt(usize, tail[sep + 1 ..], 10);
        var args_buf: [64]u8 = undefined;
        const args_needle = try std.fmt.bufPrint(&args_buf, "qwen35_qmm<{d}, {d}, ", .{ k, n });
        try std.testing.expectEqual(@as(usize, 2), std.mem.count(u8, kernel.source, args_needle));
    }
    try std.testing.expectEqual(@as(usize, 7), qmm_count);
}
