//! EXLR8 dense threadgroup bytes: each dense and narrow record declares the `xs` its Metal source allocates.
const std = @import("std");
const contract = @import("contract");
const dense_source = @embedFile("kernels/metal/core/exlr8_dense.metal");

/// The floats of `R * N` or `(R <= C ? R * N : R * M)` at R = rows (spaces and parentheses ignored).
fn floatsOf(expr: []const u8, rows: u32) !u32 {
    var buf: [64]u8 = undefined;
    var n: usize = 0;
    for (expr) |c| if (c != ' ' and c != '(' and c != ')') {
        if (n == buf.len) return error.ExpressionTooLong;
        buf[n] = c;
        n += 1;
    };
    const e = buf[0..n];
    if (std.mem.indexOfScalar(u8, e, '?')) |q| {
        const colon = std.mem.indexOfScalarPos(u8, e, q, ':') orelse return error.UnknownForm;
        if (!std.mem.startsWith(u8, e, "R<=")) return error.UnknownForm;
        const cap = try std.fmt.parseInt(u32, e[3..q], 10);
        return floatsOf(if (rows <= cap) e[q + 1 .. colon] else e[colon + 1 ..], rows);
    }
    if (!std.mem.startsWith(u8, e, "R*")) return error.UnknownForm;
    return rows * try std.fmt.parseInt(u32, e[2..], 10);
}

/// The floats TF_EXLR8_DENSE's `xs` takes at a row capacity in the default library (the last, after the opt-in's).
fn sourceFloats(source: []const u8, rows: u32) !u32 {
    const macro = std.mem.lastIndexOf(u8, source, "#define TF_EXLR8_DENSE(") orelse return error.NoDenseMacro;
    const decl = "threadgroup float xs[";
    const at = (std.mem.indexOfPos(u8, source, macro, decl) orelse return error.NoXs) + decl.len;
    const end = std.mem.indexOfPos(u8, source, at, "];") orelse return error.NoXs;
    return floatsOf(source[at..end], rows);
}

/// The row capacity in a dense or narrow record's name, or null for the other EXLR8 records.
fn capacityOf(name: []const u8) ?u32 {
    for ([_][]const u8{ "EXLR8 tf_exlr8_dense_narrow_", "EXLR8 tf_exlr8_dense_" }) |prefix| {
        if (std.mem.startsWith(u8, name, prefix)) return std.fmt.parseInt(u32, name[prefix.len..], 10) catch null;
    }
    return null;
}

test "EXLR8 dense and narrow records declare the threadgroup bytes their Metal source allocates" {
    var checked: usize = 0;
    for (contract.registry.all_metal) |r| {
        const rows = capacityOf(r.name) orelse continue;
        try std.testing.expectEqual(4 * try sourceFloats(dense_source, rows), r.tg_memory);
        checked += 1;
    }
    try std.testing.expectEqual(@as(usize, 8), checked);
}

test "EXLR8 dense xs reader: both declaration forms, and a missing declaration refused" {
    try std.testing.expectEqual(@as(u32, 512), try floatsOf("R * 128", 4));
    try std.testing.expectEqual(@as(u32, 4096), try floatsOf("(R <= 8 ? R * 512 : R * 256)", 8));
    try std.testing.expectEqual(@as(u32, 4096), try floatsOf("(R <= 8 ? R * 512 : R * 256)", 16));
    try std.testing.expectError(error.NoDenseMacro, sourceFloats("kernel void f() {}", 1));
    try std.testing.expectEqual(@as(u32, 4 * 128), try sourceFloats(dense_source, 4));
    try std.testing.expectEqual(@as(?u32, null), capacityOf("EXLR8 tf_exlr8_dense_decode"));
    try std.testing.expectEqual(@as(?u32, 2), capacityOf("EXLR8 tf_exlr8_dense_narrow_2"));
}
