//! qwen35_gdn.cuh as nvcc sees it twice (#2620): main's kernels and their _table copies, for the launch-wait scan.
const std = @import("std");
const kernel = @import("pdl_kernel_scan");

/// Whether qwen35_gdn.cuh's text holds `text`.
pub fn has(io: std.Io, a: std.mem.Allocator, text: []const u8) !bool {
    const gdn = try std.Io.Dir.cwd().readFileAlloc(io, "zig/kernels/cuda/qwen35_gdn.cuh", a, .limited(1 << 20));
    defer a.free(gdn);
    return std.mem.indexOf(u8, gdn, text) != null;
}

pub fn add(a: std.mem.Allocator, table: *std.ArrayList(kernel.Definition)) !void {
    const gdn = try std.Io.Dir.cwd().readFileAlloc(std.testing.io, "zig/kernels/cuda/qwen35_gdn.cuh", a, .limited(8 << 20));
    for ([_][]const u8{ "", "_table" }) |suffix| {
        var src = try tableBranch(a, gdn, suffix.len > 0);
        while (std.mem.indexOf(u8, src, "TF_Q35_K(")) |i| {
            const end = i + std.mem.indexOfScalar(u8, src[i..], ')').?;
            src = try std.mem.concat(a, u8, &.{ src[0..i], src[i + "TF_Q35_K(".len .. end], suffix, src[end + 1 ..] });
        }
        try kernel.definitions(a, src, table);
    }
}

/// `src` with each `#if TF_Q35_TABLE` block's branch for `table` kept and the other dropped.
fn tableBranch(a: std.mem.Allocator, src: []const u8, table: bool) ![]const u8 {
    var out: std.ArrayList(u8) = .empty;
    var keep = true;
    var lines = std.mem.splitScalar(u8, src, '\n');
    while (lines.next()) |line| {
        const l = std.mem.trim(u8, line, " \t");
        if (std.mem.eql(u8, l, "#if TF_Q35_TABLE")) keep = table else if (std.mem.eql(u8, l, "#else")) keep = !keep else if (std.mem.eql(u8, l, "#endif")) keep = true else if (keep) {
            try out.appendSlice(a, line);
            try out.append(a, '\n');
        }
    }
    return out.items;
}
