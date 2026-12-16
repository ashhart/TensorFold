//! `tfq5_moe_down_rmsnorm_sum_bf16` reads device scratch other threads wrote, so each barrier must order device memory.
const std = @import("std");
const shaders = @import("shaders");

const signature = "kernel void tfq5_moe_down_rmsnorm_sum_bf16(";
const barrier = "threadgroup_barrier(";
const device = "mem_flags::mem_device";
const group = "mem_flags::mem_threadgroup";

/// The kernel's source from its signature to its closing brace, with comments removed.
fn kernelText(gpa: std.mem.Allocator, src: []const u8) ![]u8 {
    var at = std.mem.indexOf(u8, src, signature) orelse return error.KernelNotFound;
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(gpa);
    var depth: usize = 0;
    while (at < src.len) {
        const rest = src[at..];
        if (std.mem.startsWith(u8, rest, "//")) {
            at += std.mem.indexOfScalar(u8, rest, '\n') orelse rest.len;
        } else if (std.mem.startsWith(u8, rest, "/*")) {
            at += (std.mem.indexOf(u8, rest, "*/") orelse return error.CommentUnclosed) + 2;
            try out.append(gpa, ' ');
        } else {
            try out.append(gpa, rest[0]);
            at += 1;
            if (rest[0] == '{') depth += 1;
            if (rest[0] != '}') continue;
            if (depth == 0) return error.KernelUnopened;
            depth -= 1;
            if (depth == 0) return out.toOwnedSlice(gpa);
        }
    }
    return error.KernelUnclosed;
}

/// The argument of the `which`-th barrier call in comment-free kernel text, or null past the last.
fn barrierFlags(text: []const u8, which: usize) !?[]const u8 {
    var at: usize = 0;
    var seen: usize = 0;
    while (std.mem.indexOfPos(u8, text, at, barrier)) |call| : (seen += 1) {
        const open = call + barrier.len;
        const close = std.mem.indexOfScalarPos(u8, text, open, ')') orelse return error.BarrierUnclosed;
        if (seen == which) return text[open..close];
        at = close;
    }
    return null;
}

/// Whether a barrier's argument has `flag` as one of its `|` operands.
fn names(flags: []const u8, flag: []const u8) bool {
    var operands = std.mem.splitScalar(u8, flags, '|');
    while (operands.next()) |operand| {
        if (std.mem.eql(u8, std.mem.trim(u8, operand, " \t\r\n"), flag)) return true;
    }
    return false;
}

/// Counts the kernel's barriers; one that does not order both device and threadgroup memory is an error.
fn deviceBarriers(gpa: std.mem.Allocator, src: []const u8) !usize {
    const text = try kernelText(gpa, src);
    defer gpa.free(text);
    var count: usize = 0;
    while (try barrierFlags(text, count)) |flags| : (count += 1) {
        if (!names(flags, device)) return error.BarrierSkipsDeviceMemory;
        if (!names(flags, group)) return error.BarrierSkipsThreadgroupMemory;
    }
    return count;
}

/// The kernel's source with the argument of its `which`-th barrier replaced.
fn withFlags(gpa: std.mem.Allocator, src: []const u8, which: usize, flags: []const u8) ![]u8 {
    const text = try kernelText(gpa, src);
    defer gpa.free(text);
    const old = (try barrierFlags(text, which)) orelse return error.BarrierNotFound;
    const open = @intFromPtr(old.ptr) - @intFromPtr(text.ptr);
    return std.mem.concat(gpa, u8, &.{ text[0..open], flags, text[open + old.len ..] });
}

test "tfq5_moe_down_rmsnorm_sum_bf16: each barrier orders device memory" {
    const gpa = std.testing.allocator;
    try std.testing.expectEqual(@as(usize, 2), try deviceBarriers(gpa, shaders.tfq5));
    const kept = [_][]const u8{ device ++ " | " ++ group, group ++ "|" ++ device };
    const dropped = [_][]const u8{ group, "/* " ++ device ++ " | */ " ++ group, "// " ++ device ++ " |\n" ++ group };
    for (0..2) |which| {
        for (kept) |flags| {
            const same = try withFlags(gpa, shaders.tfq5, which, flags);
            defer gpa.free(same);
            try std.testing.expectEqual(@as(usize, 2), try deviceBarriers(gpa, same));
        }
        for (dropped) |flags| {
            const eroded = try withFlags(gpa, shaders.tfq5, which, flags);
            defer gpa.free(eroded);
            try std.testing.expectError(error.BarrierSkipsDeviceMemory, deviceBarriers(gpa, eroded));
        }
    }
}
