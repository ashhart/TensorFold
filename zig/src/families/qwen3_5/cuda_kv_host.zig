//! Opt-in mapped-host KV pages; recurrent state and verify runs stay on the device.
const std = @import("std");
const cuda = @import("cuda");
const environment = @import("sys").environment;

pub fn onHost() bool {
    const v = @import("profile").get(.TF_QWEN_KV_HOST) orelse return false;
    return std.mem.eql(u8, v, "1");
}

/// Only the explicit host path reads the GiB cap or the model's geometry.
pub fn room(l: anytype, future_commitment: u64) !u64 {
    if (!onHost()) return 0;
    const cap = try environment.read(u64, "TF_QWEN_KV_HOST_GIB", 0);
    const p = @import("cuda_pages.zig");
    const layout = p.layout(l.e, l.capacity, l.page_tokens, l.ringBytes(), l.extra);
    const needed = try bytes(l.capacity + p.window_rows, l.page_tokens, layout.pageBytes(), if (cap == 0) null else cap << 30);
    const host_memory = cuda.host_memory;
    const info = host_memory.hostMemoryInfo(l.gpa, l.io) catch return error.QwenKvHostMemoryUnavailable;
    if (!fitsRoom(needed, future_commitment, info)) return error.QwenKvHostMemoryInsufficient;
    return needed;
}

fn fitsRoom(needed: u64, future_commitment: u64, info: cuda.host_memory.MemInfo) bool {
    return needed +| future_commitment <= cuda.host_memory.hostRoom(info);
}

/// A whole window of KV pages, never state runs or unused host placeholders for them.
pub fn bytes(rows: usize, tokens: usize, page_bytes: u64, cap: ?u64) !u64 {
    if (tokens == 0 or page_bytes == 0) return error.QwenKvHostNeedsPages;
    const n = try std.math.divCeil(u64, rows, tokens);
    const total = try std.math.mul(u64, n, page_bytes);
    if (cap) |limit| if (limit < total) return error.QwenKvHostCap;
    return total;
}

test "host KV admissions use the embedding planner's physical-memory reserve" {
    const GiB: u64 = 1 << 30;
    const info: cuda.host_memory.MemInfo = .{ .total = 32 * GiB, .available = 20 * GiB };
    const host_room = cuda.host_memory.hostRoom(info);
    try std.testing.expect(fitsRoom(host_room, 0, info));
    try std.testing.expect(!fitsRoom(host_room + 1, 0, info));
    try std.testing.expect(fitsRoom(host_room - 1, 1, info));
    try std.testing.expect(!fitsRoom(host_room - 1, 2, info));
}

pub fn checkDevice(integrated: bool, pages: usize, all: bool) !void {
    if (pages == 0) return error.QwenKvHostNeedsPages;
    if (!all) return error.QwenKvHostNeedsPagedEngine;
    if (integrated) return error.QwenKvHostIntegrated;
}

pub fn checkShared(snaps: usize) !void {
    if (snaps > 0) return error.QwenKvHostShare;
}

/// Host capacity mode admits one stream and no disk-backed prompt snapshots.
pub fn refusal(o: anytype) ?[]const u8 {
    if (!onHost()) return null;
    if (o.lanes != 1) return "TF_QWEN_KV_HOST supports one stream: set --parallel 1";
    if (o.spill != .off) return "TF_QWEN_KV_HOST cannot use --spill-gib; serve without spill";
    if (o.learn != null or o.learn_conversations) return "TF_QWEN_KV_HOST cannot use disk snapshots; serve without --learn or --learn-conversations";
    return null;
}
