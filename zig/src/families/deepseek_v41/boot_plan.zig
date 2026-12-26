//! One plan constructor for boot allocation and the auto-KV growth preview.
const std = @import("std");
const buffers = @import("buffers.zig");
const Forward = @import("forward.zig").Forward;
const dspark_gpu = @import("dspark_gpu.zig");
const dspark_rows = @import("dspark_rows.zig");
const dspark_slots = @import("dspark_slots.zig");
const batch = @import("batch.zig");
pub const Built = struct { bp: buffers.Plan, ingest_rows: u32, rows_cap: u32, slot_drafts: bool, group: u32 };

/// The decode buckets: every window up to the prefill rows (a verify window is at most a block + 1), DSpark's too.
pub fn windows(buf: *[64]u32, prefill_rows: u32, dspark_block: u32) []const u32 {
    const nb = @max(prefill_rows, dspark_block + 1);
    for (buf[0..nb], 0..) |*b, i| b.* = @intCast(i + 1);
    return buf[0..nb];
}

/// The boot buffer plan over `buckets`, with the drafter pass, own prefill, slot batch and slot drafter roles.
pub fn make(f: *Forward, buckets: []const u32, slots: u32, o: anytype) !Built {
    const nb: u32 = @intCast(buckets.len);
    var bp = try f.plan(buckets);
    // the pass ingests a prompt's prefilled tail in one call (the drafter's window) with the own prefill
    const ingest_rows: u32 = if (o.own_prefill) @max(nb, f.cfg.*.window) else nb;
    if (o.drafts) try dspark_gpu.GpuPass.plan(f.arena.allocator(), f, &bp, ingest_rows);
    if (o.own_prefill) try f.planPrefill(&bp, @intCast(f.opts.prefill_rows));
    const rows_cap = try batch.capFromEnv();
    if (slots > 1) try batch.Batch.plan(f, &bp, slots, rows_cap);
    // TF_DSV41_SLOT_DRAFTS=1: DSpark over every live slot (off: drafts are refused with several slots)
    const slot_drafts = o.drafts and slots > 1 and (try dspark_rows.enabled());
    const group = if (slot_drafts) try dspark_rows.groupFromEnv(f.cfg.*.dspark_block) else 1;
    if (slot_drafts) try dspark_slots.SlotPass.plan(f.arena.allocator(), f, &bp, slots, group);
    return .{ .bp = bp, .ingest_rows = ingest_rows, .rows_cap = rows_cap, .slot_drafts = slot_drafts, .group = group };
}

/// Mirrors Runner.bind: external persistent roles need no allocation; pool buffers have their own owner.
pub fn pending(p: *const buffers.Plan, runner: anytype) u64 {
    var bytes: u64 = 64 << 20;
    for (p.sizes.keys(), p.sizes.values()) |role, size| {
        if (buffers.scopeOf(role) == .persistent) {
            if (std.mem.startsWith(u8, role, "s.kv.") or runner.addressOf(role) != null) continue;
        }
        bytes += std.mem.alignForward(u64, size, 256);
    }
    return bytes;
}

test "boot plan windows cover one through the prefill rows or a verify window, whichever is longer" {
    var buf: [64]u32 = undefined;
    try std.testing.expectEqualSlices(u32, &.{ 1, 2, 3, 4 }, windows(&buf, 4, 2));
    try std.testing.expectEqual(@as(usize, 17), windows(&buf, 4, 16).len);
    try std.testing.expectEqual(@as(u32, 16), windows(&buf, 16, 8)[15]);
}

test "boot plan growth counts scopes and skips exact external reuse and pool ownership" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var p: buffers.Plan = .{ .a = a };
    for ([_][]const u8{ "s.form", "s.kept", "s.kv.comp.L2", "w.row", "L.scratch" }) |role| try p.sizes.put(a, role, 257);
    const R = struct {
        pub fn addressOf(_: @This(), role: []const u8) ?u64 {
            return if (std.mem.eql(u8, role, "s.kept")) 16 else null;
        }
    };
    try std.testing.expectEqual(@as(u64, (64 << 20) + 3 * 512), pending(&p, R{}));
}
