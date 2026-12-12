//! Inkling 2 Mini prompt-cache settings for the opt-in zero-RoPE KV splice (TF_INK2_KV_SPLICE, default off).
const std = @import("std");
const api = @import("engine_api");
const backend = @import("../families/inkling2/metal/backend.zig");
const Rules = api.prompt_cache.Rules;
const VTable = api.prompt_cache.Snapshots.VTable;

/// DSpark cannot splice, and the backend refuses only after the store evicted room for the copy.
pub fn on(env_on: bool, is_dspark: bool) bool {
    return env_on and !is_dspark;
}

pub fn rules(grid: u32, kv_splice: bool, kv_splice_zero: bool) Rules {
    return .{
        .lookahead = 0,
        .planned = true,
        .grid = grid,
        .min_prompt = 0,
        .splice_min_tail = if (kv_splice) api.prompt_cache.splice.inkling2_min_tail else 0,
        .splice_zero_test = kv_splice_zero,
    };
}

/// The Store keeps this pointer past `open`, so both tables are static, never `open`'s stack.
pub fn vtable(kv_splice: bool) *const VTable {
    const M = backend.Metal;
    const T = struct {
        const plain: VTable = .{ .bytes = M.snapBytes, .save = M.snapSave, .restore = M.snapRestore, .drop = M.snapDrop };
        const spliced: VTable = blk: {
            var v = plain;
            v.splice = M.snapSplice;
            break :blk v;
        };
    };
    return if (kv_splice) &T.spliced else &T.plain;
}

fn vtableDeeper(kv_splice: bool) *const VTable {
    var pad: [512]u8 = undefined;
    std.mem.doNotOptimizeAway(&pad);
    return vtable(kv_splice);
}

test "Inkling native prompt-cache vtables are static and offer splice only under TF_INK2_KV_SPLICE" {
    const plain = vtable(false);
    const spliced = vtable(true);
    try std.testing.expect(plain.splice == null);
    try std.testing.expectEqual(@intFromPtr(&backend.Metal.snapSplice), @intFromPtr(spliced.splice.?));
    try std.testing.expectEqual(@intFromPtr(plain.save), @intFromPtr(spliced.save));
    try std.testing.expectEqual(@intFromPtr(plain.drop), @intFromPtr(spliced.drop));
    try std.testing.expect(plain != spliced);
    try std.testing.expectEqual(plain, vtableDeeper(false));
    try std.testing.expectEqual(spliced, vtableDeeper(true));
}

const RefusingSplice = struct {
    gpa: std.mem.Allocator,
    splice_calls: usize = 0,

    fn bytes(_: *anyopaque, at: u32) u64 {
        return @as(u64, at) * 4;
    }
    fn save(ptr: *anyopaque, _: ?*anyopaque, _: u32) anyerror!api.prompt_cache.Saved {
        const f: *RefusingSplice = @ptrCast(@alignCast(ptr));
        return try f.gpa.create(u8);
    }
    fn restore(_: *anyopaque, _: ?*anyopaque, _: api.prompt_cache.Saved) anyerror!void {}
    fn drop(ptr: *anyopaque, saved: api.prompt_cache.Saved) void {
        const f: *RefusingSplice = @ptrCast(@alignCast(ptr));
        f.gpa.destroy(@as(*u8, @ptrCast(saved)));
    }
    /// Refuses like `Metal.snapSplice` does for DSpark, after the store has already made room.
    fn splice(ptr: *anyopaque, _: api.prompt_cache.Saved, _: []const api.prompt_cache.splice.Hole) anyerror!api.prompt_cache.Saved {
        const f: *RefusingSplice = @ptrCast(@alignCast(ptr));
        f.splice_calls += 1;
        return error.SpliceUnsupportedDrafter;
    }
};

test "Inkling native DSpark keeps KV splice off so a spliceable prompt evicts no cached snapshot" {
    const a = std.testing.allocator;
    try std.testing.expect(!on(true, true));
    try std.testing.expect(on(true, false));
    try std.testing.expect(!on(false, false));
    const ancestor = try a.alloc(u32, 4096);
    defer a.free(ancestor);
    for (ancestor, 0..) |*tok, i| tok.* = @intCast(1000 + i);
    var other: [300]u32 = undefined;
    for (&other, 0..) |*tok, i| tok.* = @intCast(70000 + i);
    // Delete [600, 1339) and append a reply: spliceable when splice is on (tail 2501 >= 1027).
    var compacted: std.ArrayList(u32) = .empty;
    defer compacted.deinit(a);
    try compacted.appendSlice(a, ancestor[0..600]);
    try compacted.appendSlice(a, ancestor[1339..3840]);
    try compacted.appendSlice(a, &.{ 99001, 99002 });
    // The DSpark case, then the ungated control that shows a refused splice evicts first.
    for ([_]bool{ true, false }) |is_dspark| {
        const kv_splice = on(true, is_dspark);
        var fake: RefusingSplice = .{ .gpa = a };
        const F = RefusingSplice;
        const table: VTable = .{ .bytes = F.bytes, .save = F.save, .restore = F.restore, .drop = F.drop, .splice = if (vtable(kv_splice).splice != null) F.splice else null };
        // Both kept (16,384 B) plus a 3,101-token splice (12,404 B) overflow 28,000; evicting the other fits.
        var store = api.prompt_cache.Store.init(a, .{ .ptr = &fake, .vtable = &table }, rules(256, kv_splice, false), 28000);
        defer store.deinit();
        try std.testing.expect(store.keep(ancestor, 3840, null, &.{}, &.{}));
        try std.testing.expect(store.keep(&other, 256, null, &.{}, &.{}));
        const l = try store.lookupUser(a, compacted.items, @intCast(compacted.items.len), 0, 0, 0, &.{}, &.{}, &.{});
        defer a.free(l.marks);
        if (l.entry) |e| store.release(e);
        try std.testing.expectEqual(@as(usize, if (is_dspark) 0 else 1), fake.splice_calls);
        try std.testing.expectEqual(@as(u64, if (is_dspark) 0 else 1), store.counts.evicted);
        try std.testing.expectEqual(@as(usize, if (is_dspark) 2 else 1), store.entries.items.len);
    }
}
