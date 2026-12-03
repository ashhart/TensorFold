//! The existing copy oracle exercises real four-tap lane handoff; it does not emulate a learned drafter.
const std = @import("std");
const lanes = @import("lanes");
const gpa = std.testing.allocator;
pub const CopyDrafter = struct {
    kind: []const u8,
    oracle: []const u32,
    prompt_len: usize,
    held_toks: std.AutoHashMapUnmanaged(*lanes.Stream, [4]u32) = .empty,
    held_len: std.AutoHashMapUnmanaged(*lanes.Stream, usize) = .empty,

    pub fn drafter(x: *CopyDrafter) lanes.drafter.Drafter {
        return .{ .kind = x.kind, .ptr = x, .vtable = &.{ .taps = taps, .facts = facts, .open = open, .absorb = absorb, .hold = hold, .held = held, .release = release } };
    }
    fn self(ptr: *anyopaque) *CopyDrafter {
        return @ptrCast(@alignCast(ptr));
    }
    fn taps(_: *anyopaque) []const u32 {
        return &.{ 5, 23, 41, 48 };
    }
    fn facts(_: *anyopaque) lanes.drafter.Facts {
        return .{ .depth = 4, .step_ms = 0.01, .prior = &.{ 0.9, 0.9, 0.9, 0.9 } };
    }
    fn open(ptr: *anyopaque, s: *lanes.Stream) !void {
        const x = self(ptr);
        try x.held_toks.put(gpa, s, .{ 1, 2, 3, 4 });
        try x.held_len.put(gpa, s, 0);
    }
    fn absorb(_: *anyopaque, _: []const lanes.drafter.Absorb) !void {}
    fn hold(ptr: *anyopaque, list: []const lanes.drafter.Hold) !void {
        const x = self(ptr);
        for (list) |it| {
            const p = it.pending;
            const step = it.position -| x.prompt_len;
            const g0 = if (step < x.oracle.len) x.oracle[step] else (p + 1) % 100;
            const g1 = if (step + 1 < x.oracle.len) x.oracle[step + 1] else (p + 2) % 100;
            x.held_toks.getPtr(it.stream).?.* = .{ (g0 + 3) % 100, g0, g1, (g1 + 5) % 100 };
            x.held_len.getPtr(it.stream).?.* = @min(@as(usize, it.depth), 4);
        }
    }
    fn held(ptr: *anyopaque, streams: []const *lanes.Stream, out: []const []u32) !void {
        const x = self(ptr);
        for (streams, out) |s, dst| @memcpy(dst, x.held_toks.get(s).?[0..dst.len]);
    }
    fn release(ptr: *anyopaque, s: *lanes.Stream) void {
        const x = self(ptr);
        _ = x.held_toks.remove(s);
        _ = x.held_len.remove(s);
    }
    pub fn deinit(x: *CopyDrafter) void {
        x.held_toks.deinit(gpa);
        x.held_len.deinit(gpa);
    }
};
