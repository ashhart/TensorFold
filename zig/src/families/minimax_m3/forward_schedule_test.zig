//! MiniMax-M3's shared forward schedule over a symbolic recording binding, pinning the layer order.
const std = @import("std");
const sched = @import("forward_schedule.zig");

const pinned_calls = @embedFile("fixtures/forward_schedule_calls.txt");

const Rec = struct {
    gpa: std.mem.Allocator,
    out: std.ArrayList(u8) = .empty,
    layer_count: usize,
    row_count: usize,
    tail_row: usize,
    fail_at: ?usize = null,

    fn deinit(r: *Rec) void {
        r.out.deinit(r.gpa);
    }

    pub fn layers(r: *const Rec) usize {
        return r.layer_count;
    }

    pub fn rows(r: *const Rec) usize {
        return r.row_count;
    }

    pub fn tail(r: *const Rec) usize {
        return r.tail_row;
    }

    pub fn embed(r: *Rec) !void {
        try r.out.appendSlice(r.gpa, "embed\n");
    }

    pub fn images(r: *Rec) !void {
        try r.out.appendSlice(r.gpa, "images\n");
    }

    pub fn inputNorm(r: *Rec) !void {
        try r.out.appendSlice(r.gpa, "input_norm\n");
    }

    pub fn attnInputs(r: *Rec, i: usize) !void {
        try r.out.print(r.gpa, "attn_inputs {d}\n", .{i});
    }

    pub fn attend(r: *Rec, i: usize, from: usize) !void {
        if (r.fail_at) |x| if (x == i) return error.RecordedFail;
        try r.out.print(r.gpa, "attend {d} {d}\n", .{ i, from });
    }

    pub fn attnOut(r: *Rec, i: usize, from: usize) !void {
        try r.out.print(r.gpa, "attn_out {d} {d}\n", .{ i, from });
    }

    pub fn feedForward(r: *Rec, i: usize, from: usize) !void {
        try r.out.print(r.gpa, "ffn {d} {d}\n", .{ i, from });
    }

    pub fn afterLayer(r: *Rec, i: usize) !void {
        try r.out.print(r.gpa, "after {d}\n", .{i});
    }

    pub fn finish(r: *Rec) !void {
        try r.out.appendSlice(r.gpa, "finish\n");
    }
};

test "MiniMax-M3 forward schedule: the same layer order every binding encodes" {
    const gpa = std.testing.allocator;
    var out: std.ArrayList(u8) = .empty;
    defer out.deinit(gpa);
    // tail 0: a decode window in full; tail < rows: the last layer's unread rows stop early; tail = rows: caches only
    for ([_]struct { usize, usize, usize }{ .{ 4, 6, 0 }, .{ 4, 6, 5 }, .{ 4, 6, 6 }, .{ 1, 3, 2 } }) |c| {
        var r: Rec = .{ .gpa = gpa, .layer_count = c[0], .row_count = c[1], .tail_row = c[2] };
        try sched.run(&r);
        try out.appendSlice(gpa, r.out.items);
        r.deinit();
    }
    try std.testing.expectEqualStrings(pinned_calls, out.items);
}

test "MiniMax-M3 forward schedule: a binding's error ends the forward" {
    const gpa = std.testing.allocator;
    var r: Rec = .{ .gpa = gpa, .layer_count = 4, .row_count = 6, .tail_row = 0, .fail_at = 2 };
    defer r.deinit();
    try std.testing.expectError(error.RecordedFail, sched.run(&r));
    try std.testing.expectEqualStrings("embed\nimages\ninput_norm\nattn_inputs 0\nattend 0 0\nattn_out 0 0\nffn 0 0\nafter 0\nattn_inputs 1\nattend 1 0\nattn_out 1 0\nffn 1 0\nafter 1\nattn_inputs 2\n", r.out.items);
}
