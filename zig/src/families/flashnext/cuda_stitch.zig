//! The stitched MLX8 loader's planes: each part's three planes are owned until the
//! concatenations finish, and every failure frees what the call acquired.
const std = @import("std");
const wt = @import("cuda_prompt_wt.zig");

pub const names_capacity = 6; // the most parts one stitched loader passes: more refuses

fn freePart(gpa: std.mem.Allocator, w: []u8, s: []u8, b: []u8) void {
    for ([_][]u8{ w, s, b }) |p| gpa.free(p);
}

pub fn stitch(gpa: std.mem.Allocator, store: *wt.Store, prefix: []const u8, names: []const []const u8) !struct { w: []u8, s: []u8, b: []u8, n: usize } {
    std.debug.assert(names.len <= names_capacity);
    var buf: [180]u8 = undefined;
    var ws: [names_capacity][]u8 = undefined;
    var ss: [names_capacity][]u8 = undefined;
    var bs: [names_capacity][]u8 = undefined;
    var n: usize = 0;
    errdefer for (0..n) |i| freePart(gpa, ws[i], ss[i], bs[i]); // owned parts die with the call
    for (names, 0..) |part, i| {
        const got = try wt.join3(gpa, store, &buf, prefix, part);
        ws[i] = got.w;
        ss[i] = got.s;
        bs[i] = got.b;
        n = i + 1;
    }
    // each concatenation stages with its own errdefer, so the caller owns only the finished triple
    const w = try cat(gpa, ws[0..n]);
    errdefer gpa.free(w);
    const s = try cat(gpa, ss[0..n]);
    errdefer gpa.free(s);
    const b = try cat(gpa, bs[0..n]);
    for (0..n) |i| freePart(gpa, ws[i], ss[i], bs[i]);
    return .{ .w = w, .s = s, .b = b, .n = n };
}

fn cat(gpa: std.mem.Allocator, parts: []const []const u8) ![]u8 {
    var n: usize = 0;
    for (parts) |p| n += p.len;
    const out = try gpa.alloc(u8, n);
    var at: usize = 0;
    for (parts) |p| {
        @memcpy(out[at..][0..p.len], p);
        at += p.len;
    }
    return out;
}
