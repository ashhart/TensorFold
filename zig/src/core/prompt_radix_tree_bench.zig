//! Time text-only prompt radix walks, checking the matched pages and their IDs.
const std = @import("std");
const radix = @import("prompt_radix_tree.zig");
const Mode = enum { hit, late_edit, early_edit };

fn snapshots(ptr: *anyopaque) radix.Snapshots {
    return .{ .ptr = ptr, .vtable = &.{
        .bytes = struct {
            fn f(_: *anyopaque, _: u32) u64 {
                return 0;
            }
        }.f,
        .save = struct {
            fn f(_: *anyopaque, _: ?*anyopaque, _: u32) anyerror!radix.Saved {
                return error.UnexpectedSave;
            }
        }.f,
        .restore = struct {
            fn f(_: *anyopaque, _: ?*anyopaque, _: radix.Saved) anyerror!void {
                return error.UnexpectedRestore;
            }
        }.f,
        .drop = struct {
            fn f(_: *anyopaque, _: radix.Saved) void {}
        }.f,
    } };
}

fn pages(ptr: *anyopaque) radix.Pages {
    const Ops = struct {
        fn noop(_: *anyopaque, _: u32) void {}
        fn holders(_: *anyopaque, _: u32) u32 {
            return 1;
        }
        fn available(_: *anyopaque) usize {
            return 0;
        }
    };
    return .{ .ptr = ptr, .bytes = 1, .vtable = &.{ .retain = Ops.noop, .release = Ops.noop, .holders = Ops.holders, .available = Ops.available } };
}

pub fn main(init: std.process.Init) !void {
    const a = init.gpa;
    const io = init.io;
    const args = try init.minimal.args.toSlice(init.arena.allocator());
    if (args.len != 6) return error.ExpectedModeTokensPageLookaheadIterations;
    const mode = std.meta.stringToEnum(Mode, args[1]) orelse return error.UnknownMode;
    const tokens = try std.fmt.parseInt(usize, args[2], 10);
    const page = try std.fmt.parseInt(usize, args[3], 10);
    const ahead = try std.fmt.parseInt(usize, args[4], 10);
    const iterations = try std.fmt.parseInt(usize, args[5], 10);
    if (page == 0 or tokens / page < 3 or tokens % page != 0 or iterations == 0) return error.InvalidShape;
    const np = tokens / page;
    const cached = try a.alloc(u32, tokens + ahead);
    defer a.free(cached);
    const ids = try a.alloc(u32, np);
    defer a.free(ids);
    const path = try a.alloc(u32, np);
    defer a.free(path);
    for (cached, 0..) |*value, i| value.* = @intCast(i % 151_000 + 1);
    for (ids, 0..) |*id, i| id.* = @intCast(i);
    const text = try a.dupe(u32, cached);
    defer a.free(text);
    const edit: ?usize = switch (mode) {
        .hit => null,
        .early_edit => page + ahead,
        .late_edit => tokens - page + ahead,
    };
    if (edit) |at| text[at] ^= 0x8000_0000;
    const want = if (edit) |at| (at - ahead) / page else np;

    var owner: u8 = 0;
    var tree = try radix.Tree.init(a, snapshots(&owner), pages(&owner), page, ahead, 1);
    defer tree.deinit();
    _ = try tree.insert(.{ .tokens = cached }, ids, path);
    const key: radix.Key = .{ .tokens = text };
    var last: ?*radix.Node = null;
    const initial = tree.heldPrefix(key, np, path, &last);
    if (initial != want or !std.mem.eql(u32, ids[0..want], path[0..initial])) return error.WrongPrefix;
    var digest: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(std.mem.sliceAsBytes(path[0..initial]), &digest, .{});

    const start = std.Io.Clock.awake.now(io);
    for (0..iterations) |_| {
        std.mem.doNotOptimizeAway(text.ptr);
        const matched = tree.have(key);
        if (matched != want) return error.WrongPrefix;
        std.mem.doNotOptimizeAway(matched);
    }
    const ns = start.durationTo(std.Io.Clock.awake.now(io)).nanoseconds;
    std.debug.print("{d} {d} {s}\n", .{ ns, initial, &std.fmt.bytesToHex(digest, .lower) });
}
