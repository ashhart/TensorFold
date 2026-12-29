//! Pending disk writes obey the requested cache representation.
const std = @import("std");
const pc = @import("prompt_cache.zig");
const rows = @import("rows_store.zig");
const prefetch = @import("rows_prefetch.zig");
const Fake = @import("rows_fake.zig").Fake;
const Name = rows.chain.Name;
const Allocator = std.mem.Allocator;
const gpa = std.testing.allocator;
const t = std.testing;
const rules: pc.Rules = .{ .lookahead = 1, .min_prompt = 0, .min_gap = 1 };

test "pending disk writes are filtered by the requested snapshot representation" {
    const Disk = struct {
        fn draftable(_: *anyopaque, at: u32) bool {
            return at != 24;
        }
        fn representationAware(_: *anyopaque) bool {
            return true;
        }
    };
    const ImageFns = struct {
        fn parts(_: *anyopaque, _: u32, _: *std.ArrayList(rows.image.Part), _: Allocator) anyerror!void {}
        fn gather(_: *anyopaque, _: pc.Saved, _: []const rows.image.Range, _: []u8) anyerror!void {}
        fn blank(_: *anyopaque, _: u32) anyerror!pc.Saved {
            return error.UnusedImage;
        }
        fn scatter(_: *anyopaque, _: pc.Saved, _: []const rows.image.Range, _: []const u8) anyerror!void {}
    };
    const image: rows.Image = .{ .parts = ImageFns.parts, .gather = ImageFns.gather, .blank = ImageFns.blank, .scatter = ImageFns.scatter };

    var f: Fake = .{ .gpa = gpa };
    var family = f.snapshots();
    var family_vtable = family.vtable.*;
    family_vtable.disk_draftable = Disk.draftable;
    family_vtable.representation_aware = Disk.representationAware;
    family.vtable = &family_vtable;
    var store = pc.Store.init(gpa, family, rules, 1 << 20);
    // This test installs a stack-only fake Rows value without starting its worker.
    defer {
        store.disk = null;
        store.deinit();
    }

    var worker: rows.write.io.Worker = .{ .dir = undefined, .io = undefined, .limit = 0, .thread = undefined };
    var disk: rows.Rows = .{
        .gpa = gpa,
        .family = family,
        .img = &image,
        .root = &.{},
        .dir = undefined,
        .keying = .{ .identity = 7, .block = rows.block_tokens, .lookahead = 1 },
        .cap = 1 << 20,
        .daily = 0,
        .worker = &worker,
    };
    store.disk = &disk;

    var prompt_words = [_]u32{ 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32 };
    const target_name: Name = @splat(24);
    const full_name: Name = @splat(16);
    var target_job: rows.write.io.Job = .{
        .arena = undefined,
        .id = 1,
        .generation = 1,
        .name = target_name,
        .at = 24,
        .shared = false,
        .tokens = prompt_words[0..25],
        .spans = &.{},
        .starts = &.{},
        .wants = &.{},
        .files = &.{},
        .bytes = 0,
        .staged = 0,
    };
    var full_job: rows.write.io.Job = .{
        .arena = undefined,
        .id = 2,
        .generation = 1,
        .name = full_name,
        .at = 16,
        .shared = false,
        .tokens = prompt_words[0..17],
        .spans = &.{},
        .starts = &.{},
        .wants = &.{},
        .files = &.{},
        .bytes = 0,
        .staged = 0,
    };
    worker.slots[0] = &target_job;
    worker.slots[1] = &full_job;

    const drafted = prefetch.writingFor(&store, &prompt_words, &.{}, &.{}, true) orelse return error.MissingDraftWrite;
    try t.expectEqualSlices(u8, &full_name, &drafted);
    const plain = prefetch.writingFor(&store, &prompt_words, &.{}, &.{}, false) orelse return error.MissingPlainWrite;
    try t.expectEqualSlices(u8, &target_name, &plain);
}
