//! Which file a module comes from when a TFQ6 pack is present, and the packs Ling refuses. No GPU, no files.
const std = @import("std");
const io_mod = @import("native_graph_io.zig");
const native = @import("native_tfq6.zig");
const files = @import("native_tfq6_test.zig");
const format = @import("tfq6").format;

const t = std.testing;
const module = "model.layers.0.attention.";

/// A reader over one TFQ6 shard in memory and safetensors that hold `plain`; no buffer or mapping is touched.
const Fixture = struct {
    bytes: []u8,
    dense: native.Dense,
    reader: io_mod.Reader,

    fn init(f: *Fixture, packed_names: []const files.Spec, plain: []const []const u8) !void {
        f.bytes = try files.build(t.allocator, packed_names, 11);
        errdefer t.allocator.free(f.bytes);
        f.dense = .{};
        try f.dense.shards.append(t.allocator, .{ .file = undefined, .buf = undefined, .view = try format.validateTfp6Shard(f.bytes) });
        errdefer f.dense.shards.deinit(t.allocator);
        f.reader = .{ .a = t.allocator, .arena = .init(t.allocator), .tfq6 = &f.dense };
        errdefer f.reader.arena.deinit();
        for (plain) |name| try f.reader.where.put(f.reader.arena.allocator(), name, 0);
    }

    fn deinit(f: *Fixture) void {
        f.reader.arena.deinit();
        f.dense.shards.deinit(t.allocator);
        t.allocator.free(f.bytes);
    }

    fn said(f: *const Fixture, text: []const u8) !void {
        if (std.mem.indexOf(u8, f.reader.why.text(), text) != null) return;
        std.debug.print("said: {s}\n", .{f.reader.why.text()});
        return error.WrongMessage;
    }
};

const qkv = [3][]const u8{ module ++ "q_proj", module ++ "k_proj", module ++ "v_proj" };

fn square(name: []const u8) files.Spec {
    return .{ .name = name, .r = 128, .c = 128 };
}

test "Ling TFQ6 stack: q, k and v all in the pack are taken in that order, and all in the safetensors are left" {
    var f: Fixture = undefined;
    // stored in another order than they are stacked in
    try f.init(&.{ square(qkv[2]), square(qkv[0]), square(qkv[1]) }, &.{});
    defer f.deinit();
    const got = (try io_mod.tfq6Stack(&f.reader, &qkv, 128, 128)).?.tfq6;
    try t.expectEqual(@as(u32, 3), got.n);
    const view = f.dense.shards.items[0].view;
    for (got.parts, qkv) |part, name| {
        const words = view.tensorWords(view.find(name).?);
        try t.expectEqual(@intFromPtr(words.ptr) - @intFromPtr(f.bytes.ptr), part.at.words);
    }

    var plain: Fixture = undefined;
    try plain.init(&.{square(module ++ "f_proj")}, &.{ qkv[0] ++ ".weight", qkv[1] ++ ".weight", qkv[2] ++ ".weight" });
    defer plain.deinit();
    try t.expect(try io_mod.tfq6Stack(&plain.reader, &qkv, 128, 128) == null);
    plain.reader.tfq6 = null;
    try t.expect(try io_mod.tfq6Stack(&plain.reader, &.{"a module of no file"}, 128, 128) == null);
}

test "Ling TFQ6 stack: a stack split between the two files, or a module in neither, is refused by name" {
    var f: Fixture = undefined;
    // k has its safetensors copy, which must not make up for the pack's missing one
    try f.init(&.{ square(qkv[0]), square(qkv[2]) }, &.{qkv[1] ++ ".weight"});
    defer f.deinit();
    try t.expectError(error.IncompleteTfq6Pack, io_mod.tfq6Stack(&f.reader, &qkv, 128, 128));
    try f.said(qkv[0] ++ " and the matrices stacked with it must all be TFQ6 or all be in the safetensors");

    f.reader.why = .{};
    try t.expectError(error.IncompleteTfq6Pack, io_mod.tfq6Stack(&f.reader, &.{module ++ "o_proj"}, 128, 128));
    try f.said(module ++ "o_proj is in neither the TFQ6 files nor the safetensors");
}

test "Ling TFQ6 plain matrices: one the pack holds is refused, one in the safetensors passes, one in neither is refused" {
    const gate = "model.layers.4.mlp.gate";
    var f: Fixture = undefined;
    try f.init(&.{square(gate)}, &.{module ++ "b_proj.weight"});
    defer f.deinit();
    try t.expectError(error.UnsupportedTfq6Module, io_mod.plainOnly(&f.reader, gate, 128, 128));
    try f.said(gate ++ " is read as BF16 only; leave it out of the TFQ6 files");

    f.reader.why = .{};
    try io_mod.plainOnly(&f.reader, module ++ "b_proj", 128, 128);
    try t.expectEqual(@as(usize, 0), f.reader.why.text().len);
    try t.expectError(error.IncompleteTfq6Pack, io_mod.plainOnly(&f.reader, "model.layers.5.mlp.gate", 128, 128));
    try f.said("model.layers.5.mlp.gate is in neither");
}
