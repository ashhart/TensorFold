//! Packed TP slices exercise actual offsets, cyclic ownership and immutable unit checksums.
const std = @import("std");
const node = @import("exlr8_node.zig");
const f = @import("exlr8_fixture.zig");
const meta = @import("exlr8_metadata.zig");
const xxh = @import("xxhash64.zig");
const a = std.testing.allocator;
test "EXLR8 TP slices: routed trellis and both native stores, bundled identity and corruption controls" {
    if (comptime @hasDecl(node, "slices")) try slices() else return error.MissingExlr8IndexSlices;
}
fn slices() !void {
    var arena = std.heap.ArenaAllocator.init(a);
    defer arena.deinit();
    const gpa = arena.allocator();
    for ([_]meta.Store{ .{ .trellis = 8 }, .mxfp4, .fp8b32 }) |store| {
        const trellis = store == .trellis;
        const bytes = try gpa.alloc(u8, try store.unitBytes(128));
        for (bytes, 0..) |*v, i| v.* = @truncate(37 * i + 11);
        const weights = try f.view(gpa, .{ .format = "exlr8-v4", .codebook = "mul1 0x83DCD12D, E4M3 rounding" }, &.{
            .{ .name = if (trellis) "trellis.gate.mul1" else if (store == .mxfp4) "mxfp4.gate" else "fp8b32.gate", .dtype = "U8", .shape = &.{bytes.len}, .bytes = bytes },
        });
        const units: [2]i16 = .{ 0, 0 };
        const offsets: [3]i64 = @splat(@intCast(weights.data));
        const chan: [3 * 128]f16 = @splat(1);
        const block: [3 * 3]f16 = @splat(1);
        const signs: [256]u8 = @splat(1);
        var hash = xxh.Hasher.init(0);
        hash.update(bytes);
        if (trellis) {
            hash.update(std.mem.sliceAsBytes(chan[0..128]));
            hash.update(std.mem.sliceAsBytes(block[0..1]));
        }
        const sums: [3]u64 = @splat(hash.final());
        var items: std.ArrayList(f.Item) = .empty;
        try items.appendSlice(gpa, &.{
            .{ .name = "L000.units", .dtype = "I16", .shape = &.{ 1, 2 }, .bytes = std.mem.sliceAsBytes(&units) },
            .{ .name = "L000.offset", .dtype = "I64", .shape = &.{ 1, 3 }, .bytes = std.mem.sliceAsBytes(&offsets) },
            .{ .name = "L000.checksum", .dtype = "U64", .shape = &.{ 1, 3 }, .bytes = std.mem.sliceAsBytes(&sums) },
        });
        if (trellis) try items.appendSlice(gpa, &.{
            .{ .name = "L000.chan", .dtype = "F16", .shape = &.{ 1, 3, 128 }, .bytes = std.mem.sliceAsBytes(&chan) },
            .{ .name = "L000.block", .dtype = "F16", .shape = &.{ 3, 3, 1 }, .bytes = std.mem.sliceAsBytes(&block) },
            .{ .name = "L000.signs", .dtype = "I8", .shape = &.{ 2, 128 }, .bytes = &signs },
        });
        const md = .{ .format = "exlr8-v4-index-slice", .tp = "2", .rank = "0", .k = "4", .store = if (trellis) "k4" else if (store == .mxfp4) "mxfp4" else "fp8b32", .hidden_size = "128", .moe_intermediate_size = "128", .n_routed_experts = "2", .num_hidden_layers = "1", .first_moe_layer = "0", .half_bytes = "8192", .unit_bytes = try std.fmt.allocPrint(gpa, "{d}", .{bytes.len}), .set_id = "one", .codebooks = "{\"0\":\"mul1 0x83DCD12D, E4M3 rounding\"}" };
        const view = try f.view(gpa, md, items.items);
        const slice = try node.slices.Slice.init(gpa, view, "one");
        const layer = try slice.layer(0);
        const unit = try layer.unit(weights, 0, .gate);
        try std.testing.expect(if (trellis) unit.trellis.verify() else unit.native.verify());
        try std.testing.expectError(error.Exlr8SliceIdentity, node.slices.Slice.init(gpa, view, "wrong"));
        var key: [16]u8 = undefined;
        const identity = try std.fmt.allocPrint(gpa, "tp2/{s}/rank0", .{try store.name(&key)});
        var metadata: std.json.ObjectMap = .{};
        try metadata.put(gpa, identity, try std.json.parseFromSliceLeaky(meta.Value, gpa, try std.json.Stringify.valueAlloc(gpa, md, .{}), .{}));
        var bundled_items: std.ArrayList(f.Item) = .empty;
        for (items.items) |item| {
            var copy = item;
            copy.name = try std.fmt.allocPrint(gpa, "slices.tp2.{s}.rank0.{s}", .{ try store.name(&key), item.name });
            try bundled_items.append(gpa, copy);
        }
        const container = try f.view(gpa, .{ .format = "exlr8-v4-manifest", .slices = try std.json.Stringify.valueAlloc(gpa, meta.Value{ .object = metadata }, .{}) }, bundled_items.items);
        const bundled = (try node.slices.bundled(gpa, container, 2, store, 0, "one")).?;
        try std.testing.expect(if (trellis) (try (try bundled.layer(0)).unit(weights, 0, .gate)).trellis.verify() else (try (try bundled.layer(0)).unit(weights, 0, .gate)).native.verify());
        if (trellis) {
            const base_offsets: [12]i64 = .{ @intCast(weights.data), @intCast(bytes.len), @intCast(weights.data), @intCast(bytes.len), @intCast(weights.data), @intCast(bytes.len), @intCast(weights.data), @intCast(bytes.len), @intCast(weights.data), @intCast(bytes.len), @intCast(weights.data), @intCast(bytes.len) };
            const base_sums: [6]u64 = @splat(sums[0]);
            const base_chan: [256]f16 = @splat(1);
            const base_block: [2]f16 = @splat(1);
            const base_index = try f.view(gpa, md, &.{
                .{ .name = "k4.index", .dtype = "I64", .shape = &.{ 2, 3, 1, 2 }, .bytes = std.mem.sliceAsBytes(&base_offsets) },
                .{ .name = "k4.checksum", .dtype = "U64", .shape = &.{ 2, 3, 1 }, .bytes = std.mem.sliceAsBytes(&base_sums) },
                .{ .name = "k4.gate.svh", .dtype = "F16", .shape = &.{ 2, 128 }, .bytes = std.mem.sliceAsBytes(&base_chan) },
                .{ .name = "k4.gate.su_block", .dtype = "F16", .shape = &.{ 2, 1 }, .bytes = std.mem.sliceAsBytes(&base_block) },
                .{ .name = "signs.in", .dtype = "I8", .shape = &.{128}, .bytes = signs[0..128] },
            });
            const healed_chan = @constCast(container.get("slices.tp2.k4.rank0.L000.chan").?.bytes);
            std.mem.writeInt(u16, healed_chan[0..2], @bitCast(@as(f16, 2)), .little);
            const overlay = try @import("exlr8_qheal.zig").Overlay.init(container);
            const healed_layer = try bundled.layer(0);
            try std.testing.expectError(error.Exlr8ChecksumMismatch, healed_layer.unit(weights, 0, .gate));
            const healed = try healed_layer.healedUnit(weights, base_index, overlay, 0, .gate);
            try std.testing.expectEqual(@as(f16, 2), healed.trellis.chan[0]);
            try std.testing.expect(healed.trellis.verify());
            @constCast(weights.memory)[weights.data] ^= 1;
            try std.testing.expectError(error.Exlr8ChecksumMismatch, healed_layer.healedUnit(weights, base_index, overlay, 0, .gate));
            @constCast(weights.memory)[weights.data] ^= 1;
            const bundled_sum = @constCast(container.get("slices.tp2.k4.rank0.L000.checksum").?.bytes);
            std.mem.writeInt(u64, bundled_sum[0..8], sums[0] ^ 1, .little);
            try std.testing.expectError(error.Exlr8SliceBaseMismatch, healed_layer.healedUnit(weights, base_index, overlay, 0, .gate));
        }
        @constCast(weights.memory)[weights.data] ^= 1;
        try std.testing.expectError(error.Exlr8ChecksumMismatch, layer.unit(weights, 0, .gate));
        @constCast(weights.memory)[weights.data] ^= 1;
        @constCast(view.get("L000.units").?.bytes)[0] = 1;
        try std.testing.expectError(error.BadExlr8Shard, node.slices.Slice.init(gpa, view, "one"));
    }
}
test "EXLR8 TP slices: an expert count whose block rows overflow refuses before any tensor shape" {
    var arena = std.heap.ArenaAllocator.init(a);
    defer arena.deinit();
    const gpa = arena.allocator();
    const units: [2]i16 = .{ 0, 0 };
    const offsets: [3]i64 = @splat(0);
    const sums: [3]u64 = @splat(0);
    const chan: [3 * 128]f16 = @splat(1);
    const signs: [256]u8 = @splat(1);
    const md = .{ .format = "exlr8-v4-index-slice", .tp = "1", .rank = "0", .k = "4", .store = "k4", .hidden_size = "128", .moe_intermediate_size = "128", .n_routed_experts = "18446744073709551615", .num_hidden_layers = "1", .first_moe_layer = "0", .half_bytes = "8192", .set_id = "one", .codebooks = "{\"0\":\"mul1 0x83DCD12D, E4M3 rounding\"}" };
    const items = [_]f.Item{
        .{ .name = "L000.units", .dtype = "I16", .shape = &.{ 1, 2 }, .bytes = std.mem.sliceAsBytes(&units) },
        .{ .name = "L000.offset", .dtype = "I64", .shape = &.{ 1, 3 }, .bytes = std.mem.sliceAsBytes(&offsets) },
        .{ .name = "L000.checksum", .dtype = "U64", .shape = &.{ 1, 3 }, .bytes = std.mem.sliceAsBytes(&sums) },
        .{ .name = "L000.chan", .dtype = "F16", .shape = &.{ 1, 3, 128 }, .bytes = std.mem.sliceAsBytes(&chan) },
        .{ .name = "L000.block", .dtype = "F16", .shape = &.{ 0, 3, 1 }, .bytes = &.{} },
        .{ .name = "L000.signs", .dtype = "I8", .shape = &.{ 2, 128 }, .bytes = &signs },
    };
    try std.testing.expectError(error.BadExlr8Geometry, node.slices.Slice.init(gpa, try f.view(gpa, md, &items), "one"));
    // A per-layer count is checked the same way: 2^63 - 1 experts fit but their block element count does not.
    const wide = .{ .format = "exlr8-v4-index-slice", .tp = "1", .rank = "0", .k = "4", .store = "k4", .hidden_size = "128", .moe_intermediate_size = "128", .n_routed_experts = "2", .num_hidden_layers = "1", .first_moe_layer = "0", .half_bytes = "8192", .set_id = "one", .codebooks = md.codebooks, .layer_experts = "{\"0\":9223372036854775807}" };
    try std.testing.expectError(error.BadExlr8Geometry, node.slices.Slice.init(gpa, try f.view(gpa, wide, &items), "one"));
}
