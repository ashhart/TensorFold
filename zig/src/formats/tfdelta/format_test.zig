//! The pack's header at its documented offsets, and an index that contradicts itself refused field by field.
const std = @import("std");
const format = @import("format.zig");
const manifest = @import("manifest.zig");
const t = std.testing;
const Sha256 = std.crypto.hash.sha2.Sha256;

test "the header keeps its documented offsets and refuses what it cannot account for" {
    const header: format.Header = .{
        .payload_bytes = 0x0102030405,
        .index_bytes = 0x0607,
        .source = @splat(0xaa),
        .target = @splat(0xbb),
        .index = @splat(0xcc),
    };
    const size = format.header_bytes + header.payload_bytes + header.index_bytes;
    const bytes = header.write();
    try t.expectEqualSlices(u8, "TFDELTA\x00", bytes[0..8]);
    try t.expectEqualSlices(u8, &.{ 1, 0, 0, 0, 0, 0, 0, 0 }, bytes[8..16]);
    try t.expectEqualSlices(u8, &.{ 5, 4, 3, 2, 1, 0, 0, 0 }, bytes[16..24]);
    try t.expectEqualSlices(u8, &.{ 7, 6, 0, 0, 0, 0, 0, 0 }, bytes[24..32]);
    try t.expect(std.mem.allEqual(u8, bytes[32..64], 0xaa));
    try t.expect(std.mem.allEqual(u8, bytes[64..96], 0xbb));
    try t.expect(std.mem.allEqual(u8, bytes[96..128], 0xcc));
    try t.expect(std.meta.eql(header, try format.Header.read(&bytes, size)));

    for ([_]u64{ 0, 127, size - 1, size + 1 }) |wrong| {
        try t.expectError(error.CorruptPack, format.Header.read(&bytes, wrong));
    }
    const damage = [_]struct { at: usize, value: u8, refusal: format.Error }{
        .{ .at = 0, .value = 't', .refusal = error.NotDeltaPack },
        .{ .at = 7, .value = '1', .refusal = error.NotDeltaPack },
        .{ .at = 8, .value = 2, .refusal = error.UnsupportedPackVersion },
        .{ .at = 12, .value = 1, .refusal = error.CorruptPack },
        .{ .at = 23, .value = 0xff, .refusal = error.CorruptPack },
    };
    for (damage) |d| {
        var bad = bytes;
        bad[d.at] = d.value;
        try t.expectError(d.refusal, format.Header.read(&bad, size));
    }
    var huge = header;
    huge.index_bytes = format.max_index_bytes + 1;
    const huge_size = format.header_bytes + huge.payload_bytes + huge.index_bytes;
    try t.expectError(error.IndexTooLarge, format.Header.read(&huge.write(), huge_size));
    huge.payload_bytes = std.math.maxInt(u64);
    try t.expectError(error.CorruptPack, format.Header.read(&huge.write(), huge_size));
}

/// A well-formed index with one op of each kind. Its digests stand for contents that are never read here.
const Draft = struct {
    source: [2]manifest.File,
    target: [3]manifest.File,
    ops: [4]format.Op,
    payload_bytes: u64 = 30,

    fn init() Draft {
        const digest: manifest.Digest = @splat(7);
        const copied: format.Span = .{ .file = 0, .at = 40, .len = 60, .sha256 = digest };
        const base: format.Span = .{ .file = 1, .at = 30, .len = 10, .sha256 = digest };
        const dropped: format.Span = .{ .file = 1, .at = 0, .len = 40, .sha256 = digest };
        const patch: format.Payload = .{ .at = 0, .len = 12, .sha256 = digest };
        const added: format.Payload = .{ .at = 12, .len = 18, .sha256 = digest };
        return .{
            .source = .{
                .{ .path = "a", .size = 100, .sha256 = digest },
                .{ .path = "b", .size = 40, .sha256 = digest },
            },
            .target = .{
                .{ .path = "a", .size = 60, .sha256 = digest },
                .{ .path = "c", .size = 0, .sha256 = digest },
                .{ .path = "d/e", .size = 50, .sha256 = digest },
            },
            .ops = .{
                .{ .kind = .copy_exact, .role = .header, .len = 60, .sha256 = digest, .source = copied },
                .{ .kind = .xor_rle_patch, .role = .tensor, .stride = 2, .name = "w", .len = 20, .sha256 = digest, .source = base, .payload = patch },
                .{ .kind = .add_tensor, .role = .gap, .stride = 1, .len = 30, .sha256 = digest, .payload = added },
                .{ .kind = .drop_tensor, .role = .tensor, .name = "gone", .len = 40, .sha256 = digest, .source = dropped },
            },
        };
    }

    fn contents(self: *const Draft) format.Contents {
        return .{ .source = .{ .files = &self.source }, .target = .{ .files = &self.target }, .ops = &self.ops };
    }

    fn header(self: *const Draft, index: []const u8) format.Header {
        const all = self.contents();
        var out: format.Header = .{
            .payload_bytes = self.payload_bytes,
            .index_bytes = index.len,
            .source = all.source.digest(),
            .target = all.target.digest(),
            .index = undefined,
        };
        Sha256.hash(index, &out.index, .{});
        return out;
    }

    fn parse(self: *const Draft, arena: std.mem.Allocator) !format.Contents {
        const index = try format.writeIndex(arena, self.contents());
        return format.parse(arena, self.header(index), index);
    }
};

test "an index reads back as it was written" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    const draft = Draft.init();
    const got = try draft.parse(arena.allocator());
    try t.expectEqualDeep(draft.contents(), got);
}

fn parseOnce(a: std.mem.Allocator, header: format.Header, index: []const u8) !void {
    var arena = std.heap.ArenaAllocator.init(a);
    defer arena.deinit();
    _ = try format.parse(arena.allocator(), header, index);
}

test "running out of memory while reading an index is an error, not a leak" {
    const draft = Draft.init();
    const index = try format.writeIndex(t.allocator, draft.contents());
    defer t.allocator.free(index);
    try t.checkAllAllocationFailures(t.allocator, parseOnce, .{ draft.header(index), index });
}

const Damage = enum {
    parent_path,
    absolute_path,
    hidden_path,
    device_path,
    rollback_path,
    repeated_path,
    unsorted_path,
    empty_op,
    missing_source_file,
    source_past_end,
    source_offset_wraps,
    base_longer_than_target,
    empty_base,
    odd_width,
    split_element,
    width_without_payload,
    unnamed_tensor,
    named_gap,
    dropped_gap,
    early_drop,
    op_across_files,
    short_target,
    payload_past_end,
    payload_left_over,
};

test "an index that contradicts itself is refused though every digest matches" {
    var arena = std.heap.ArenaAllocator.init(t.allocator);
    defer arena.deinit();
    for (std.enums.values(Damage)) |damage| {
        errdefer std.debug.print("damage not refused: {s}\n", .{@tagName(damage)});
        var draft = Draft.init();
        const copy = &draft.ops[0];
        const patch = &draft.ops[1];
        const add = &draft.ops[2];
        const drop = &draft.ops[3];
        switch (damage) {
            .parent_path => draft.target[2].path = "d/../../e",
            .absolute_path => draft.target[2].path = "/e",
            .hidden_path => draft.target[2].path = "d/.e",
            .device_path => draft.target[2].path = "d/nul",
            .rollback_path => draft.target[2].path = "d.TensorFold-Rollback/e",
            .repeated_path => draft.target[1].path = "a",
            .unsorted_path => draft.source[0].path = "z",
            .empty_op => copy.len = 0,
            .missing_source_file => copy.source.?.file = 2,
            .source_past_end => copy.source.?.at = 41,
            .source_offset_wraps => copy.source.?.at = std.math.maxInt(u64) - 10,
            .base_longer_than_target => {
                patch.source.?.at = 0;
                patch.source.?.len = 21;
            },
            .empty_base => patch.source.?.len = 0,
            .odd_width => add.stride = 3,
            .split_element => patch.stride = 8,
            .width_without_payload => copy.stride = 1,
            .unnamed_tensor => patch.name = "",
            .named_gap => add.name = "w",
            .dropped_gap => {
                drop.role = .gap;
                drop.name = "";
            },
            .early_drop => std.mem.swap(format.Op, add, drop),
            .op_across_files => {
                copy.source.?.at = 0;
                copy.len = 61;
            },
            .short_target => add.len = 29,
            .payload_past_end => patch.payload.?.len = 13,
            .payload_left_over => draft.payload_bytes = 31,
        }
        try t.expectError(error.CorruptPack, draft.parse(arena.allocator()));
    }
}
