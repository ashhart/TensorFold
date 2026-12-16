//! Batched DFlash2 verify: the RowMeta wire record against the Metal layout, and checked dispatch extents.
const std = @import("std");
const t = std.testing;
const bd = @import("batched_dflash2");
const packer = bd.packer;
const dispatch = bd.dispatch;
const row_meta = bd.row_meta;
const RowMeta = row_meta.RowMeta;

const small: packer.Geometry = .{
    .hidden = 64,
    .vocab = 48,
    .q_heads = 4,
    .kv_heads = 2,
    .head_dim = 16,
    .page_tokens = 4,
    .max_context = 512,
};

test "RowMeta matches the MSL struct: eight uints, 32-byte stride, every offset" {
    try t.expectEqual(@as(usize, 32), @sizeOf(RowMeta));
    try t.expectEqual(@as(usize, 4), @alignOf(RowMeta));
    try t.expectEqual(@as(usize, 0), @offsetOf(RowMeta, "stream_idx"));
    try t.expectEqual(@as(usize, 4), @offsetOf(RowMeta, "slot"));
    try t.expectEqual(@as(usize, 8), @offsetOf(RowMeta, "row_in_stream"));
    try t.expectEqual(@as(usize, 12), @offsetOf(RowMeta, "token_id"));
    try t.expectEqual(@as(usize, 16), @offsetOf(RowMeta, "abs_pos"));
    try t.expectEqual(@as(usize, 20), @offsetOf(RowMeta, "causal_limit"));
    try t.expectEqual(@as(usize, 24), @offsetOf(RowMeta, "page_off"));
    try t.expectEqual(@as(usize, 28), @offsetOf(RowMeta, "page_cnt"));
    const msl = "struct RowMeta { uint stream_idx; uint slot; uint row_in_stream; uint token_id; uint abs_pos; " ++
        "uint causal_limit; uint page_off; uint page_cnt; };";
    try t.expectEqualStrings(msl, row_meta.msl_declaration);
    const at = std.mem.indexOf(u8, dispatch.msl_contract_source, "struct RowMeta {").?;
    const end = std.mem.indexOfPos(u8, dispatch.msl_contract_source, at, "};").?;
    var fields = std.mem.tokenizeAny(u8, dispatch.msl_contract_source[at + "struct RowMeta {".len .. end], " ;");
    inline for (@typeInfo(RowMeta).@"struct".field_names) |name| {
        try t.expectEqualStrings("uint", fields.next().?);
        try t.expectEqualStrings(name, fields.next().?);
        try t.expect(@FieldType(RowMeta, name) == u32);
    }
    try t.expect(fields.next() == null);
}

test "row metadata is sized from RowMeta and every host row is encoded into it" {
    const a = t.allocator;
    const pages = [_]u32{ 0, 1, 2, 3, 4 };
    const specs = [_]packer.RequestSpec{
        .{ .request_id = 7, .slot = 3, .anchor_token = 5, .draft_tokens = &.{ 6, 7 }, .kv_len = 9, .page_table = &pages, .max_pages_total = 8 },
        .{ .request_id = 8, .slot = 1, .anchor_token = 1, .draft_tokens = &.{}, .kv_len = 2, .page_table = &pages, .max_pages_total = 8 },
    };
    var batch = try packer.pack(a, small, &specs, 1 << 30);
    defer batch.deinit(a);
    try t.expectEqual(@as(u64, batch.row_count) * @sizeOf(RowMeta), batch.plan.row_meta_bytes);
    const bytes = try a.alignedAlloc(u8, .of(RowMeta), @intCast(batch.plan.row_meta_bytes));
    defer a.free(bytes);
    try t.expectError(error.BufferSizeOverflow, row_meta.encodeRows(&batch, bytes[0 .. bytes.len - 1]));
    try row_meta.encodeRows(&batch, bytes);
    for (batch.activeRows(), std.mem.bytesAsSlice(RowMeta, bytes)) |row, wire| {
        const want = [_]u32{ row.stream_index, row.slot, row.row_in_stream, row.token_id, row.abs_pos, row.causal_limit, row.page_table_offset, row.page_count };
        try t.expectEqualSlices(u32, &want, &std.mem.bytesToValue([8]u32, std.mem.asBytes(&wire)));
    }
    const second = std.mem.bytesAsSlice(RowMeta, bytes)[3];
    try t.expect(second.stream_idx == 1 and second.slot == 1 and second.token_id == 1 and second.causal_limit == 3);
}

test "dispatch extents: ceiling division, products and narrowing are checked at their boundaries" {
    const max = std.math.maxInt(u32);
    try t.expectEqual(@as(u32, 1), try dispatch.ceilDiv(1, 32));
    try t.expectEqual(@as(u32, 1), try dispatch.ceilDiv(32, 32));
    try t.expectEqual(@as(u32, 2), try dispatch.ceilDiv(33, 32));
    try t.expectEqual(@as(u32, 1 << 27), try dispatch.ceilDiv(max, 32));
    try t.expectEqual(@as(u32, (1 << 27) - 1), try dispatch.ceilDiv(max - 31, 32));
    try t.expectEqual(@as(u32, 1 << 27), try dispatch.ceilDiv(max - 30, 32));
    try t.expectError(error.InvalidGrid, dispatch.ceilDiv(5, 0));
    try t.expectEqual(@as(usize, 1), try dispatch.extent(&.{}));
    try t.expectError(error.ExtentOverflow, dispatch.extent(&.{ 1 << 32, 1 << 32 }));
    try t.expectError(error.ExtentOverflow, dispatch.extent(&.{ std.math.maxInt(u64), 2 }));

    var wide = small;
    wide.vocab = max;
    const batch: packer.PackedBatch = .{ .geometry = wide, .stream_count = 1, .row_count = 1 };
    const plan = try dispatch.DispatchPlan.build(&batch, .{});
    try t.expectEqual(@as(u32, 1 << 27), plan.head_grid.grid_vocab_tiles);

    const huge: packer.Geometry = .{
        .hidden = 65536 * 65534,
        .vocab = 1,
        .q_heads = 65536,
        .kv_heads = 65536,
        .head_dim = 65534,
        .page_tokens = max,
        .max_context = 1,
    };
    try huge.check();
    const pool: dispatch.PagedKvPool = .{ .geo = huge, .num_pages = 2, .k_pages = &.{}, .v_pages = &.{} };
    try t.expectError(error.ExtentOverflow, pool.validate());
    const one: dispatch.PagedKvPool = .{ .geo = huge, .num_pages = 1, .k_pages = &.{}, .v_pages = &.{} };
    try t.expectError(error.InvalidKvPool, one.validate());
}

test "paged KV slices refuse a page, row or head outside the pool instead of indexing past it" {
    var k: [2 * 4 * 2 * 16]f32 = undefined;
    for (&k, 0..) |*x, i| x.* = @floatFromInt(i);
    const pool: dispatch.PagedKvPool = .{ .geo = small, .num_pages = 2, .k_pages = &k, .v_pages = &k };
    try pool.validate();
    const last = try pool.sliceKey(1, 3, 1);
    try t.expectEqual(@as(usize, 16), last.len);
    try t.expectEqual(@as(f32, @floatFromInt(k.len - 16)), last[0]);
    try t.expectError(error.InvalidKvPool, pool.sliceKey(2, 0, 0));
    try t.expectError(error.InvalidKvPool, pool.sliceVal(0, 4, 0));
    try t.expectError(error.InvalidKvPool, pool.sliceVal(0, 0, 2));
    const short: dispatch.PagedKvPool = .{ .geo = small, .num_pages = 2, .k_pages = k[0 .. k.len - 1], .v_pages = &k };
    try t.expectError(error.InvalidKvPool, short.sliceKey(1, 3, 1));
}
