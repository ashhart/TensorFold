//! Host orchestration checks for tap gating, surviving suffix offsets, snapshots, and final-layer consumers.
const std = @import("std");
const prefill = @import("cuda_prefill.zig");
const plan = @import("cuda_prefill_plan.zig");
const t = std.testing;

const Mock = struct {
    const Chain = struct { slot: usize, p0: u64, tokens: []const u32 };
    const Drafter = struct {
        ring_size: u32 = 4096,
        c: struct { taps: [2]u32 = .{ 0, 50 }, ntaps: usize = 2 } = .{},
        updates: usize = 0,
        slot: u32 = 0,
        row_off: u32 = 0,
        rows: u32 = 0,
        chunk_rows: u32 = 0,
        positions: u64 = 0,

        pub fn encodeContextPrefillAt(dr: *@This(), _: void, slot: u32, row_off: u32, rows: u32, chunk_rows: u32, pos_dev: u64) !void {
            dr.updates += 1;
            dr.slot = slot;
            dr.row_off = row_off;
            dr.rows = rows;
            dr.chunk_rows = chunk_rows;
            dr.positions = pos_dev;
        }
    };

    drafter: ?*Drafter,
    w: struct { config: struct { layers: usize = 52 } = .{} } = .{},
    s: void = {},
    sc: struct { positions: u64 = 0x1000 } = .{},
    options: plan.ForwardOptions = .{},
    emit_from: usize = 0,
    emit_count: usize = 0,

    pub fn forwardChainsWithOptions(e: *@This(), chains: []const Chain, emit_from: usize, emit_count: usize, options: plan.ForwardOptions) !void {
        try t.expectEqual(@as(usize, 1), chains.len);
        try t.expectEqual(@as(usize, 3), chains[0].slot);
        e.options = options;
        e.emit_from = emit_from;
        e.emit_count = emit_count;
    }
};

test "prefill orchestration: discard early taps and context updates together" {
    var dr: Mock.Drafter = .{};
    dr.c.taps[1] = 51;
    var e: Mock = .{ .drafter = &dr };
    const tokens: [4096]u32 = @splat(1);
    try prefill.runChunk(&e, 3, 0, &tokens, .{ .total_len = 16384, .done = false });
    try t.expectEqualDeep(plan.ForwardOptions{ .write_taps = false, .kv_only_final_layer = true }, e.options);
    try t.expectEqual(@as(usize, 0), dr.updates);
}

test "prefill orchestration: boundary suffix passes the unoffset positions pointer" {
    var dr: Mock.Drafter = .{};
    var e: Mock = .{ .drafter = &dr };
    const tokens: [4096]u32 = @splat(1);
    try prefill.runChunk(&e, 3, 4096, &tokens, .{ .total_len = 10000, .done = false });
    try t.expect(e.options.write_taps and e.options.kv_only_final_layer);
    try t.expectEqual(@as(usize, 1), dr.updates);
    try t.expectEqual(@as(u32, 3), dr.slot);
    try t.expectEqual(@as(u32, 1808), dr.row_off);
    try t.expectEqual(@as(u32, 2288), dr.rows);
    try t.expectEqual(@as(u32, 4096), dr.chunk_rows);
    try t.expectEqual(e.sc.positions, dr.positions);
    try prefill.runChunk(&e, 3, 8192, tokens[0..1808], .{ .total_len = 10000, .done = true });
    try t.expect(e.options.write_taps and !e.options.kv_only_final_layer);
    try t.expectEqual(@as(u32, 0), dr.row_off);
    try t.expectEqual(@as(u32, 1808), dr.rows);
    try t.expectEqual(@as(usize, 1807), e.emit_from);
    try t.expectEqual(@as(usize, 1), e.emit_count);
}

test "prefill orchestration: snapshot and incremental guards retain all context rows" {
    var dr: Mock.Drafter = .{};
    dr.c.taps[1] = 51;
    var e: Mock = .{ .drafter = &dr };
    const tokens: [4096]u32 = @splat(1);
    for ([_]prefill.ChunkOptions{
        .{ .total_len = 16384, .done = false, .snapshots = true },
        .{ .done = false },
    }) |options| {
        try prefill.runChunk(&e, 3, 0, &tokens, options);
        try t.expect(e.options.write_taps and !e.options.kv_only_final_layer);
        try t.expectEqual(@as(u32, 0), dr.row_off);
        try t.expectEqual(@as(u32, 4096), dr.rows);
    }
    try t.expectEqual(@as(usize, 2), dr.updates);
}

test "prefill orchestration: live final taps and hidden output consumers veto the layer skip" {
    var dr: Mock.Drafter = .{};
    var e: Mock = .{ .drafter = &dr };
    const tokens = [_]u32{ 1, 2 };
    try prefill.runChunk(&e, 3, 0, &tokens, .{ .total_len = 4, .done = false });
    try t.expect(e.options.kv_only_final_layer);
    dr.c.taps[1] = 51;
    try prefill.runChunk(&e, 3, 0, &tokens, .{ .total_len = 4, .done = false });
    try t.expect(!e.options.kv_only_final_layer);
    e.drafter = null;
    try prefill.runChunk(&e, 3, 0, &tokens, .{ .total_len = 4, .done = false, .final_output_needed = true });
    try t.expect(!e.options.kv_only_final_layer);
    try prefill.runChunk(&e, 3, 0, &tokens, .{ .total_len = 4, .done = false });
    try t.expect(e.options.kv_only_final_layer and !e.options.write_taps);
}

test "prefill graphs: skipped and complete zero-logit forwards have distinct keys" {
    const Key = @import("cuda_graph.zig").Key;
    const full: Key = .{ .slot = 3, .rows = 2, .emit_from = 0, .emit_count = 0, .has_taps = false, .has_cvec = false };
    var skipped = full;
    skipped.kv_only_final_layer = true;
    try t.expect(!std.meta.eql(full, skipped));
    skipped = full;
    skipped.has_taps = true;
    try t.expect(!std.meta.eql(full, skipped));
}
