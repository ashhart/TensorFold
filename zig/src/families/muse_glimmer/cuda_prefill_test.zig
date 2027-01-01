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

test "splitKvPlan preserves 16/8-split arithmetic for existing dense, Q4, and NVFP4 formats" {
    const fwd = @import("cuda_forward.zig");
    const Dtype = @import("cuda_config.zig").Dtype;
    for ([_]Dtype{ .fp16, .bf16 }) |dt| {
        try t.expectEqual(@as(u32, 16), fwd.splitKvPlan(false, dt, 1, true).splits);
        try t.expectEqual(@as(u32, 16), fwd.splitKvPlan(false, dt, 16, true).splits);
        try t.expectEqual(@as(u32, 8), fwd.splitKvPlan(false, dt, 16, false).splits);
        try t.expectEqual(@as(u32, 16), fwd.splitKvPlan(false, dt, 32, true).splits);
        try t.expectEqual(@as(u32, 16), fwd.splitKvPlan(false, dt, 64, true).splits);
        try t.expectEqual(@as(u32, 64), fwd.splitKvPlan(false, dt, 16, true).chunk_rows);
    }
    try t.expectEqual(@as(u32, 16), fwd.splitKvPlan(true, .fp16, 1, true).splits);
    try t.expectEqual(@as(u32, 64), fwd.splitKvPlan(true, .bf16, 1, true).splits);
    try t.expectEqual(@as(u32, 16), fwd.splitKvPlan(true, .bf16, 1, true).chunk_rows);
}

test "openLane releases newly acquired slot and lane entry when vision encoding fails" {
    const be = @import("cuda_backend.zig");
    const fwd = @import("cuda_forward.zig");
    const kv_mod = @import("cuda_kv.zig");
    const vis_mod = @import("cuda_vision.zig");
    const weights = @import("cuda_weights.zig");
    const cuda = @import("cuda");
    const lanes = @import("lanes");

    var w: weights.Weights = undefined;
    w.nvfp4 = null;
    w.exl3 = null;
    var kv: kv_mod.KvCache = undefined;
    kv.plan.context = 1024;
    var eng: fwd.Engine = undefined;
    eng.w = &w;
    eng.kv = &kv;
    eng.drafter = null;
    eng.max_logit_rows = 16;
    eng.nv = .{}; // one GPU: dropLane's --tp idle hook finds no link

    var free_slots = [_]bool{true};
    var slot_logits = [_]cuda.DeviceBuffer{.{ .d = undefined, .ptr = 0x1000, .len = 64 }};
    var slot_snap_id = [_]u64{0};
    var slot_snap_at = [_]u32{0};
    var dummy_vis: vis_mod.Vision = undefined;

    var mg: be.MuseGlimmer = .{
        .gpa = t.allocator,
        .d = undefined,
        .engine = &eng,
        .vision = &dummy_vis,
        .free_slots = &free_slots,
        .slot_logits = &slot_logits,
        .slot_snap_id = &slot_snap_id,
        .slot_snap_at = &slot_snap_at,
        .host_logits = &.{},
    };
    defer mg.lanes_map.deinit(t.allocator);

    const b = mg.backend();
    const prompt = [_]u32{ 1, 2, 3, 4 };
    const bad_img = [_]lanes.stream.Image{.{ .pixels = &.{}, .gh = 2, .gw = 2, .at = 3, .tokens = 4 }};
    var s0 = try lanes.Stream.init(t.allocator, .{ .id = "bad-vis-0", .prompt = &prompt, .images = &bad_img, .max_new = 4 });
    defer s0.deinit(t.allocator);
    try t.expectError(error.InvalidVisionGrid, b.vtable.prefill(b.ptr, &s0));
    try t.expectEqual(@as(usize, 0), mg.lanes_map.count());
    try t.expect(free_slots[0]);

    var s1 = try lanes.Stream.init(t.allocator, .{ .id = "bad-vis-1", .prompt = &prompt, .images = &bad_img, .max_new = 4 });
    defer s1.deinit(t.allocator);
    try t.expectError(error.InvalidVisionGrid, b.vtable.prefill_step.?(b.ptr, &s1, 16));
    try t.expectEqual(@as(usize, 0), mg.lanes_map.count());
    try t.expect(free_slots[0]);
}

test "EXL3 BF16 lm_head keeps 16-row cuBLASLt tile at emit_from = max_batch_rows - 1" {
    const exl3_fwd = @import("cuda_exl3_forward.zig");
    const layout = @import("cuda_layout.zig");
    for ([_]usize{ 1, 4, 16, 128, 1024, 2048, 4096 }) |max_batch_rows| {
        const max_logit_rows = @min(max_batch_rows, layout.max_logit_rows);
        const normed_cap = exl3_fwd.normedCapRows(max_batch_rows);
        const logit_cap = exl3_fwd.logitCapRows(max_logit_rows);
        // Full/near-full cold prompt chunks ending on max_batch_rows - 14 .. max_batch_rows.
        const lo = max_batch_rows -| 15;
        for (lo..max_batch_rows) |emit_from| {
            try t.expectEqual(@as(u32, 16), exl3_fwd.lmHeadTileRows(emit_from, 1, 0, normed_cap, logit_cap));
        }
        // Multi-row verify / prompt-logprobs across 16-row tiles up to max_logit_rows.
        var at: usize = 0;
        while (at < max_logit_rows) : (at += 16) {
            const emit_from = max_batch_rows - max_logit_rows;
            try t.expectEqual(@as(u32, 16), exl3_fwd.lmHeadTileRows(emit_from, max_logit_rows, at, normed_cap, logit_cap));
        }
    }
}

test {
    _ = @import("cuda_vision_kernels.zig");
}
