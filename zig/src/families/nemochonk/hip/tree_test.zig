//! Integrated draft and target tests using the host launch recorder, without a HIP device.
const std = @import("std");
const t = std.testing;
const lanes = @import("lanes");
const be = lanes.backend;
const fixture = @import("integration_test.zig");
const Trace = fixture.Trace;
const Engine = @import("engine.zig").Engine;
const abi = @import("abi.zig");
const plan = @import("plan.zig");
const state = @import("state.zig");

test "the integrated tree exposes alternatives, verifies their own parents and commits the winning branch" {
    var e: Engine = undefined;
    const h = try fixture.fixture(&e, 3);
    defer fixture.finish(h);
    const b = h.backend();
    const tree = b.vtable.tree orelse return error.MissingTree;
    e.costs.windows = abi.log_rows;
    e.costs.step_ms = 1.6;
    for (&e.costs.window, 1..) |*cost, n| cost.* = .{ .width = @intCast(n), .ms = 40 + 3 * @as(f64, @floatFromInt(n)) };
    Trace.trace.token_rules = true;
    var s = try lanes.Stream.init(t.allocator, .{ .id = "branches", .prompt = &.{ 1, 2, 3 }, .max_new = 24 });
    defer s.deinit(t.allocator);
    defer b.release(&s);
    try b.prefill(&s);
    try b.draft(&.{.{ .stream = &s, .follow = &.{4}, .rows = null, .start = 3, .position = 4, .depth = 3 }});
    const held = (try tree(b.ptr, &s, t.allocator)) orelse return error.MissingTree;
    const tokens = held.tokens.?;
    defer t.allocator.free(tokens);
    const up = held.parents.?;
    defer t.allocator.free(up);
    try t.expect(held.count >= 2 and held.count < abi.log_rows);
    try t.expectEqual(held.count, up.len);
    try t.expectEqual(held.count, tokens.len);
    try t.expectEqual(9, tokens[0]); // The head deliberately mispredicts the first child.
    var parents: [abi.log_rows]i32 = @splat(-1);
    var positions: [abi.log_rows]u64 = @splat(4);
    var second: u32 = 0;
    for (tokens, up, 1..) |id, parent, row| {
        try t.expect(parent >= -1 and parent + 1 < row);
        parents[row] = parent + 1;
        positions[row] = positions[@intCast(parent + 1)] + 1;
        if (parent == -1 and id == 5) second = @intCast(row);
    }
    try t.expect(second > 1);
    const n = tokens.len + 1;
    const window: be.Window = .{
        .stream = &s,
        .pending = 4,
        .held = 0,
        .tokens = tokens,
        .parents = parents[0..n],
        .positions = positions[0..n],
    };
    var samples: [abi.log_rows]u32 = undefined;
    var drafts: [abi.log_rows]u32 = undefined;
    var response = [_]be.Verified{.{ .sampled = samples[0..n], .drafts = drafts[0..tokens.len] }};
    try b.verify(&.{window}, &response);
    try t.expectEqual(abi.seg_tree, Trace.trace.last_segment.flags);
    try t.expectEqual(n, Trace.trace.lm_rows);
    try t.expectEqual(5, samples[0]);
    try t.expectEqual(6, samples[second]);
    try t.expectEqualSlices(u32, tokens, response[0].drafts);
    try t.expectEqual(3, e.cache.streams[0].pos);
    try t.expectError(error.InvalidPath, b.keep(&.{window}, &.{&.{ 0, 1, second }}));
    try b.keep(&.{window}, &.{&.{ 0, second }});
    try t.expectEqual(8, Trace.count(.tf_nc_dsa_kv_compact));
    try t.expectEqual(5, e.cache.streams[0].pos);
    try t.expectEqual(second << 4, e.cache.streams[0].keep_path);
    try b.draft(&.{.{ .stream = &s, .follow = &.{ 5, 6 }, .rows = &.{ 0, second }, .start = 3, .position = 6, .depth = 0 }});
    try t.expectEqual(5, e.cache.streams[0].mtp_pos);
    try t.expect(try tree(b.ptr, &s, t.allocator) == null);
    _ = try b.queue(&s, .{ .value = 6 }, 6);
    try t.expectEqual(second << 4, Trace.trace.last_segment.keep_path);
    try t.expectEqual(2, Trace.trace.last_segment.kept);
}

test "calibration can keep a full tree with second-level siblings or prune to one node" {
    var e: Engine = undefined;
    const h = try fixture.fixture(&e, 3);
    defer fixture.finish(h);
    const b = h.backend();
    const tree = b.vtable.tree orelse return error.MissingTree;
    e.costs.windows = abi.log_rows;
    e.costs.step_ms = 0.1;
    var s = try lanes.Stream.init(t.allocator, .{ .id = "depth", .prompt = &.{ 12, 13 }, .max_new = 24 });
    defer s.deinit(t.allocator);
    defer b.release(&s);
    Trace.trace.token_rules = true;
    try b.prefill(&s);
    for ([_]f64{ 0.1, 200 }) |increment| {
        for (&e.costs.window, 1..) |*cost, n| cost.* = .{
            .width = @intCast(n),
            .ms = 40 + increment * @as(f64, @floatFromInt(n - 1)),
        };
        try b.draft(&.{.{ .stream = &s, .follow = &.{4}, .rows = null, .start = 2, .position = 3, .depth = 3 }});
        const held = (try tree(b.ptr, &s, t.allocator)) orelse return error.MissingTree;
        defer t.allocator.free(held.tokens.?);
        defer t.allocator.free(held.parents.?);
        if (increment == 200) {
            try t.expectEqual(1, held.count);
            continue;
        }
        try t.expectEqual(15, held.count);
        var expanded: [15]bool = @splat(false);
        var roots_with_children: usize = 0;
        for (held.parents.?, 0..) |p, i| {
            if (p < 0) continue;
            const parent: usize = @intCast(p);
            try t.expect(parent < i);
            if (!expanded[parent] and held.parents.?[parent] == -1) roots_with_children += 1;
            expanded[parent] = true;
        }
        try t.expect(roots_with_children >= 2);
        // An expanded sibling has a physical KV address after rows it must not read.
        const row = Trace.trace.last_mrow;
        try t.expectEqual(2, row.base_pos);
        try t.expect(@popCount(row.anc_mask) < row.pos - row.base_pos + 1);
        try t.expectEqual(2, e.cache.streams[0].mtp_pos);
    }
}

test "uncertain siblings share one head call when a further level costs more than its expected gain" {
    var e: Engine = undefined;
    const h = try fixture.fixture(&e, 3);
    defer fixture.finish(h);
    const b = h.backend();
    e.costs.windows = abi.log_rows;
    e.costs.step_ms = 1.6;
    for (&e.costs.window, 0..) |*cost, n| cost.* = .{
        .width = @intCast(n + 1),
        .ms = 40 + 6 * @as(f64, @floatFromInt(n)),
    };
    Trace.trace.token_rules = true;
    var s = try lanes.Stream.init(t.allocator, .{ .id = "siblings", .prompt = &.{ 12, 13 }, .max_new = 24 });
    defer s.deinit(t.allocator);
    defer b.release(&s);
    try b.prefill(&s);
    const before = Trace.count(.nc_lm_head);
    try b.draft(&.{.{ .stream = &s, .follow = &.{5}, .rows = null, .start = 2, .position = 3, .depth = 3 }});
    const held = (try b.vtable.tree.?(b.ptr, &s, t.allocator)) orelse return error.MissingTree;
    defer t.allocator.free(held.tokens.?);
    defer t.allocator.free(held.parents.?);
    try t.expectEqual(before + 1, Trace.count(.nc_lm_head));
    try t.expectEqualSlices(u32, &.{ 6, 7, 8 }, held.tokens.?);
    try t.expectEqualSlices(i32, &.{ -1, -1, -1 }, held.parents.?);
}

test "tree growth prices the next row against both its own delta and the measured width band" {
    var e: Engine = undefined;
    const h = try fixture.fixture(&e, 3);
    defer fixture.finish(h);
    const b = h.backend();
    e.costs.windows = abi.log_rows;
    e.costs.step_ms = 1.6;
    Trace.trace.token_rules = true;
    var s = try lanes.Stream.init(t.allocator, .{ .id = "delta", .prompt = &.{ 12, 13 }, .max_new = 24 });
    defer s.deinit(t.allocator);
    defer b.release(&s);
    try b.prefill(&s);
    // The same logits justify one child on a steady slope and two when a jump precedes a cheap fourth row.
    for ([_]u32{ 1, 2 }) |children| {
        const first = if (children == 2) [4]f64{ 48, 52, 56, 56.5 } else [4]f64{ 50, 54, 58, 62 };
        for (&e.costs.window, 0..) |*cost, n| cost.* = .{
            .width = @intCast(n + 1),
            .ms = if (n < 4) first[n] else first[3] + 6 * @as(f64, @floatFromInt(n - 3)),
        };
        const before = Trace.count(.nc_lm_head);
        try b.draft(&.{.{ .stream = &s, .follow = &.{5}, .rows = null, .start = 2, .position = 3, .depth = 3 }});
        try t.expectEqual(before + 1 + children, Trace.count(.nc_lm_head));
    }
}

test "all tree masks and GDP restores match independent parent walks, including bit 15" {
    var prng = std.Random.DefaultPrng.init(6173);
    const rand = prng.random();
    var parents: [abi.log_rows]i32 = @splat(-1);
    var mr: [abi.log_rows]abi.DsaRow = undefined;
    const streams = [_]state.StreamState{ .{}, .{ .pos = 8191, .kept = 3, .keep_path = 0xa20 } };
    for (0..256) |trial| {
        const n = 1 + trial % abi.log_rows;
        for (1..n) |r| parents[r] = @intCast(rand.uintLessThan(usize, r));
        var seg: abi.GdpSeg = undefined;
        _ = try plan.treeRound(&streams, 8207, 1, parents[0..n], &seg, &mr);
        try t.expectEqual(0xa20, seg.keep_path);
        var saved: [15]?usize = @splat(null);
        for (0..n) |r| {
            const save = (seg.save_nibbles >> @intCast(4 * r)) & 15;
            if (save != 15) {
                try t.expect(saved[save] == null);
                saved[save] = r;
            }
            if (r > 0) {
                const p = (seg.parent_nibbles >> @intCast(4 * r)) & 15;
                try t.expectEqual(@as(u64, @intCast(parents[r])), p);
                if (p + 1 != r) try t.expectEqual(p, saved[@intCast((seg.save_nibbles >> @intCast(4 * p)) & 15)].?);
            }
            var want: u32 = 0;
            var at: i32 = @intCast(r);
            while (at >= 0) : (at = parents[@intCast(at)]) want |= @as(u32, 1) << @intCast(at);
            try t.expectEqual(want, mr[r].anc_mask);
            try t.expectEqual(8191, mr[r].base_pos);
            try t.expectEqual(8191 + r, mr[r].pos);
            try t.expectEqual(1, mr[r].slot);
        }
    }
}
const forward = @import("forward.zig");

pub const Consumers = struct {
    write_rows: u32 = 0,
    score_rows: u32 = 0,
    attend_rows: u32 = 0,
    router_rows: u32 = 0,
    q_input: u64 = 0,
    qkv: u64 = 0,
    positions: u64 = 0,
    query_rows: u64 = 0,
    residual: u64 = 0,

    pub fn record(c: *Consumers, k: @import("ops.zig").Kernel, gx: u32, a: [*]?*anyopaque) void {
        switch (k) {
            .tf_nc_dsa_kv_ix_write => c.write_rows = Trace.arg(abi.DsaArgs, a[6]).rows,
            .tf_layer_norm_bf16 => c.q_input = Trace.arg(u64, a[0]),
            .tf_nc_dsa_ix_scores => {
                c.query_rows = Trace.arg(u64, a[3]);
                c.score_rows = Trace.arg(abi.DsaArgs, a[5]).rows;
            },
            .tf_nc_dsa_mqa_attend => {
                c.qkv = Trace.arg(u64, a[0]);
                c.positions = Trace.arg(u64, a[2]);
                c.attend_rows = Trace.arg(abi.DsaArgs, a[5]).rows;
            },
            .nc_router_topk => c.router_rows = gx,
            .nc_wide_write_read => c.residual = Trace.arg(u64, a[0]),
            else => {},
        }
    }
};

/// A scored MTP sync publishes all committed keys, but only its last row feeds the next draft.
pub fn checkTail(p: forward.Pass) !void {
    const sc = p.work;
    for (1..abi.log_rows + 1) |n| {
        Trace.trace = .{};
        const r: plan.Round = .{ .nseg = 1, .rows = @intCast(n), .active_keys = 2070, .chunk = null };
        try p.mtp(r, try sc.ref(.h_final), true, 0);
        const used = Trace.trace.consumers;
        const skip = n - 1;
        try t.expectEqual(n, used.write_rows);
        try t.expectEqual(1, used.score_rows);
        try t.expectEqual(1, used.attend_rows);
        try t.expectEqual(1, used.router_rows);
        try t.expectEqual(try sc.ref(.x_mixer) + skip * forward.hidden_bytes, used.q_input);
        try t.expectEqual(try sc.ref(.dsa_qkv) + skip * abi.dsa_stride * 2, used.qkv);
        try t.expectEqual(try sc.mtpRef(.mrows) + skip * @sizeOf(abi.DsaRow), used.positions);
        try t.expectEqual(used.positions, used.query_rows);
        try t.expectEqual(try sc.mtpRef(.residual) + skip * forward.hidden_bytes, used.residual);
        try t.expectEqual(try sc.mtpRef(.h_out) + skip * forward.hidden_bytes, Trace.trace.lm_input);
    }
}
