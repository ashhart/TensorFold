//! Deterministic mixed-length padding isolation oracle: KV, recurrent state, masks, logits, and sampled tokens.
const std = @import("std");
const pp = @import("root.zig");
const t = std.testing;

const dim = 4;
const vocab = 8;

const LaneTrace = struct {
    kv: [][dim]f32,
    recurrent: [dim]f32,
    logits: [vocab]f32,
    sampled: u32,
};

fn embed(tok: u32, d: usize) f32 {
    const x: f32 = @floatFromInt((tok *% 37 +% @as(u32, @intCast(d)) *% 13 +% 5) % 97);
    return (x - 48.0) * 0.03125;
}

fn decayOf(tok: u32, d: usize) f32 {
    const x: f32 = @floatFromInt((tok *% 11 +% @as(u32, @intCast(d)) *% 7 +% 3) % 16);
    return 0.5 + x * 0.025;
}

/// Solo B=1 reference producing KV rows, recurrent state, causal-attention logits, and argmax sampled token.
fn runSolo(gpa: std.mem.Allocator, tokens: []const u32) !LaneTrace {
    const kv = try gpa.alloc([dim]f32, tokens.len);
    errdefer gpa.free(kv);
    var rec: [dim]f32 = @splat(0.0);
    for (tokens, 0..) |tok, pos| {
        for (0..dim) |d| {
            const e = embed(tok, d);
            const g = decayOf(tok, d);
            rec[d] = rec[d] * g + e;
            kv[pos][d] = e + 0.25 * rec[d] + @as(f32, @floatFromInt(pos)) * 0.001;
        }
    }
    var ctx: [dim]f32 = @splat(0.0);
    const q_pos = tokens.len - 1;
    for (0..tokens.len) |k_pos| {
        var dot: f32 = 0.0;
        for (0..dim) |d| dot += kv[q_pos][d] * kv[k_pos][d];
        const w = 1.0 / (1.0 + @abs(dot));
        for (0..dim) |d| ctx[d] += w * kv[k_pos][d];
    }
    var logits: [vocab]f32 = undefined;
    var best_idx: u32 = 0;
    var best_val: f32 = -std.math.inf(f32);
    for (0..vocab) |v| {
        var acc: f32 = 0.0;
        for (0..dim) |d| acc += (ctx[d] + rec[d]) * embed(@intCast(v + 100), d);
        logits[v] = acc;
        if (acc > best_val) {
            best_val = acc;
            best_idx = @intCast(v);
        }
    }
    return .{ .kv = kv, .recurrent = rec, .logits = logits, .sampled = best_idx };
}

/// Runs a packed mixed-length batch including tail padding rows and enforces zero padding leakage.
fn runPacked(gpa: std.mem.Allocator, batch: *const pp.PackedPrefillBatch, kv_total: usize) !struct {
    kv: [][dim]f32,
    recurrent: [][dim]f32,
    logits: [][vocab]f32,
    sampled: []u32,
} {
    const kv = try gpa.alloc([dim]f32, kv_total);
    errdefer gpa.free(kv);
    const sentinel: f32 = @bitCast(@as(u32, 0x3f812345));
    for (kv) |*row| row.* = @splat(sentinel);
    const recurrent = try gpa.alloc([dim]f32, batch.lane_count);
    errdefer gpa.free(recurrent);
    for (recurrent) |*r| r.* = @splat(0.0);

    // Every padding row must be ignored by KV writes, recurrent updates, and attention masks.
    for (0..batch.padded_tokens) |row_idx| {
        const row: u32 = @intCast(row_idx);
        if (batch.isPaddingRow(row)) {
            try t.expectEqual(pp.invalid_lane, batch.lane_indices[row]);
            try t.expectEqual(pp.invalid_kv_offset, batch.kv_offsets[row]);
            try t.expectEqual(@as(u8, 0), batch.sample_mask[row]);
            try t.expectEqual(@as(u32, 0), batch.positions[row]);
            continue;
        }
        const lane_idx = batch.lane_indices[row];
        const tok = batch.tokens[row];
        const pos = batch.positions[row];
        const kv_slot: usize = @intCast(batch.kv_offsets[row]);
        for (0..dim) |d| {
            const e = embed(tok, d);
            const g = decayOf(tok, d);
            recurrent[lane_idx][d] = recurrent[lane_idx][d] * g + e;
            kv[kv_slot][d] = e + 0.25 * recurrent[lane_idx][d] + @as(f32, @floatFromInt(pos)) * 0.001;
        }
    }

    const packed_logits = try gpa.alloc(f32, @as(usize, batch.padded_tokens) * vocab);
    defer gpa.free(packed_logits);
    @memset(packed_logits, @bitCast(@as(u32, 0x7f800001)));

    for (0..batch.padded_tokens) |q_idx| {
        const q_row: u32 = @intCast(q_idx);
        if (batch.isPaddingRow(q_row)) {
            for (0..batch.padded_tokens) |k_idx| {
                try t.expect(!batch.attendsToPacked(q_row, @intCast(k_idx)));
            }
            continue;
        }
        if (batch.sample_mask[q_row] == 0) continue;
        const lane_idx = batch.lane_indices[q_row];
        const q_kv: usize = @intCast(batch.kv_offsets[q_row]);
        var ctx: [dim]f32 = @splat(0.0);
        for (0..batch.padded_tokens) |k_idx| {
            const k_row: u32 = @intCast(k_idx);
            if (!batch.attendsToPacked(q_row, k_row)) continue;
            const k_kv: usize = @intCast(batch.kv_offsets[k_row]);
            var dot: f32 = 0.0;
            for (0..dim) |d| dot += kv[q_kv][d] * kv[k_kv][d];
            const w = 1.0 / (1.0 + @abs(dot));
            for (0..dim) |d| ctx[d] += w * kv[k_kv][d];
        }
        const base = q_idx * vocab;
        for (0..vocab) |v| {
            var acc: f32 = 0.0;
            for (0..dim) |d| acc += (ctx[d] + recurrent[lane_idx][d]) * embed(@intCast(v + 100), d);
            packed_logits[base + v] = acc;
        }
    }

    const logits = try gpa.alloc([vocab]f32, batch.lane_count);
    errdefer gpa.free(logits);
    const sampled = try gpa.alloc(u32, batch.lane_count);
    errdefer gpa.free(sampled);
    var outs: [pp.max_batch]pp.LaneLogitOut = undefined;
    for (0..batch.lane_count) |i| outs[i] = .{ .status = .ok, .logits = &logits[i] };
    try batch.scatterFinalLogits(packed_logits, vocab, .full_packed_rows, outs[0..batch.lane_count]);
    for (0..batch.lane_count) |i| {
        var best_idx: u32 = 0;
        var best_val: f32 = -std.math.inf(f32);
        for (logits[i], 0..) |val, v| {
            if (val > best_val) {
                best_val = val;
                best_idx = @intCast(v);
            }
        }
        sampled[i] = best_idx;
    }
    return .{ .kv = kv, .recurrent = recurrent, .logits = logits, .sampled = sampled };
}

test "mixed-length padding: adversarial pad tokens and shapes keep shorter prompts bit-identical" {
    const gpa = t.allocator;
    const lens = [_]usize{ 3, 19, 64, 128 };
    var p0: [3]u32 = undefined;
    var p1: [19]u32 = undefined;
    var p2: [64]u32 = undefined;
    var p3: [128]u32 = undefined;
    const prompts = [_][]u32{ &p0, &p1, &p2, &p3 };
    for (prompts, 0..) |buf, lane| {
        for (buf, 0..) |*tok, i| tok.* = @intCast(100 + lane * 31 + i * 5);
    }

    var solo: [4]LaneTrace = undefined;
    for (prompts, 0..) |buf, i| solo[i] = try runSolo(gpa, buf);
    defer for (solo) |s| gpa.free(s.kv);

    const shape: pp.PackedShape = .{ .id = 9, .packed_tokens = 512, .max_lanes = 4, .max_req_tokens = 256 };
    var inputs: [4]pp.LaneInput = undefined;
    var kv_cursor: u64 = 0;
    for (prompts, 0..) |buf, i| {
        const cap: u64 = @intCast(lens[i] + 4);
        inputs[i] = .{
            .request_id = 50 + i,
            .lane_id = @intCast(i),
            .offer_index = @intCast(i),
            .tokens = buf,
            .kv_base = kv_cursor,
            .kv_capacity = cap,
        };
        kv_cursor += cap;
    }

    // Sweep unpadded and heavily padded batches with adversarial pad_token_id values.
    const configs = [_]pp.BuildOptions{
        .{ .pad_to_shape = false, .pad_token_id = 0 },
        .{ .pad_to_shape = true, .pad_token_id = 0 },
        .{ .pad_to_shape = true, .pad_token_id = 77_777 },
        .{ .pad_to_shape = true, .pad_token_id = 0xdead_beef },
    };
    const sentinel: u32 = 0x3f812345;
    for (configs) |opts| {
        var batch = try pp.PackedPrefillBatch.build(gpa, shape, &inputs, opts);
        defer batch.deinit(gpa);
        const res = try runPacked(gpa, &batch, @intCast(kv_cursor));
        defer {
            gpa.free(res.kv);
            gpa.free(res.recurrent);
            gpa.free(res.logits);
            gpa.free(res.sampled);
        }
        for (batch.lanes, 0..) |lane, i| {
            // Every active KV slot matches solo bit-for-bit; unused tail capacity stays untouched.
            for (0..lane.token_len) |pos| {
                const slot: usize = @intCast(lane.kv_base + pos);
                for (0..dim) |d| {
                    try t.expectEqual(@as(u32, @bitCast(solo[i].kv[pos][d])), @as(u32, @bitCast(res.kv[slot][d])));
                }
            }
            for (lane.token_len..@as(usize, @intCast(lane.kv_capacity))) |pos| {
                const slot: usize = @intCast(lane.kv_base + pos);
                for (0..dim) |d| try t.expectEqual(sentinel, @as(u32, @bitCast(res.kv[slot][d])));
            }
            for (0..dim) |d| {
                try t.expectEqual(@as(u32, @bitCast(solo[i].recurrent[d])), @as(u32, @bitCast(res.recurrent[i][d])));
            }
            for (0..vocab) |v| {
                try t.expectEqual(@as(u32, @bitCast(solo[i].logits[v])), @as(u32, @bitCast(res.logits[i][v])));
            }
            try t.expectEqual(solo[i].sampled, res.sampled[i]);
        }
    }
}

test "mixed-length padding: validate rejects non-zero padding positions and out-of-range lane indices" {
    const gpa = t.allocator;
    const a = [_]u32{ 1, 2, 3 };
    const b = [_]u32{ 4, 5, 6, 7, 8, 9 };
    const shape: pp.PackedShape = .{ .id = 1, .packed_tokens = 32, .max_lanes = 4, .max_req_tokens = 16 };
    const inputs = [_]pp.LaneInput{
        .{ .request_id = 1, .lane_id = 0, .offer_index = 0, .tokens = &a, .kv_base = 0, .kv_capacity = 8 },
        .{ .request_id = 2, .lane_id = 1, .offer_index = 1, .tokens = &b, .kv_base = 8, .kv_capacity = 12 },
    };
    var batch = try pp.PackedPrefillBatch.build(gpa, shape, &inputs, .{ .pad_to_shape = true, .pad_token_id = 999 });
    defer batch.deinit(gpa);
    try t.expect(batch.isPaddingRow(batch.active_tokens));
    try t.expect(!batch.isPaddingRow(0));
    try t.expect(!batch.attendsTo(batch.active_tokens, 0, 0));
    try t.expect(!batch.attendsToPacked(0, batch.active_tokens));

    batch.positions[batch.active_tokens] = 1;
    try t.expectError(error.InvalidDescriptor, batch.validate());
    batch.positions[batch.active_tokens] = 0;
    try batch.validate();

    // Corrupted out-of-range lane index never passes attendsTo.
    batch.lane_indices[0] = 99;
    try t.expect(!batch.attendsTo(0, 99, 0));
    batch.lane_indices[0] = 0;
}
