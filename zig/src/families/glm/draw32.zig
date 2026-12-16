//! Float32 head masking and drawing (tf_sample_full_f32 + glm32_grammar_mask_f32 + glm32_argmax_f32).
const std = @import("std");
const mtl = @import("metal");
const draw = @import("draw_rule.zig");
const Pipes = @import("pipes32.zig").Pipes;

const Bindings = struct {
    seeds: [2 * draw.max_rows]u32 = @splat(0),
    positions: [draw.max_rows]u32 = @splat(0),
    cfgs: [4 * draw.max_rows]f32 = @splat(0),
    caps: [draw.max_rows]u32 = @splat(0),

    fn init(payload: *const draw.Payload) Bindings {
        var b: Bindings = .{};
        for (payload.rules[0..payload.header.n], 0..) |rule, r| {
            b.seeds[2 * r ..][0..2].* = .{ rule.seed_lo, rule.seed_hi };
            b.positions[r] = rule.position;
            b.cfgs[4 * r ..][0..4].* = .{ rule.inv_t, rule.top_p, rule.near, rule.min_log };
            b.caps[r] = rule.top_k;
        }
        return b;
    }
};

fn encodeSampled(enc: mtl.ComputeEncoder, pipeline: mtl.Pipeline, logits: mtl.Buffer, logits_off: usize, picks: mtl.Buffer, picks_off: usize, payload: *const draw.Payload) void {
    const bindings = Bindings.init(payload);
    const rows = payload.header.n;
    enc.setPipeline(pipeline);
    enc.setBuffer(logits, logits_off, 0);
    enc.setBytes(std.mem.sliceAsBytes(bindings.seeds[0 .. 2 * rows]), 1);
    enc.setBytes(std.mem.sliceAsBytes(bindings.positions[0..rows]), 2);
    enc.setBytes(std.mem.sliceAsBytes(bindings.cfgs[0 .. 4 * rows]), 3);
    enc.setBytes(std.mem.sliceAsBytes(bindings.caps[0..rows]), 4);
    enc.setBuffer(picks, picks_off, 5);
    enc.setBytes(std.mem.asBytes(&payload.rules[0].vocab), 7);
    enc.dispatchGroups(mtl.Size.of(rows, 1, 1), mtl.Size.of(1024, 1, 1));
}

fn encodeGreedy(enc: mtl.ComputeEncoder, pipeline: mtl.Pipeline, logits: mtl.Buffer, logits_off: usize, picks: mtl.Buffer, picks_off: usize, vocab: u32, run: usize) void {
    enc.setPipeline(pipeline);
    enc.setBuffer(logits, logits_off, 0);
    enc.setBuffer(picks, picks_off, 1);
    enc.setBytes(std.mem.asBytes(&vocab), 2);
    enc.dispatchGroups(mtl.Size.of(run, 1, 1), mtl.Size.of(256, 1, 1));
}

/// Mask disallowed tokens in f32 `logits` rows to -inf using the core Masks bitset.
pub fn maskF32(enc: mtl.ComputeEncoder, pipeline: mtl.Pipeline, bits: anytype, logits: mtl.Buffer, logits_off: usize, vocab: usize, row: usize, rows: usize) void {
    enc.setPipeline(pipeline);
    enc.setBuffer(logits, logits_off, 0);
    enc.setBuffer(bits.bits, row * bits.words * 4, 1);
    const dims = [4]u32{ @intCast(vocab), @intCast(bits.words), @intCast(rows), 0 };
    enc.setBytes(std.mem.asBytes(&dims), 2);
    enc.dispatchGroups(mtl.Size.of((bits.words + 255) / 256, rows, 1), mtl.Size.of(256, 1, 1));
}

/// Optional f32 grammar mask then head draw with 4-byte row pitch (`mask_rows` is null for MTP drafts).
pub fn maskAndDraw(
    enc: mtl.ComputeEncoder,
    p: *const Pipes,
    mask_rows: anytype,
    logits: mtl.Buffer,
    logits_off: usize,
    picks: mtl.Buffer,
    picks_off: usize,
    draws: ?*const draw.Draws,
    rows: usize,
    vocab: u32,
    pitch_words: usize,
) void {
    if (mask_rows) |g| maskF32(enc, p.grammar_mask, g.bits, logits, logits_off, pitch_words, g.row, rows);
    const payload = draw.Payload.init(draws, rows, vocab);
    encode(enc, p.sample_f32, p.argmax, logits, logits_off, picks, picks_off, &payload, pitch_words);
}

/// Partition rows into maximal greedy vs sampled runs with 4-byte float32 row offsets.
pub fn encode(enc: mtl.ComputeEncoder, sample_pipeline: mtl.Pipeline, argmax_pipeline: mtl.Pipeline, logits: mtl.Buffer, logits_off: usize, picks: mtl.Buffer, picks_off: usize, payload: *const draw.Payload, pitch_words: usize) void {
    var r: usize = 0;
    while (r < payload.header.n) {
        const sampled_run = !payload.rules[r].isGreedy();
        var run: usize = 1;
        while (r + run < payload.header.n and (!payload.rules[r + run].isGreedy()) == sampled_run) run += 1;
        const row_off = r * pitch_words * 4;
        const run_payload = payload.run(r, run);
        if (sampled_run) {
            encodeSampled(enc, sample_pipeline, logits, logits_off + row_off, picks, picks_off + r * 4, &run_payload);
        } else {
            encodeGreedy(enc, argmax_pipeline, logits, logits_off + row_off, picks, picks_off + r * 4, @intCast(pitch_words), run);
        }
        r += run;
    }
}
