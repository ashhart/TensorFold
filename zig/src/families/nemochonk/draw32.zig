//! GPU FP32 grammar bitmask (nc_grammar_mask_f32) and full-vocabulary sampling (tf_sample_full_f32) for NemoChonk.
const std = @import("std");
const mtl = @import("metal");
const lanes = @import("lanes");
const be = lanes.backend;
const kernels = @import("kernels.zig");
const layer = @import("layer.zig");
const Scratch = @import("round.zig").Scratch;

const Kernels = kernels.Kernels;
const Ref = kernels.Ref;

pub const max_rows: usize = 32;

pub const RowSpec = struct {
    sampling: ?lanes.Sampling = null,
    position: u32 = 0,
    masked: bool = false,

    pub fn isSampled(r: RowSpec) bool {
        return if (r.sampling) |s| s.temperature > 0 else false;
    }
};

pub const Run = struct {
    start: u32,
    count: u32,
    sampled: bool,
};

pub fn maskWords(vocab: u32) usize {
    return (@as(usize, vocab) + 31) / 32;
}

pub fn isGreedy(s: ?lanes.Sampling) bool {
    return s == null or s.?.temperature <= 0;
}

/// True when the fused LBF11 LM-head Gumbel-max kernel applies (temperature only, no filters).
pub fn canFusedGumbel(s: lanes.Sampling) bool {
    return s.temperature > 0 and s.top_p >= 1.0 and s.top_k == 0 and s.min_p <= 0.0;
}

/// Build LBF11 fused Gumbel-max kernel arguments for `positions` (up to 16 rows).
pub fn fusedGumbelArgs(s: lanes.Sampling, positions: []const u64) kernels.Lbf11SampleArgs {
    var sa = kernels.Lbf11SampleArgs{};
    sa.inv_t = @floatCast(1.0 / @max(s.temperature, 1e-6));
    for (positions, 0..) |pos, r| sa.key_base[r] = lanes.sampling.keyBase(s.seed, pos);
    return sa;
}

/// True when GPU masking and drawing can handle every row of `windows` without returning raw logits.
pub fn canGpuDrawWindows(windows: []const be.Window, out: []const be.Verified) bool {
    if (windows.len != out.len) return false;
    var total: usize = 0;
    for (windows, out) |w, o| {
        if (o.rows.len > 0) return false;
        const n = w.rows();
        if (w.positions.len < n) return false;
        total += n;
        if (total > max_rows) return false;
        if (!isGreedy(w.stream.sampling)) {
            for (w.positions[0..n]) |pos| if (pos > std.math.maxInt(u32)) return false;
        }
    }
    return total > 0;
}

/// True when all rows across `windows` are greedy, unmasked, without logprobs, and fit fused LM-head argmax.
pub fn allGreedyUnmasked(windows: []const be.Window, out: []const be.Verified, vocab: u32) bool {
    if (windows.len != out.len) return false;
    const words = maskWords(vocab);
    var total: usize = 0;
    for (windows, out) |w, o| {
        if (o.rows.len > 0 or !isGreedy(w.stream.sampling) or w.masks.len >= words) return false;
        total += w.rows();
    }
    return total > 0 and total <= 16;
}

/// Stage one row's LSB-first u32 grammar bitmask (empty = all allowed; short mask zero-pads disallowed bits).
pub fn stageMaskRow(dst: []u32, mask: []const u32, words: usize) void {
    if (mask.len == 0) {
        @memset(dst[0..words], std.math.maxInt(u32));
        return;
    }
    const copy_n = @min(mask.len, words);
    @memcpy(dst[0..copy_n], mask[0..copy_n]);
    if (copy_n < words) @memset(dst[copy_n..words], 0);
}

pub const Plan = struct {
    rows: u32 = 0,
    has_mask: bool = false,
    any_sampled: bool = false,
    specs: [max_rows]RowSpec = @splat(.{}),

    /// Build a 1-row draw plan and stage its grammar mask when `mask.len > 0`.
    pub fn initOne(sampling: ?lanes.Sampling, position: u64, mask: []const u32, vocab: u32, mask_dst: []u32) Plan {
        const sampled = !isGreedy(sampling);
        const has_mask = mask.len > 0;
        var p = Plan{
            .rows = 1,
            .has_mask = has_mask,
            .any_sampled = sampled,
        };
        p.specs[0] = .{
            .sampling = if (sampled) sampling else null,
            .position = if (sampled) @intCast(position) else 0,
            .masked = has_mask,
        };
        if (has_mask) stageMaskRow(mask_dst, mask, maskWords(vocab));
        return p;
    }

    /// Build a multi-row draw plan across `windows` and stage masks into `mask_dst` only when any row is masked.
    pub fn initWindows(windows: []const be.Window, vocab: u32, mask_dst: []u32) Plan {
        const words = maskWords(vocab);
        var p = Plan{};
        var total: usize = 0;
        for (windows) |w| {
            const n = w.rows();
            const sampled = !isGreedy(w.stream.sampling);
            if (sampled) p.any_sampled = true;
            for (0..n) |r| {
                const masked = w.masks.len >= (r + 1) * words;
                if (masked) p.has_mask = true;
                p.specs[total] = .{
                    .sampling = if (sampled) w.stream.sampling else null,
                    .position = if (sampled) @intCast(w.positions[r]) else 0,
                    .masked = masked,
                };
                total += 1;
            }
        }
        p.rows = @intCast(total);
        if (p.has_mask) {
            var row_idx: usize = 0;
            for (windows) |w| {
                const n = w.rows();
                for (0..n) |r| {
                    const row_mask = if (w.masks.len >= (r + 1) * words) w.masks[r * words ..][0..words] else &.{};
                    stageMaskRow(mask_dst[row_idx * words ..][0..words], row_mask, words);
                    row_idx += 1;
                }
            }
        }
        return p;
    }
};

/// Return the maximal contiguous greedy or sampled run starting at `from`.
pub fn nextRun(specs: []const RowSpec, from: usize) Run {
    const sampled = specs[from].isSampled();
    var count: usize = 1;
    while (from + count < specs.len and specs[from + count].isSampled() == sampled) : (count += 1) {}
    return .{ .start = @intCast(from), .count = @intCast(count), .sampled = sampled };
}

/// Mask disallowed tokens in FP32 `logits` in place using `bits` ([rows, ceil(vocab/32)] u32).
pub fn encodeMask(k: *const Kernels, e: mtl.ComputeEncoder, logits: Ref, bits: Ref, vocab: u32, rows: u32) void {
    const words: u32 = @intCast(maskWords(vocab));
    e.setPipeline(k.grammar_mask_f32);
    e.setBuffer(logits.buf, logits.off, 0);
    e.setBuffer(bits.buf, bits.off, 1);
    const dims = [4]u32{ vocab, words, rows, 0 };
    e.setValue(dims, 2);
    e.dispatchGroups(mtl.Size.of((words + 255) / 256, rows, 1), mtl.Size.of(256, 1, 1));
}

/// Dispatch `tf_sample_full_f32` for a contiguous run of sampled rows.
pub fn encodeSampleRun(
    k: *const Kernels,
    e: mtl.ComputeEncoder,
    logits: Ref,
    tokens: Ref,
    launch: *const lanes.gpu_rule.Launch(max_rows),
    vocab: u32,
) void {
    const padded = launch.padded();
    e.setPipeline(k.sample_full_f32);
    e.setBuffer(logits.buf, logits.off, 0);
    e.setBytes(std.mem.sliceAsBytes(launch.seeds[0 .. 2 * padded]), 1);
    e.setBytes(std.mem.sliceAsBytes(launch.positions[0..padded]), 2);
    e.setBytes(std.mem.sliceAsBytes(launch.cfgs[0 .. 4 * padded]), 3);
    e.setBytes(std.mem.sliceAsBytes(launch.caps[0..padded]), 4);
    e.setBuffer(tokens.buf, tokens.off, 5);
    e.setBuffer(tokens.buf, tokens.off, 6);
    e.setValue(vocab, 7);
    e.dispatchGroups(mtl.Size.of(launch.rows, 1, 1), mtl.Size.of(1024, 1, 1));
}

/// Apply optional GPU grammar bitmask then draw every row into `tokens` (greedy argmax or tf_sample_full_f32).
pub fn encodeMaskAndDraw(
    k: *const Kernels,
    e: mtl.ComputeEncoder,
    logits: Ref,
    bits: Ref,
    argmax_part: Ref,
    tokens: Ref,
    plan: *const Plan,
    vocab: u32,
) void {
    if (plan.rows == 0) return;
    if (plan.has_mask) {
        encodeMask(k, e, logits, bits, vocab, plan.rows);
        layer.sync(e);
    }
    var r: usize = 0;
    const specs = plan.specs[0..plan.rows];
    while (r < specs.len) {
        const run = nextRun(specs, r);
        const row_logits = logits.at(@as(usize, run.start) * vocab * 4);
        const row_tokens = tokens.at(@as(usize, run.start) * 4);
        if (run.sampled) {
            var launch: lanes.gpu_rule.Launch(max_rows) = .{};
            for (specs[run.start .. run.start + run.count]) |sp| {
                launch.put(sp.sampling.?, sp.position);
            }
            encodeSampleRun(k, e, row_logits, row_tokens, &launch, vocab);
        } else {
            const row_parts = argmax_part.at(@as(usize, run.start) * 128 * 8);
            k.argmaxF32(e, row_logits, row_parts, row_tokens, run.count, vocab);
        }
        r += run.count;
    }
}

/// Draw one token on GPU from `last_buf[slot]` without mutating `last_buf` when masked.
pub fn drawLastBuf(
    queue: mtl.Queue,
    k: *const Kernels,
    last_buf: mtl.Buffer,
    slot: u32,
    logits_scratch: mtl.Buffer,
    grammar_bits: mtl.Buffer,
    argmax_part: mtl.Buffer,
    tokens: mtl.Buffer,
    sampling: ?lanes.Sampling,
    pos: u64,
    mask: []const u32,
    vocab: u32,
) !u32 {
    const words = maskWords(vocab);
    const plan = Plan.initOne(sampling, pos, mask, vocab, grammar_bits.slice(u32, words));
    const slot_off = @as(usize, slot) * vocab * 4;
    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    const cb = queue.commandBufferUnretained();
    if (plan.has_mask) {
        const b = cb.blit();
        b.copy(last_buf, slot_off, logits_scratch, 0, @as(usize, vocab) * 4);
        b.end();
    }
    const enc = cb.compute(.concurrent);
    const logits_ref: Ref = if (plan.has_mask) .{ .buf = logits_scratch } else .{ .buf = last_buf, .off = slot_off };
    encodeMaskAndDraw(k, enc, logits_ref, .{ .buf = grammar_bits }, .{ .buf = argmax_part }, .{ .buf = tokens }, &plan, vocab);
    enc.end();
    cb.commit();
    cb.wait();
    if (cb.failure() != null) return error.NemochonkGpuFailed;
    return tokens.slice(u32, 1)[0];
}

/// Draw one token on GPU from `last_buf[slot]` using `sc` scratch buffers.
pub fn drawSlotLast(
    queue: mtl.Queue,
    k: *const Kernels,
    sc: *const Scratch,
    last_buf: mtl.Buffer,
    slot: u32,
    sampling: ?lanes.Sampling,
    pos: u64,
    mask: []const u32,
    vocab: u32,
) !u32 {
    return drawLastBuf(queue, k, last_buf, slot, sc.logits, sc.grammar_bits, sc.argmax_part, sc.tokens, sampling, pos, mask, vocab);
}

test "draw32: fused Gumbel-max gate keeps min_p/top_p/top_k on full GPU sampler" {
    const t = std.testing;
    try t.expect(canFusedGumbel(.{ .seed = 1, .temperature = 1.0, .top_p = 1.0, .top_k = 0, .min_p = 0.0 }));
    try t.expect(!canFusedGumbel(.{ .seed = 1, .temperature = 0.0, .top_p = 1.0, .top_k = 0, .min_p = 0.0 }));
    try t.expect(!canFusedGumbel(.{ .seed = 1, .temperature = 1.0, .top_p = 1.0, .top_k = 0, .min_p = 0.005 }));
    try t.expect(!canFusedGumbel(.{ .seed = 1, .temperature = 1.0, .top_p = 0.9, .top_k = 0, .min_p = 0.0 }));
    try t.expect(!canFusedGumbel(.{ .seed = 1, .temperature = 1.0, .top_p = 1.0, .top_k = 40, .min_p = 0.0 }));
}

test "draw32: mask staging matches lanes.grammar.allows for empty, short, and full masks" {
    const t = std.testing;
    var dst: [4]u32 = undefined;
    stageMaskRow(&dst, &.{}, 4);
    for (dst) |w| try t.expectEqual(std.math.maxInt(u32), w);
    const short = [_]u32{ 0xA5A5_0001, 0x0000_00F0 };
    stageMaskRow(&dst, &short, 4);
    try t.expectEqualSlices(u32, &.{ 0xA5A5_0001, 0x0000_00F0, 0, 0 }, &dst);
    for (0..128) |tok| {
        const staged_ok = ((dst[tok / 32] >> @intCast(tok % 32)) & 1) == 1;
        try t.expectEqual(lanes.grammar.allows(&short, tok), staged_ok);
    }
}

test "draw32: mixed multi-stream plan partitions runs, stages masks, and respects logprobs gate" {
    const t = std.testing;
    var s_greedy = try lanes.Stream.init(t.allocator, .{ .id = "g", .prompt = &.{1}, .max_new = 4 });
    defer s_greedy.deinit(t.allocator);
    var s_samp = try lanes.Stream.init(t.allocator, .{
        .id = "s",
        .prompt = &.{1},
        .max_new = 4,
        .sampling = .{ .seed = 42, .temperature = 0.8, .top_p = 0.9, .top_k = 40, .min_p = 0.005 },
    });
    defer s_samp.deinit(t.allocator);
    const pos2 = [_]u64{ 10, 11 };
    const pos3 = [_]u64{ 20, 21, 22 };
    const mask_s = [_]u32{ 0x11, 0x22, 0x33, 0x44, 0x55, 0x66 };
    const wins = [_]be.Window{
        .{ .stream = &s_greedy, .pending = 1, .held = 0, .tokens = &.{2}, .parents = null, .positions = &pos2 },
        .{ .stream = &s_samp, .pending = 3, .held = 0, .tokens = &.{ 4, 5 }, .parents = null, .positions = &pos3, .masks = &mask_s },
    };
    var s0: [2]u32 = undefined;
    var d0: [1]u32 = undefined;
    var s1: [3]u32 = undefined;
    var d1: [2]u32 = undefined;
    var outs = [_]be.Verified{
        .{ .sampled = &s0, .drafts = &d0 },
        .{ .sampled = &s1, .drafts = &d1 },
    };
    try t.expect(canGpuDrawWindows(&wins, &outs));
    try t.expect(!allGreedyUnmasked(&wins, &outs, 64));

    var mask_buf: [5 * 2]u32 = @splat(0);
    const plan = Plan.initWindows(&wins, 64, &mask_buf);
    try t.expectEqual(@as(u32, 5), plan.rows);
    try t.expect(plan.has_mask and plan.any_sampled);
    const r0 = nextRun(plan.specs[0..plan.rows], 0);
    try t.expectEqual(Run{ .start = 0, .count = 2, .sampled = false }, r0);
    const r1 = nextRun(plan.specs[0..plan.rows], 2);
    try t.expectEqual(Run{ .start = 2, .count = 3, .sampled = true }, r1);
    try t.expectEqualSlices(u32, &.{ std.math.maxInt(u32), std.math.maxInt(u32), std.math.maxInt(u32), std.math.maxInt(u32) }, mask_buf[0..4]);
    try t.expectEqualSlices(u32, &mask_s, mask_buf[4..10]);

    var logprob_rows: [2]lanes.logprob.Row = undefined;
    outs[0].rows = &logprob_rows;
    try t.expect(!canGpuDrawWindows(&wins, &outs));
}
