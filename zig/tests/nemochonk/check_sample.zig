//! GPU vs CPU bit-exact parity check for nc_grammar_mask_f32 + tf_sample_full_f32 (no 95B weights needed).
const std = @import("std");
const mtl = @import("metal");
const lanes = @import("lanes");
const nc = @import("nemochonk");

const draw32 = nc.draw32;
const Ref = nc.kernels.Ref;

const MaskKind = enum { none, rand50, sparse1, sparse5 };

const ParityCase = struct {
    name: []const u8,
    sampling: ?lanes.Sampling,
    mask: MaskKind,
    vocab: u32 = 262144,
    rows: u32 = 4,
    pos0: u32 = 1024,
};

fn nextU64(s: *u64) u64 {
    s.* = s.* *% 6364136223846793005 +% 1442695040888963407;
    return s.*;
}

fn fillLogits(dst: []f32, vocab: u32, rows: u32, seed0: u64) void {
    for (0..rows) |r| {
        var st = seed0 +% @as(u64, r) *% 0x9E37_79B9_7F4A_7C15;
        const row = dst[r * vocab ..][0..vocab];
        for (row) |*v| {
            const x = nextU64(&st) >> 40;
            v.* = -4.0 + 8.0 * (@as(f32, @floatFromInt(x)) / 16777216.0);
        }
        row[(r * 131 + 17) % vocab] = 9.25;
        row[(r * 257 + 911) % vocab] = 9.0;
        row[(r * 521 + 2048) % vocab] = 8.75;
    }
}

fn fillMask(dst: []u32, vocab: u32, kind: MaskKind, seed0: u64) void {
    const words = draw32.maskWords(vocab);
    switch (kind) {
        .none => @memset(dst[0..words], std.math.maxInt(u32)),
        .rand50 => {
            var st = seed0;
            for (dst[0..words]) |*w| w.* = @truncate(nextU64(&st) >> 32);
            const guaranteed: usize = @intCast(seed0 % vocab);
            dst[guaranteed / 32] |= @as(u32, 1) << @intCast(guaranteed % 32);
        },
        .sparse1, .sparse5 => {
            @memset(dst[0..words], 0);
            var st = seed0;
            const n: usize = if (kind == .sparse1) 1 else 5;
            for (0..n) |_| {
                const tok: usize = @intCast(nextU64(&st) % vocab);
                dst[tok / 32] |= @as(u32, 1) << @intCast(tok % 32);
            }
        },
    }
}

fn cpuDraw(gpa: std.mem.Allocator, raw: []const f32, scratch: []f32, sampling: ?lanes.Sampling, pos: u32, mask: []const u32) !u32 {
    @memcpy(scratch, raw);
    if (mask.len > 0) {
        for (scratch, 0..) |*v, i| {
            if (!lanes.grammar.allows(mask, i)) v.* = -std.math.inf(f32);
        }
    }
    if (sampling) |sp| if (sp.temperature > 0) return lanes.gpu_full.sample(gpa, scratch, sp, pos, null);
    var best: f32 = -std.math.inf(f32);
    var id: u32 = 0;
    for (scratch, 0..) |v, i| if (v > best) {
        best = v;
        id = @intCast(i);
    };
    return id;
}

fn runCase(gpa: std.mem.Allocator, device: mtl.Device, queue: mtl.Queue, k: *const nc.kernels.Kernels, c: ParityCase, idx: usize) !usize {
    const opts = mtl.ResourceOptions.shared | mtl.ResourceOptions.untracked;
    const words = draw32.maskWords(c.vocab);
    const logits = try device.buffer(@as(usize, c.rows) * c.vocab * 4, opts);
    defer logits.deinit();
    const bits = try device.buffer(@as(usize, c.rows) * words * 4, opts);
    defer bits.deinit();
    const parts = try device.buffer(@as(usize, c.rows) * 128 * 8, opts);
    defer parts.deinit();
    const toks = try device.buffer(@as(usize, c.rows) * 4, opts);
    defer toks.deinit();

    const raw_copy = try gpa.alloc(f32, @as(usize, c.rows) * c.vocab);
    defer gpa.free(raw_copy);
    const scratch = try gpa.alloc(f32, c.vocab);
    defer gpa.free(scratch);
    fillLogits(raw_copy, c.vocab, c.rows, 0xA11C_E001 +% idx *% 97);
    @memcpy(logits.slice(f32, raw_copy.len), raw_copy);

    var plan = draw32.Plan{ .rows = c.rows, .has_mask = c.mask != .none, .any_sampled = !draw32.isGreedy(c.sampling) };
    const bits_slice = bits.slice(u32, @as(usize, c.rows) * words);
    for (0..c.rows) |r| {
        const pos = c.pos0 + @as(u32, @intCast(r));
        plan.specs[r] = .{
            .sampling = if (!draw32.isGreedy(c.sampling)) c.sampling else null,
            .position = if (!draw32.isGreedy(c.sampling)) pos else 0,
            .masked = c.mask != .none,
        };
        if (c.mask != .none) fillMask(bits_slice[r * words ..][0..words], c.vocab, c.mask, 0xBEEF_0001 +% idx *% 31 +% r *% 17);
    }

    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    const cb = queue.commandBuffer();
    const enc = cb.compute(.concurrent);
    draw32.encodeMaskAndDraw(k, enc, Ref{ .buf = logits }, Ref{ .buf = bits }, Ref{ .buf = parts }, Ref{ .buf = toks }, &plan, c.vocab);
    enc.end();
    cb.commit();
    cb.wait();
    if (cb.failure()) |msg| {
        std.debug.print("GPU FAILURE in {s}: {s}\n", .{ c.name, msg });
        return error.GpuFailed;
    }

    var mismatches: usize = 0;
    for (toks.slice(u32, c.rows), 0..) |got, r| {
        const mask = if (c.mask != .none) bits_slice[r * words ..][0..words] else &.{};
        const want = try cpuDraw(gpa, raw_copy[r * c.vocab ..][0..c.vocab], scratch, c.sampling, c.pos0 + @as(u32, @intCast(r)), mask);
        if (got != want) {
            std.debug.print("  MISMATCH {s} row {d}: gpu={d} cpu={d}\n", .{ c.name, r, got, want });
            mismatches += 1;
        }
    }
    std.debug.print("  [sample-parity] {s:<44} {d}/{d} exact\n", .{ c.name, c.rows - mismatches, c.rows });
    return mismatches;
}

fn runMixedBatch(gpa: std.mem.Allocator, device: mtl.Device, queue: mtl.Queue, k: *const nc.kernels.Kernels) !usize {
    const opts = mtl.ResourceOptions.shared | mtl.ResourceOptions.untracked;
    const vocab: u32 = 262144;
    const rows: u32 = 16;
    const words = draw32.maskWords(vocab);
    const logits = try device.buffer(@as(usize, rows) * vocab * 4, opts);
    defer logits.deinit();
    const bits = try device.buffer(@as(usize, rows) * words * 4, opts);
    defer bits.deinit();
    const parts = try device.buffer(@as(usize, rows) * 128 * 8, opts);
    defer parts.deinit();
    const toks = try device.buffer(@as(usize, rows) * 4, opts);
    defer toks.deinit();

    const raw_copy = try gpa.alloc(f32, @as(usize, rows) * vocab);
    defer gpa.free(raw_copy);
    const scratch = try gpa.alloc(f32, vocab);
    defer gpa.free(scratch);
    fillLogits(raw_copy, vocab, rows, 0x5150_CAFE);
    @memcpy(logits.slice(f32, raw_copy.len), raw_copy);

    const s_minp: lanes.Sampling = .{ .seed = 77, .temperature = 1.0, .top_p = 1.0, .top_k = 0, .min_p = 0.005 };
    const s_topk: lanes.Sampling = .{ .seed = 88, .temperature = 0.8, .top_p = 0.9, .top_k = 40, .min_p = 0.005 };
    const s_t1: lanes.Sampling = .{ .seed = 99, .temperature = 1.0, .top_p = 1.0, .top_k = 0, .min_p = 0.0 };
    var plan = draw32.Plan{ .rows = rows, .has_mask = true, .any_sampled = true };
    const bits_slice = bits.slice(u32, @as(usize, rows) * words);
    for (0..rows) |r| {
        const sp: ?lanes.Sampling = switch (r / 4) {
            0 => null,
            1 => s_minp,
            2 => null,
            else => if (r % 2 == 0) s_topk else s_t1,
        };
        const mk: MaskKind = switch (r % 4) {
            0 => .none,
            1 => .rand50,
            2 => .sparse5,
            else => .sparse1,
        };
        const pos: u32 = 2048 + @as(u32, @intCast(r));
        plan.specs[r] = .{ .sampling = sp, .position = if (sp != null) pos else 0, .masked = mk != .none };
        fillMask(bits_slice[r * words ..][0..words], vocab, mk, 0xDEAD_0001 +% r *% 53);
    }

    const pool = mtl.objc.Pool.push();
    defer pool.pop();
    const cb = queue.commandBuffer();
    const enc = cb.compute(.concurrent);
    draw32.encodeMaskAndDraw(k, enc, Ref{ .buf = logits }, Ref{ .buf = bits }, Ref{ .buf = parts }, Ref{ .buf = toks }, &plan, vocab);
    enc.end();
    cb.commit();
    cb.wait();
    if (cb.failure()) |msg| {
        std.debug.print("GPU FAILURE in mixed batch: {s}\n", .{msg});
        return error.GpuFailed;
    }

    var mismatches: usize = 0;
    for (toks.slice(u32, rows), 0..) |got, r| {
        const mask = if (plan.specs[r].masked) bits_slice[r * words ..][0..words] else &.{};
        const want = try cpuDraw(gpa, raw_copy[r * vocab ..][0..vocab], scratch, plan.specs[r].sampling, 2048 + @as(u32, @intCast(r)), mask);
        if (got != want) {
            std.debug.print("  MISMATCH mixed row {d}: gpu={d} cpu={d}\n", .{ r, got, want });
            mismatches += 1;
        }
    }
    std.debug.print("  [sample-parity] {s:<44} {d}/{d} exact\n", .{ "mixed 16-row greedy+sampled+masked (262k)", rows - mismatches, rows });
    return mismatches;
}

fn runFirstMaskedCheck(gpa: std.mem.Allocator, device: mtl.Device, queue: mtl.Queue, k: *const nc.kernels.Kernels) !usize {
    const opts = mtl.ResourceOptions.shared | mtl.ResourceOptions.untracked;
    const vocab: u32 = 262144;
    const words = draw32.maskWords(vocab);
    const last_buf = try device.buffer(@as(usize, 2) * vocab * 4, opts);
    defer last_buf.deinit();
    const scratch_logits = try device.buffer(@as(usize, vocab) * 4, opts);
    defer scratch_logits.deinit();
    const bits = try device.buffer(words * 4, opts);
    defer bits.deinit();
    const parts = try device.buffer(128 * 8, opts);
    defer parts.deinit();
    const toks = try device.buffer(4, opts);
    defer toks.deinit();

    const ref_last = try gpa.alloc(f32, @as(usize, 2) * vocab);
    defer gpa.free(ref_last);
    const scratch = try gpa.alloc(f32, vocab);
    defer gpa.free(scratch);
    const mask = try gpa.alloc(u32, words);
    defer gpa.free(mask);
    fillLogits(ref_last, vocab, 2, 0xFACE_B00C);
    @memcpy(last_buf.slice(f32, ref_last.len), ref_last);
    fillMask(mask, vocab, .rand50, 0x1234_5678);

    const sp: lanes.Sampling = .{ .seed = 314, .temperature = 0.85, .top_p = 0.9, .top_k = 40, .min_p = 0.005 };
    var mismatches: usize = 0;
    const got_masked = try draw32.drawLastBuf(queue, k, last_buf, 1, scratch_logits, bits, parts, toks, sp, 512, mask, vocab);
    const want_masked = try cpuDraw(gpa, ref_last[vocab..][0..vocab], scratch, sp, 512, mask);
    if (got_masked != want_masked) mismatches += 1;
    if (!std.mem.eql(f32, last_buf.slice(f32, ref_last.len), ref_last)) {
        std.debug.print("  MISMATCH firstMasked mutated last_buf!\n", .{});
        mismatches += 1;
    }
    const got_unmasked = try draw32.drawLastBuf(queue, k, last_buf, 1, scratch_logits, bits, parts, toks, sp, 513, &.{}, vocab);
    const want_unmasked = try cpuDraw(gpa, ref_last[vocab..][0..vocab], scratch, sp, 513, &.{});
    if (got_unmasked != want_unmasked) mismatches += 1;
    std.debug.print("  [sample-parity] {s:<44} {d}/2 exact (last_buf intact)\n", .{ "firstMasked blit+mask+sample (slot=1, 262k)", 2 - @min(mismatches, 2) });
    return mismatches;
}

pub fn runSampleParity(gpa: std.mem.Allocator, device: mtl.Device, queue: mtl.Queue, k: *const nc.kernels.Kernels) !void {
    const cases = [_]ParityCase{
        .{ .name = "greedy unmasked (262k)", .sampling = null, .mask = .none },
        .{ .name = "greedy rand50 mask (262k)", .sampling = null, .mask = .rand50 },
        .{ .name = "greedy sparse1 mask (262k)", .sampling = null, .mask = .sparse1 },
        .{ .name = "T=1.0 unmasked (262k)", .sampling = .{ .seed = 11, .temperature = 1.0 }, .mask = .none },
        .{ .name = "T=1.0 rand50 mask (262k)", .sampling = .{ .seed = 12, .temperature = 1.0 }, .mask = .rand50 },
        .{ .name = "T=1.0 min_p=0.005 unmasked (262k)", .sampling = .{ .seed = 13, .temperature = 1.0, .min_p = 0.005 }, .mask = .none },
        .{ .name = "T=1.0 min_p=0.005 rand50 mask (262k)", .sampling = .{ .seed = 14, .temperature = 1.0, .min_p = 0.005 }, .mask = .rand50 },
        .{ .name = "T=0.7 top_p=0.9 unmasked (262k)", .sampling = .{ .seed = 15, .temperature = 0.7, .top_p = 0.9 }, .mask = .none },
        .{ .name = "T=0.7 top_p=0.9 rand50 mask (262k)", .sampling = .{ .seed = 16, .temperature = 0.7, .top_p = 0.9 }, .mask = .rand50 },
        .{ .name = "T=0.8 top_k=40 top_p=0.9 min_p=0.005 (262k)", .sampling = .{ .seed = 17, .temperature = 0.8, .top_k = 40, .top_p = 0.9, .min_p = 0.005 }, .mask = .none },
        .{ .name = "T=0.8 top_k=40 top_p=0.9 rand50 mask (262k)", .sampling = .{ .seed = 18, .temperature = 0.8, .top_k = 40, .top_p = 0.9, .min_p = 0.005 }, .mask = .rand50 },
        .{ .name = "T=0.8 top_k=40 sparse5 mask (262k)", .sampling = .{ .seed = 19, .temperature = 0.8, .top_k = 40, .top_p = 0.9, .min_p = 0.005 }, .mask = .sparse5 },
        .{ .name = "T=1.0 top_k=1 rand50 mask (262k)", .sampling = .{ .seed = 20, .temperature = 1.0, .top_k = 1 }, .mask = .rand50 },
        .{ .name = "odd vocab 4099 top_k=40 top_p=0.9 rand50", .sampling = .{ .seed = 21, .temperature = 0.9, .top_k = 40, .top_p = 0.9, .min_p = 0.005 }, .mask = .rand50, .vocab = 4099 },
    };
    std.debug.print("\n--- NemoChonk GPU Sampler + Grammar Mask Parity ({s}, m4={}) ---\n", .{ device.name(), queue.isMetal4() });
    var total_mismatches: usize = 0;
    for (cases, 0..) |c, idx| total_mismatches += try runCase(gpa, device, queue, k, c, idx);
    total_mismatches += try runMixedBatch(gpa, device, queue, k);
    total_mismatches += try runFirstMaskedCheck(gpa, device, queue, k);
    std.debug.print("  total mismatches: {d}\n", .{total_mismatches});
    if (total_mismatches > 0) return error.SampleParityMismatch;
}
