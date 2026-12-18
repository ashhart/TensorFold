//! Host regression tests for dual_rewind layout, capture/rewind bounds, conv1d restore, and accuracy metrics.
const std = @import("std");
const dr = @import("dual_rewind.zig");
const restore = @import("dual_rewind_restore.zig");

test "compareLogits handles empty, mismatched-length, and valid BF16 slices" {
    const empty = dr.compareLogits(&.{}, &.{});
    try std.testing.expectEqual(@as(f64, 0.0), empty.max_err);
    try std.testing.expectEqual(@as(f64, 0.0), empty.kl);

    const mismatch = dr.compareLogits(&.{0x3F80}, &.{ 0x3F80, 0x4000 });
    try std.testing.expectEqual(@as(f64, 0.0), mismatch.max_err);
    try std.testing.expectEqual(@as(f64, 0.0), mismatch.kl);

    const same = dr.compareLogits(&.{ 0x3F80, 0x4000 }, &.{ 0x3F80, 0x4000 });
    try std.testing.expectEqual(@as(f64, 0.0), same.max_err);
    try std.testing.expectApproxEqAbs(@as(f64, 0.0), same.kl, 1e-12);
}

test "computeTapeLayout and checkedCaptureRange refuse zero dims and integer overflows" {
    try std.testing.expect(dr.align256Checked(std.math.maxInt(usize) - 10) == null);
    try std.testing.expectEqual(@as(usize, 256), dr.align256Checked(1).?);

    try std.testing.expectError(error.InvalidRewindConfig, dr.computeTapeLayout(0, 64, 4, 8, 512));
    try std.testing.expectError(error.InvalidRewindConfig, dr.computeTapeLayout(4, 0, 4, 8, 512));
    try std.testing.expectError(error.InvalidRewindConfig, dr.computeTapeLayout(4, 64, 0, 8, 512));
    try std.testing.expectError(error.InvalidRewindConfig, dr.computeTapeLayout(4, 64, 4, 0, 512));
    try std.testing.expectError(error.InvalidRewindConfig, dr.computeTapeLayout(4, 64, 4, 8, 0));
    try std.testing.expectError(error.InvalidRewindConfig, dr.computeTapeLayout(std.math.maxInt(usize), 64, 4, 8, 512));

    const lay = try dr.computeTapeLayout(2, 16, 4, 8, 128);
    try std.testing.expectEqual(@as(usize, 16 * 4 * 128 * 2), lay.k_ls);
    try std.testing.expectEqual(@as(usize, 2 * lay.k_ls), lay.k_bytes);
    try std.testing.expectEqual(@as(usize, 256), lay.head_bytes);

    try std.testing.expectEqual(@as(u32, 16), try dr.checkedCaptureRange(10, 6, 16));
    try std.testing.expectError(error.TapeOverflow, dr.checkedCaptureRange(10, 7, 16));
    try std.testing.expectError(error.TapeOverflow, dr.checkedCaptureRange(std.math.maxInt(u32) - 2, 10, std.math.maxInt(u32)));
}

test "planRewindHeads refuses invalid positions/buffers and preserves all 7 policies" {
    const a = std.testing.allocator;
    const n_lin: usize = 1;
    const nv: usize = 2;
    const tape_len: u32 = 16;
    const dec_stride: usize = @as(usize, tape_len) * nv * 4;
    const dec_buf = try a.alloc(u8, n_lin * dec_stride);
    defer a.free(dec_buf);

    // Head 0: strong memory (alpha=0.999) picks backward; Head 1: post-flush triggers extension.
    for (0..tape_len) |t| {
        const h0: f32 = 0.999;
        const h1: f32 = if (t < 12) 0.999 else 0.05;
        std.mem.writeInt(u32, dec_buf[(t * nv + 0) * 4 ..][0..4], @bitCast(h0), .little);
        std.mem.writeInt(u32, dec_buf[(t * nv + 1) * 4 ..][0..4], @bitCast(h1), .little);
    }

    var modes: [2]u32 = undefined;
    var starts: [2]u32 = undefined;

    // Invalid ranges (including target_pos >= cur_pos which previously underflowed) must fail cleanly.
    try std.testing.expectError(error.InvalidRewindRange, restore.planRewindHeads(n_lin, nv, 14, 0, tape_len, false, 0, .dual_rewind_certified, 2, dec_buf, dec_stride, &modes, &starts));
    try std.testing.expectError(error.InvalidRewindRange, restore.planRewindHeads(n_lin, nv, 14, 14, tape_len, false, 0, .dual_rewind_certified, 2, dec_buf, dec_stride, &modes, &starts));
    try std.testing.expectError(error.InvalidRewindRange, restore.planRewindHeads(n_lin, nv, 14, 15, tape_len, false, 0, .dual_rewind_certified, 2, dec_buf, dec_stride, &modes, &starts));
    try std.testing.expectError(error.InvalidRewindRange, restore.planRewindHeads(n_lin, nv, 17, 12, tape_len, false, 0, .dual_rewind_certified, 2, dec_buf, dec_stride, &modes, &starts));
    try std.testing.expectError(error.BufferTooSmall, restore.planRewindHeads(n_lin, nv, 14, 12, tape_len, false, 0, .dual_rewind_certified, 2, dec_buf[0..16], dec_stride, &modes, &starts));
    try std.testing.expectError(error.BufferTooSmall, restore.planRewindHeads(n_lin, nv, 14, 12, tape_len, false, 0, .dual_rewind_certified, 2, dec_buf, dec_stride, modes[0..1], &starts));

    // Certified dual-rewind: head 0 picks backward c_t-inverse (mode 0); head 1 extends to t=0 (mode 1).
    const rep_cert = try restore.planRewindHeads(n_lin, nv, 14, 12, tape_len, false, 0, .dual_rewind_certified, 2, dec_buf, dec_stride, &modes, &starts);
    try std.testing.expectEqual(@as(usize, 2), rep_cert.heads_total);
    try std.testing.expectEqual(@as(usize, 1), rep_cert.heads_backward);
    try std.testing.expectEqual(@as(usize, 1), rep_cert.heads_forward);
    try std.testing.expectEqual(@as(usize, 1), rep_cert.heads_extended);
    try std.testing.expectEqual(@as(u32, 0), modes[0]);
    try std.testing.expectEqual(@as(u32, 1), modes[1]);
    try std.testing.expectEqual(@as(u32, 0), starts[1]);

    // Anchor replay policy uses mode 3 when anchor_pos <= target_pos, else mode 1 from 0.
    const rep_anc = try restore.planRewindHeads(n_lin, nv, 14, 12, tape_len, true, 6, .replay_ssm_tape, 2, dec_buf, dec_stride, &modes, &starts);
    try std.testing.expectEqual(@as(usize, 2), rep_anc.heads_forward);
    try std.testing.expectEqual(@as(u32, 3), modes[0]);
    try std.testing.expectEqual(@as(u32, 6), starts[0]);
}

test "restoreConvHistory enforces bounds and restores exact 3-tap history" {
    const a = std.testing.allocator;
    const n_lin: usize = 2;
    const qkv_dim: usize = 4;
    const row_bytes: usize = qkv_dim * 2;
    const tape_len: u32 = 5;
    const tape_stride: usize = @as(usize, tape_len) * row_bytes;
    const hist_stride: usize = 3 * row_bytes;

    const tape = try a.alloc(u8, n_lin * tape_stride);
    defer a.free(tape);
    for (0..n_lin) |li| {
        for (0..tape_len) |t| {
            @memset(tape[li * tape_stride + t * row_bytes ..][0..row_bytes], @intCast(li * 16 + t + 1));
        }
    }
    const hist = try a.alloc(u8, n_lin * hist_stride);
    defer a.free(hist);

    try std.testing.expectError(error.InvalidRewindRange, restore.restoreConvHistory(n_lin, qkv_dim, 6, tape_len, tape, tape_stride, hist, hist_stride));
    try std.testing.expectError(error.BufferTooSmall, restore.restoreConvHistory(n_lin, qkv_dim, 4, tape_len, tape, tape_stride, hist[0..8], hist_stride));
    try std.testing.expectError(error.BufferTooSmall, restore.restoreConvHistory(n_lin, qkv_dim, 4, tape_len, tape, tape_stride, hist, row_bytes * 2));

    // target_pos = 2 fills slot 0 with zero, slot 1 with t=0, slot 2 with t=1.
    @memset(hist, 0xFF);
    try restore.restoreConvHistory(n_lin, qkv_dim, 2, tape_len, tape, tape_stride, hist, hist_stride);
    try std.testing.expectEqual(@as(u8, 0), hist[0]);
    try std.testing.expectEqual(@as(u8, 1), hist[row_bytes]);
    try std.testing.expectEqual(@as(u8, 2), hist[2 * row_bytes]);
    try std.testing.expectEqual(@as(u8, 0), hist[hist_stride]);
    try std.testing.expectEqual(@as(u8, 17), hist[hist_stride + row_bytes]);
    try std.testing.expectEqual(@as(u8, 18), hist[hist_stride + 2 * row_bytes]);

    // target_pos = 4 fills slots 0, 1, 2 with t=1, 2, 3.
    try restore.restoreConvHistory(n_lin, qkv_dim, 4, tape_len, tape, tape_stride, hist, hist_stride);
    try std.testing.expectEqual(@as(u8, 2), hist[0]);
    try std.testing.expectEqual(@as(u8, 3), hist[row_bytes]);
    try std.testing.expectEqual(@as(u8, 4), hist[2 * row_bytes]);
}

test "computeStateAccuracy validates buffer spans and cleans up on OOM" {
    const a = std.testing.allocator;
    const head_elems: usize = 128 * 128;
    const ref = try a.alloc(f32, head_elems);
    defer a.free(ref);
    const got = try a.alloc(f32, head_elems);
    defer a.free(got);
    @memset(ref, 1.0);
    @memset(got, 1.0);

    var rep = dr.RewindReport{};
    try std.testing.expectError(error.InvalidRewindConfig, dr.computeStateAccuracy(a, 0, 1, head_elems, ref, got, &rep));
    try std.testing.expectError(error.BufferTooSmall, dr.computeStateAccuracy(a, 1, 1, head_elems, ref[0..10], got, &rep));

    var fa = std.testing.FailingAllocator.init(a, .{ .fail_index = 0 });
    try std.testing.expectError(error.OutOfMemory, dr.computeStateAccuracy(fa.allocator(), 1, 1, head_elems, ref, got, &rep));

    try dr.computeStateAccuracy(a, 1, 1, head_elems, ref, got, &rep);
    try std.testing.expectEqual(@as(f64, 0.0), rep.max_rel_err);
    try std.testing.expectEqual(@as(usize, 1), rep.exact_1e3_heads);
}
