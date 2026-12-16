//! The shared batched head and last-row write-back, split without changing launch arguments.
const std = @import("std");
const cuda = @import("cuda");
const wt = @import("cuda_prompt_wt.zig");
const batch = @import("cuda_batch.zig");
const taps = @import("cuda_batch_taps.zig");
const lanes_taps = @import("cuda_lanes_taps.zig");
const HcKeep = batch.HcKeep;
const dims = wt.dims;
const wide = wt.wide;
const streams = wt.streams;
const vocab = wt.vocab;
const pss_n = batch.pss_n;

/// Q4-DSpark-16 SWA KV ring capacity (`cuda_dspark16.zig:ring_cap`), bounding the trailing post-L39 HC4
/// rows `DSpark16.absorbOne` / `absorbBatch` ever read from `hooks.streams` on long prompt prefills.
pub const dspark_hc4_tail_rows: usize = 2048;

/// Parse `TF_THOR_V14_MTP_PREFILL_MAX` identically to `cuda_dspark16.zig` (default 4096, clamped 0..65536).
pub fn mtpPrefillMaxFrom(raw: ?[]const u8) usize {
    const s = raw orelse return 4096;
    const v = std.fmt.parseInt(usize, std.mem.trim(u8, s, " \t"), 10) catch return 4096;
    return @min(@as(usize, 65536), v);
}

pub fn mtpPrefillMax() usize {
    const raw = if (std.c.getenv("TF_THOR_V14_MTP_PREFILL_MAX")) |v| std.mem.span(v) else null;
    return mtpPrefillMaxFrom(raw);
}

/// How many trailing rows `[n - keep .. n)` of `hooks.streams` require Layer-39 writeback + D2D copy:
/// - Built-in MTP (`!taps_on`), non-prompt, `hooks.keep != null`, multi-lane, or `.all`: all `n` rows.
/// - External drafter without HC4 conditioning (DFlash2: `taps_on and !wants_hc4`): `1` row on `.last`
///   (`d.prompt_last` in `cuda_mtp_ops.zig`), `0` rows on `.none`.
/// - External drafter with HC4 conditioning (Q4-DSpark-16: `taps_on and wants_hc4`):
///   - `pos0 + n <= mtp_prefill_max + 1`: all `n` rows (multi-stream hybrid MTP warmup may read `[0..n)`).
///   - `pos0 + n > mtp_prefill_max + 1`: `@min(n, 2048)` trailing rows (`DSpark16.absorbOne` skips `total - 2048`).
pub fn streamsTailRows(
    logits: batch.Logits,
    prompt: bool,
    has_keep: bool,
    lanes_len: usize,
    taps_on: bool,
    wants_hc4: bool,
    pos0: usize,
    n: usize,
    mtp_prefill_max: usize,
) usize {
    if (n == 0) return 0;
    if (!prompt or has_keep or lanes_len != 0 or !taps_on or logits == .all) return n;
    if (!wants_hc4) return if (logits == .last) 1 else 0;
    if (pos0 + n <= mtp_prefill_max + 1) return n;
    return @min(n, dspark_hc4_tail_rows);
}

pub fn head(self: anytype, logits_host: ?[]u8) !void {
    const s = self.s;
    const n = self.rows;
    const orig_n: usize = if (comptime @hasField(@TypeOf(self.*), "l39_orig_rows"))
        (if (self.l39_orig_rows != 0) self.l39_orig_rows else n)
    else
        n;
    const mixer_keep: HcKeep = if (self.hooks.keep) |kp| kp.mixer else .{};
    switch (self.hooks.logits) {
        .none => {
            if (self.hooks.streams == 0 and mixer_keep.h == 0) return;
            const tail_n = if (self.hooks.streams != 0 and mixer_keep.h == 0)
                streamsTailRows(.none, self.hooks.prompt, self.hooks.keep != null, self.lanes.len, taps.on(), lanes_taps.wants_hc4, self.pos0, orig_n, mtpPrefillMax())
            else
                n;
            if (tail_n == 0) return;
            const src_r0 = n - tail_n;
            const dst_r0 = orig_n - tail_n;
            try self.writeback(src_r0, tail_n);
            try self.copy(self.hooks.streams + dst_r0 * wide * 2, s.h + src_r0 * wide * 2, tail_n * wide * 2);
            if (mixer_keep.h != 0) try self.readoutKeep(self.m.mixer, 0, n, mixer_keep);
            return;
        },
        .all => {
            try self.writeback(0, n);
            try self.copy(self.hooks.streams, s.h, n * wide * 2);
            var row0: usize = 0;
            const gdn_rec = @import("cuda_gdn_recover.zig");
            const parts = @import("cuda_batch_state.zig");
            if (self.lanes.len >= 2 and self.lanes.len <= gdn_rec.max_lanes) {
                if (self.k.gdn_recover) |rec| {
                    const dev_ok = if (@hasField(@TypeOf(s.*), "lanes_dev_streams_ok")) s.lanes_dev_streams_ok else false;
                    if (dev_ok and rec.batch_copy_u4_dev != null) {
                        var widest: usize = 0;
                        for (self.lanes) |l| widest = @max(widest, l.rows);
                        try rec.batchCopyU4Dev(self.stream, s.lanes_dev + parts.dev_streams_off, widest * (wide * 2 / 16), self.lanes.len);
                    } else {
                        var copies: gdn_rec.CopyU4Batch = .{};
                        for (self.lanes) |l| {
                            const bytes = l.rows * wide * 2;
                            const src = s.h + row0 * wide * 2;
                            if (l.streams != 0 and bytes > 0) {
                                if (((l.streams | src | bytes) & 15) == 0) {
                                    copies.item[@intCast(copies.n)] = .{ .dst = l.streams, .src = src, .n_u4 = @intCast(bytes / 16) };
                                    copies.n += 1;
                                } else try self.copy(l.streams, src, bytes);
                            }
                            row0 += l.rows;
                        }
                        if (copies.n > 0) try rec.batchCopyU4(self.stream, copies);
                    }
                } else {
                    for (self.lanes) |l| {
                        try self.copy(l.streams, s.h + row0 * wide * 2, l.rows * wide * 2);
                        row0 += l.rows;
                    }
                }
            } else {
                for (self.lanes) |l| {
                    try self.copy(l.streams, s.h + row0 * wide * 2, l.rows * wide * 2);
                    row0 += l.rows;
                }
            }
            try self.readoutKeep(self.m.mixer, 0, n, mixer_keep);
            const out = if (self.hooks.logits_out != 0) self.hooks.logits_out else return error.UnexpectedTensor;
            if (if (logits_host == null) fast(self, n) else null) |h2| try h2.projectBest(self, self.m.head.native.?, out, n, self.hooks.head_k, self.hooks.head2_best) else try self.projectHead(out, n);
            row0 = 0;
            for (self.lanes) |l| {
                try self.copy(l.logits, out + row0 * vocab * 2, l.rows * vocab * 2);
                row0 += l.rows;
            }
            if (logits_host) |lh| {
                try self.complete();
                const d = self.stream.d;
                try cuda.memory.download(d, out + (n - 1) * vocab * 2, std.mem.sliceAsBytes(lh)[0 .. vocab * 2]);
            }
        },
        .last => {
            // the last row's streams, sums, gates and MoE slots moved to row 0, which keeps 16-byte alignment
            const r = n - 1;
            const tail_n = if (self.hooks.streams != 0)
                streamsTailRows(.last, self.hooks.prompt, self.hooks.keep != null, self.lanes.len, taps.on(), lanes_taps.wants_hc4, self.pos0, orig_n, mtpPrefillMax())
            else
                0;
            if (tail_n > 1) {
                // write back and copy only the trailing rows actually read by the active drafter/MTP head
                const src_r0 = n - tail_n;
                const dst_r0 = orig_n - tail_n;
                try self.writeback(src_r0, tail_n);
                try self.copy(self.hooks.streams + dst_r0 * wide * 2, s.h + src_r0 * wide * 2, tail_n * wide * 2);
                if (r > 0) {
                    try self.copy(s.h, s.h + r * wide * 2, wide * 2);
                    try self.copy(s.pss, s.pss + r * pss_n * 4, pss_n * 4);
                }
            } else {
                if (r > 0) {
                    try self.copy(s.h, s.h + r * wide * 2, wide * 2);
                    try self.copy(s.pss, s.pss + r * pss_n * 4, pss_n * 4);
                    try self.copy(s.inj, s.inj + r * streams * 2, streams * 2);
                    try self.copy(s.y, s.y + r * s.slots * dims * 4, s.slots * dims * 4);
                    if (self.shared_direct) try @import("cuda_thor_pass.zig").copyLastShared(self, r);
                    try self.copy(s.wts, s.wts + r * s.slots * 4, s.slots * 4);
                    if (self.pending_f32) {
                        const moe_stride: usize = if (self.pending_moe_bf16) dims * 2 else dims * 4;
                        try self.copy(s.moe_f32, s.moe_f32 + r * moe_stride, moe_stride);
                    }
                }
                try self.writeback(0, 1);
                if (tail_n == 1) try self.copy(self.hooks.streams + (orig_n - 1) * wide * 2, s.h, wide * 2);
            }
            try self.readout(self.m.mixer, 0, 1);
            try self.projectHead(s.logits, 1);
            if (logits_host) |lh| {
                try self.complete();
                const d = self.stream.d;
                try cuda.memory.download(d, s.logits, std.mem.sliceAsBytes(lh)[0 .. vocab * 2]);
            }
        },
    }
}

/// The two-stage head for these rows: asked for, loaded, one GPU, the whole BF16 head on its one-slice lane tile.
/// Invariant: head_k == 0 (flashnext-score-35b, logprobs, masks) or head_k > 64 ALWAYS stays on exact full-vocab BF16 projectHead.
fn fast(self: anytype, n: usize) ?*const @import("cuda_head2.zig").Head2 {
    const head2 = @import("cuda_head2.zig");
    const h2 = self.m.head2 orelse return null;
    const w = self.m.head.native orelse return null;
    if (!head2.fastHeadEligible(self.hooks.head_k, self.m.collective != null, self.m.head.n, n)) return null;
    if (w.mode != .bf16 or w.scale != 1.0 or cuda.qmmf.slices(w) != 1 or n >= cuda.qmmf.prompt_rows) return null;
    return h2;
}

/// Column tiles keep their own reduction order; each gathered row restores global vocabulary order.
pub fn projectHead(self: anytype, out: u64, n: usize) !void {
    const s = self.s;
    if (self.m.head.n == vocab) {
        _ = try self.lane(s.mixed, s.xsm, self.m.head, out, s.dummy, n, 1);
        return;
    }
    if (self.m.head.n != vocab / 2 or n > s.cap or n > s.head_rows) return error.UnexpectedTensor;
    const c = self.m.collective orelse return error.TensorParallelUnavailable;
    _ = try self.lane(s.mixed, s.xsm, self.m.head, s.head_local, s.dummy, n, 1);
    for (0..n) |r| try c.gather(self.stream, s.head_local + r * vocab, out + r * vocab * 2, vocab / 2);
}

test "W15C-1 post-L39 hooks.streams tail sizing: lossless across MTP, DFlash2, and Q4-DSpark-16" {
    const t = std.testing;
    // Env parser mirrors cuda_dspark16.zig (default 4096, clamped 0..65536).
    try t.expectEqual(@as(usize, 4096), mtpPrefillMaxFrom(null));
    try t.expectEqual(@as(usize, 0), mtpPrefillMaxFrom("0"));
    try t.expectEqual(@as(usize, 8192), mtpPrefillMaxFrom(" 8192 "));
    try t.expectEqual(@as(usize, 65536), mtpPrefillMaxFrom("999999"));
    try t.expectEqual(@as(usize, 4096), mtpPrefillMaxFrom("bad"));

    // Built-in MTP (no external drafter): ALL n rows required for forwardPrefill.
    try t.expectEqual(@as(usize, 32545), streamsTailRows(.last, true, false, 0, false, false, 0, 32545, 4096));
    try t.expectEqual(@as(usize, 16384), streamsTailRows(.none, true, false, 0, false, false, 0, 16384, 4096));

    // DFlash2 (taps_on, !wants_hc4): only 1 row on .last (d.prompt_last), 0 on .none.
    try t.expectEqual(@as(usize, 1), streamsTailRows(.last, true, false, 0, true, false, 0, 32545, 4096));
    try t.expectEqual(@as(usize, 0), streamsTailRows(.none, true, false, 0, true, false, 0, 16384, 4096));

    // Q4-DSpark-16 (taps_on, wants_hc4):
    // - Short prompts (pos0 + n <= mtp_prefill_max + 1): keep all n rows for multi-stream hybrid MTP warmup.
    try t.expectEqual(@as(usize, 2048), streamsTailRows(.last, true, false, 0, true, true, 0, 2048, 4096));
    try t.expectEqual(@as(usize, 4096), streamsTailRows(.last, true, false, 0, true, true, 0, 4096, 4096));
    try t.expectEqual(@as(usize, 4097), streamsTailRows(.last, true, false, 0, true, true, 0, 4097, 4096));
    // - Long prompts (pos0 + n > mtp_prefill_max + 1): only last 2048 rows (DSpark SWA ring_cap=2048).
    try t.expectEqual(@as(usize, 2048), streamsTailRows(.last, true, false, 0, true, true, 0, 32545, 4096));
    try t.expectEqual(@as(usize, 2048), streamsTailRows(.last, true, false, 0, true, true, 15, 32545, 4096));
    try t.expectEqual(@as(usize, 2048), streamsTailRows(.last, true, false, 0, true, true, 0, 4098, 4096));
    try t.expectEqual(@as(usize, 2048), streamsTailRows(.none, true, false, 0, true, true, 0, 16384, 4096));
    // - Resume chunk shorter than 2048 ending past mtp_prefill_max: clamped to n.
    try t.expectEqual(@as(usize, 512), streamsTailRows(.last, true, false, 0, true, true, 8192, 512, 4096));

    // Safety guards: non-prompt, keep!=null, multi-lane, or .all always keep all n rows.
    try t.expectEqual(@as(usize, 32545), streamsTailRows(.last, false, false, 0, true, true, 0, 32545, 4096));
    try t.expectEqual(@as(usize, 32545), streamsTailRows(.last, true, true, 0, true, true, 0, 32545, 4096));
    try t.expectEqual(@as(usize, 32545), streamsTailRows(.last, true, false, 2, true, true, 0, 32545, 4096));
    try t.expectEqual(@as(usize, 32), streamsTailRows(.all, true, false, 0, true, true, 0, 32, 4096));
}
