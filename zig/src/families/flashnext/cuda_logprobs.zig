//! Flash Next CUDA logprobs (first_row + decode rows) and prompt_logprobs (TP=1 and TP=4, zero extra device VRAM).
const std = @import("std");
const cuda = @import("cuda");
const lanes = @import("lanes");
const be = lanes.backend;
const flashnext_geom = @import("cuda_shape.zig");

const LogRow = lanes.LogprobRow;
pub const batch_rows: usize = 32;

/// Prompt logprobs hook carried through `batch.Hooks`: projects rows [0, count) in slices into `out`.
pub const PromptRows = struct {
    count: usize,
    out: u64,
    max_rows: usize = batch_rows,
    ctx: ?*anyopaque = null,
    on_batch: ?*const fn (ctx: *anyopaque, logits: u64, row0: usize, rows: usize) anyerror!void = null,
};

fn downloadBytes(d: *const cuda.Driver, ptr: u64, dst: []u8) !void {
    try cuda.memory.download(d, ptr, dst);
}

/// Lazily allocated host scratch buffers for fp64-normalized bf16 logprobs (zero allocations unless requested).
pub const State = struct {
    gpa: ?std.mem.Allocator = null,
    raw: []u8 = &.{},
    f32s: []f32 = &.{},

    pub fn deinit(self: *State) void {
        if (self.gpa) |gpa| {
            if (self.raw.len > 0) gpa.free(self.raw);
            if (self.f32s.len > 0) gpa.free(self.f32s);
        }
        self.* = .{};
    }

    fn ensure(self: *State, gpa: std.mem.Allocator, raw_bytes: usize, vocab: usize) !void {
        if (self.raw.len < raw_bytes) {
            const buf = try gpa.alloc(u8, raw_bytes);
            if (self.gpa) |old| if (self.raw.len > 0) old.free(self.raw);
            self.raw = buf;
            self.gpa = gpa;
        }
        if (self.f32s.len < vocab) {
            const buf = try gpa.alloc(f32, vocab);
            if (self.gpa) |old| if (self.f32s.len > 0) old.free(self.f32s);
            self.f32s = buf;
            self.gpa = gpa;
        }
    }

    /// Compute `rows` logprob rows from device bf16 `[rows, vocab]` logits using fp64 LSE (`lanes.logprob.f32Row`).
    pub fn fillDeviceRows(self: *State, gpa: std.mem.Allocator, d: *const cuda.Driver, stream: cuda.Stream, logits: u64, vocab: usize, picks: []const u32, k: u8, need_rank: bool, out: []LogRow) !void {
        if (picks.len == 0) return;
        const row_bytes = vocab * 2;
        try self.ensure(gpa, @min(picks.len, batch_rows) * row_bytes, vocab);
        try stream.synchronize();
        var at: usize = 0;
        while (at < picks.len) : (at += batch_rows) {
            const n = @min(batch_rows, picks.len - at);
            const slice = self.raw[0 .. n * row_bytes];
            try downloadBytes(d, logits + at * row_bytes, slice);
            for (picks[at..][0..n], 0..) |pick, i| {
                out[at + i] = bf16BytesRowInto(self.f32s[0..vocab], slice[i * row_bytes ..][0..row_bytes], vocab, pick, k, need_rank);
            }
        }
    }
};

/// Unpack little-endian bf16 logits into exact f32s and score with fp64 LSE so large peaks never overshoot sum=1.
pub fn bf16BytesRowInto(f32s: []f32, raw: []const u8, vocab: usize, pick: u32, k: u8, need_rank: bool) LogRow {
    for (f32s[0..vocab], 0..) |*v, i| {
        const w = std.mem.readInt(u16, raw[2 * i ..][0..2], .little);
        v.* = @bitCast(@as(u32, w) << 16);
    }
    var r = lanes.logprob.f32Row(f32s[0..vocab], pick, k);
    if (need_rank and pick < vocab) {
        const pk = f32s[pick];
        var rank: u32 = 0;
        for (f32s[0..vocab], 0..) |x, id| {
            if (x > pk or (x == pk and id <= pick)) rank += 1;
        }
        r.rank = rank;
    }
    return r;
}

/// Compute one logprob row from host little-endian bf16 bytes `[vocab * 2]` using fp64 LSE.
pub fn bf16BytesRow(gpa: std.mem.Allocator, raw: []const u8, vocab: usize, pick: u32, k: u8) !LogRow {
    const f32s = try gpa.alloc(f32, vocab);
    defer gpa.free(f32s);
    return bf16BytesRowInto(f32s, raw, vocab, pick, k, false);
}

/// Number of rows in chunk `[at, stop)` of `total` prompt tokens that predict a next prompt token.
pub fn promptScoreCount(at: usize, stop: usize, total: usize) usize {
    if (stop <= at or total <= 1) return 0;
    const limit = @min(stop, total - 1);
    return limit -| at;
}

pub fn NS(comptime S: flashnext_geom.Shape) type {
    return struct {
        const prompt = @import("cuda_prompt.zig").NS(S);
        const parts = @import("cuda_batch_state.zig").NS(S);
        const vocab = prompt.vocabulary;

        const PromptCtx = struct {
            gpa: std.mem.Allocator,
            d: *const cuda.Driver,
            stream: cuda.Stream,
            lp: *State,
            s: *lanes.Stream,
            picks: []const u32,
            k: u8,

            fn onBatch(raw: *anyopaque, logits: u64, row0: usize, rows: usize) anyerror!void {
                const c: *PromptCtx = @ptrCast(@alignCast(raw));
                const start = c.s.prompt_rows.items.len;
                try c.s.prompt_rows.resize(c.gpa, start + rows);
                errdefer c.s.prompt_rows.shrinkRetainingCapacity(start);
                try c.lp.fillDeviceRows(c.gpa, c.d, c.stream, logits, vocab, c.picks[row0..][0..rows], c.k, true, c.s.prompt_rows.items[start..][0..rows]);
            }
        };

        pub fn FirstRow(comptime Cuda: type) type {
            return struct {
                pub fn call(ptr: *anyopaque, s: *lanes.Stream) anyerror!LogRow {
                    const self: *Cuda = @ptrCast(@alignCast(ptr));
                    const l = try self.lane(s);
                    const k = s.logprobs orelse return error.LogprobsUnsupported;
                    const tok = l.first_token orelse return error.NoFirstRow;
                    return bf16BytesRow(self.gpa, l.seq.logits, vocab, tok, k);
                }
            };
        }

        /// Prefill one chunk `[at, stop)`, populating `s.prompt_rows` when `s.prompt_logprobs != null`.
        pub fn prefillChunk(comptime Tri: type, self: anytype, s: *lanes.Stream, l: anytype, ids: []const u32, at: usize, stop: usize, marks: [parts.max_marks]parts.Mark, last: bool) !void {
            var pctx: PromptCtx = undefined;
            var pr: ?PromptRows = null;
            if (s.prompt_logprobs) |k| {
                if (at == 0) {
                    s.prompt_rows.clearRetainingCapacity();
                    try s.prompt_rows.ensureTotalCapacity(self.gpa, ids.len -| 1);
                }
                const cnt = promptScoreCount(at, stop, ids.len);
                if (cnt > 0) {
                    pctx = .{ .gpa = self.gpa, .d = self.engine.driver, .stream = self.stream, .lp = &self.lp, .s = s, .picks = ids[at + 1 ..][0..cnt], .k = k };
                    pr = .{ .count = cnt, .out = self.logits.ptr, .ctx = &pctx, .on_batch = PromptCtx.onBatch };
                }
            }
            if (self.dflash) |df| {
                if (pr != null) return error.UnsupportedPromptLogprobs;
                try df.prefillLane(Tri, self.tri(), self.engine, self.stream, &l.seq, &l.dflash, ids, at, stop, marks, last);
            } else if (l.draft) |*d| {
                var ops = self.ops();
                ops.prompt_rows = pr;
                try ops.prefillChunk(&l.seq, d, ids, at, stop, marks);
            } else if (self.ranks) |r| {
                try r.forward(Tri, self.tri(), &l.seq, ids[at..stop], .{ .logits = if (last) .last else .none, .prompt = true, .prompt_rows = pr });
            } else {
                try self.engine.forward(Tri, self.tri(), &l.seq, ids[at..stop], .{ .logits = if (last) .last else .none, .prompt = true, .marks = marks, .prompt_rows = pr });
            }
        }

        /// Plain-decode sampling + optional logprob row from host `q.logits`.
        pub fn finishPlain(self: anytype, seqs: []const *prompt.Seq, windows: []const be.Window, out: []be.Verified, at_window: []const usize) !void {
            for (seqs, at_window) |q, wi| {
                const tok = try self.tokenAt(q, windows[wi].stream, windows[wi].positions[0], windows[wi].masks, windows[wi]);
                out[wi].sampled[0] = tok;
                if (windows[wi].stream.logprobs) |k| if (out[wi].rows.len > 0) {
                    out[wi].rows[0] = try bf16BytesRow(self.gpa, q.logits, vocab, tok, k);
                };
            }
        }

        pub fn anyLogprobs(wins: []const be.Window, out: []const be.Verified, group: []const usize) bool {
            for (group) |wi| if (wins[wi].stream.logprobs != null and out[wi].rows.len > 0) return true;
            return false;
        }

        /// Snapshot raw device logits before in-place penalize for drafted streams asking for logprobs.
        pub fn saveRawDrafted(self: anytype, wins: []const be.Window, out: []const be.Verified, group: []const usize, ds: anytype, shared: bool) ![]u8 {
            var total_rows: usize = 0;
            for (group) |wi| if (wins[wi].stream.logprobs != null and out[wi].rows.len > 0) {
                total_rows += wins[wi].rows();
            };
            const buf = try self.gpa.alloc(u8, total_rows * vocab * 2);
            errdefer self.gpa.free(buf);
            try self.stream.synchronize();
            var src_off: usize = 0;
            var dst_off: usize = 0;
            for (group, ds) |wi, d| {
                const r = wins[wi].rows();
                if (wins[wi].stream.logprobs != null and out[wi].rows.len > 0) {
                    const ptr = if (shared) self.logits.ptr + src_off * vocab * 2 else d.logits.ptr;
                    const len = r * vocab * 2;
                    try downloadBytes(self.engine.driver, ptr, buf[dst_off..][0..len]);
                    dst_off += len;
                }
                src_off += r;
            }
            return buf;
        }

        /// Fill drafted `out[wi].rows` (from saved raw bytes if penalized, else device fp64-LSE download).
        pub fn finishDrafted(self: anytype, wins: []const be.Window, out: []be.Verified, group: []const usize, ds: anytype, shared: bool, raw_saved: ?[]const u8) !void {
            var src_off: usize = 0;
            var saved_off: usize = 0;
            for (group, ds) |wi, d| {
                const r = wins[wi].rows();
                if (wins[wi].stream.logprobs) |k| if (out[wi].rows.len >= r) {
                    if (raw_saved) |raw| {
                        for (0..r) |ri| {
                            const slice = raw[saved_off + ri * vocab * 2 ..][0 .. vocab * 2];
                            out[wi].rows[ri] = try bf16BytesRow(self.gpa, slice, vocab, out[wi].sampled[ri], k);
                        }
                        saved_off += r * vocab * 2;
                    } else {
                        const ptr = if (shared) self.logits.ptr + src_off * vocab * 2 else d.logits.ptr;
                        try self.lp.fillDeviceRows(self.gpa, self.engine.driver, self.stream, ptr, vocab, out[wi].sampled[0..r], k, false, out[wi].rows[0..r]);
                    }
                };
                src_off += r;
            }
        }

        test "promptScoreCount covers multi-chunk prompt boundaries without scoring the final row" {
            try std.testing.expectEqual(@as(usize, 0), promptScoreCount(0, 1, 1));
            try std.testing.expectEqual(@as(usize, 9), promptScoreCount(0, 10, 10));
            try std.testing.expectEqual(@as(usize, 1024), promptScoreCount(0, 1024, 2500));
            try std.testing.expectEqual(@as(usize, 1024), promptScoreCount(1024, 2048, 2500));
            try std.testing.expectEqual(@as(usize, 451), promptScoreCount(2048, 2500, 2500));
            try std.testing.expectEqual(@as(usize, 2499), promptScoreCount(0, 1024, 2500) + promptScoreCount(1024, 2048, 2500) + promptScoreCount(2048, 2500, 2500));
        }

        test "bf16BytesRow matches lanes.logprob.f32Row and never overshoots sum=1 on +34 peaks" {
            const words = [_]u16{ 0x3f80, 0x4000, 0x4040, 0x3f00 }; // 1.0, 2.0, 3.0, 0.5
            var raw: [words.len * 2]u8 = undefined;
            var f32s: [words.len]f32 = undefined;
            for (words, 0..) |w, i| {
                std.mem.writeInt(u16, raw[2 * i ..][0..2], w, .little);
                f32s[i] = @bitCast(@as(u32, w) << 16);
            }
            const got = try bf16BytesRow(std.testing.allocator, &raw, words.len, 1, 3);
            const want = lanes.logprob.f32Row(&f32s, 1, 3);
            try std.testing.expectEqual(want.token, got.token);
            try std.testing.expectEqual(want.count, got.count);
            try std.testing.expectEqual(want.logprob, got.logprob);
            try std.testing.expectEqualSlices(u32, want.ids[0..3], got.ids[0..3]);
            try std.testing.expectEqualSlices(f32, want.logprobs[0..3], got.logprobs[0..3]);

            // Peak +34 with 7 rivals at +18.625 (~1.47e-6 mass): f32 LSE rounds to 34; fp64 LSE keeps sum <= 1+1e-6.
            var peak_raw: [512 * 2]u8 = undefined;
            var peak_f32: [512]f32 = undefined;
            std.mem.writeInt(u16, peak_raw[0..2], 0x4208, .little); // +34.0
            for (1..8) |i| std.mem.writeInt(u16, peak_raw[2 * i ..][0..2], 0x4195, .little); // +18.625 (-15.375)
            for (8..20) |i| std.mem.writeInt(u16, peak_raw[2 * i ..][0..2], 0x4170, .little); // +15.0 (-19.0)
            for (20..512) |i| std.mem.writeInt(u16, peak_raw[2 * i ..][0..2], 0xc1a0, .little); // -20.0
            const r = bf16BytesRowInto(&peak_f32, &peak_raw, 512, 0, 20, true);
            try std.testing.expectEqual(@as(u32, 1), r.rank);
            try std.testing.expect(r.logprob < 0.0);
            var sum: f64 = 0;
            for (0..20) |i| {
                try std.testing.expect(r.logprobs[i] <= 0.0);
                sum += @exp(@as(f64, r.logprobs[i]));
            }
            try std.testing.expect(sum <= 1.0 + 1e-6);

            // Equal-logit tie breaks rank to the lower token id, matching f32Row's top-k order.
            const r_tie1 = bf16BytesRowInto(&peak_f32, &peak_raw, 512, 1, 20, true);
            const r_tie2 = bf16BytesRowInto(&peak_f32, &peak_raw, 512, 2, 20, true);
            try std.testing.expectEqual(@as(u32, 2), r_tie1.rank);
            try std.testing.expectEqual(@as(u32, 3), r_tie2.rank);
        }
    };
}
