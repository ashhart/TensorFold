//! Flash Next's logprob rows: the sample module's tf_logprob_rows over rows already on the device.
const std = @import("std");
const cuda = @import("cuda");
const lanes = @import("lanes");
const flashnext_geom = @import("cuda_shape.zig");
const be = lanes.backend;

pub const LogRow = lanes.LogprobRow;
pub const row_words = lanes.logprob.words;
/// The windows one verify takes (a round takes at most this many streams), each its own slot of words.
pub const windows = 32;

/// The sample module's kernel and the mapped buffers one read needs, made at the first ask.
pub const State = struct {
    mod: cuda.Module,
    draws: cuda.sample.Draws,
    /// The prompt's last row uploaded from its host copy (a first row's source).
    row: cuda.HostBuffer,
    picks: cuda.HostBuffer,
    words: cuda.HostBuffer,
    /// The rows a window's slot holds: the load's window buffer width (mtp.bufferRows()).
    rows: usize,
    /// Raw copies of penalized askers' rows, taken BEFORE `penalize` lowers them in place (C2).
    raw: ?cuda.DeviceBuffer = null,

    pub fn deinit(self: *State, gpa: std.mem.Allocator) void {
        if (self.raw) |*b| b.free();
        self.words.free();
        self.picks.free();
        self.row.free();
        self.mod.unload();
        gpa.destroy(self);
    }
};

/// A verify's rows from its slot's words: row i's pick is the sampled token at its row.
fn readRowsTop(o: *be.Verified, slot: []const u32, k: u8) void {
    for (o.rows, o.sampled, 0..) |*r, pick, i|
        r.* = LogRow.fromWords(slot[i * row_words ..][0..row_words], pick, k);
}

pub fn NS(comptime S: flashnext_geom.Shape, comptime Cuda: type) type {
    return struct {
        const prompt = @import("cuda_prompt.zig").NS(S);
        const mtp = @import("cuda_mtp.zig").NS(S);
        const verify = @import("cuda_lanes_verify.zig").NS(S);

        /// A verify's rows from its slot's words: row i's pick is the sampled token at its row.
        pub fn readRows(o: *be.Verified, slot: []const u32, k: u8) void {
            readRowsTop(o, slot, k);
        }

        /// The state at the first use; a build without embedded kernels has no rows to give.
        pub fn ensure(self: *Cuda) !*State {
            if (self.lp) |lp| return lp;
            if (!cuda.kernels.available) return error.LogprobsUnsupported;
            const d = self.engine.driver;
            var mod = try cuda.Module.load(d, cuda.kernels.sample);
            errdefer mod.unload();
            const draws = try cuda.sample.Draws.resolve(mod);
            const rows = mtp.bufferRows();
            const lp = try self.gpa.create(State);
            errdefer self.gpa.destroy(lp);
            lp.* = .{ .mod = mod, .draws = draws, .row = undefined, .picks = undefined, .words = undefined, .rows = rows };
            lp.row = try cuda.HostBuffer.allocMapped(d, prompt.vocabulary * 2);
            errdefer lp.row.free();
            lp.picks = try cuda.HostBuffer.allocMapped(d, windows * rows * 4);
            errdefer lp.picks.free();
            lp.words = try cuda.HostBuffer.allocMapped(d, windows * rows * row_words * 4);
            self.lp = lp;
            return lp;
        }

        /// One launch: `picks`' rows at `src`, their words into slot `slot`, queued after the pass that wrote `src`.
        pub fn launch(self: *Cuda, src: u64, picks: []const u32, k: u8, slot: usize) !void {
            const lp = try ensure(self);
            if (slot >= windows or picks.len == 0 or picks.len > lp.rows) return error.WindowTooWide;
            const at = slot * lp.rows;
            @memcpy(lp.picks.slice(u32)[at..][0..picks.len], picks);
            const picks_dev = try lp.picks.device();
            const words_dev = try lp.words.device();
            try lp.draws.logprobRows(self.stream, src, prompt.vocabulary, picks_dev + at * 4, k, false, words_dev + at * row_words * 4, picks.len);
        }

        /// The verify's hook (cuda_lanes_verify.LogprobLaunch) over this engine.
        pub fn hook(self: *Cuda) verify.LogprobLaunch {
            return .{ .ctx = self, .launch = call, .keep_raw = keepRaw };
        }

        fn call(ctx: *anyopaque, src: u64, picks: []const u32, k: u8, slot: usize) anyerror!void {
            const self: *Cuda = @ptrCast(@alignCast(ctx));
            try launch(self, src, picks, k, slot);
        }

        /// Backend.first_row: the prompt's last row's row for the drawn first token.
        pub fn firstRowFn(ptr: *anyopaque, s: *lanes.Stream) anyerror!LogRow {
            const self: *Cuda = @ptrCast(@alignCast(ptr));
            return firstRow(self, try self.lane(s), s.logprobs);
        }

        /// Backend.first: the prompt's last row's draw.
        pub fn firstFn(ptr: *anyopaque, s: *lanes.Stream, position: u64) anyerror!u64 {
            return first(@ptrCast(@alignCast(ptr)), s, position, &.{});
        }

        /// Backend.first_masked: the first token drawn among `mask`'s allowed tokens (structured output).
        pub fn firstMaskedFn(ptr: *anyopaque, s: *lanes.Stream, position: u64, mask: []const u32) anyerror!u64 {
            return first(@ptrCast(@alignCast(ptr)), s, position, mask);
        }

        /// Backend.first and first_masked: the prompt's last row's draw, its pick kept for firstRow.
        pub fn first(self: *Cuda, s: *lanes.Stream, position: u64, mask: []const u32) !u64 {
            const l = try self.lane(s);
            if (l.filled != null or position != l.seq.fed) return error.PositionMismatch;
            return takeFirst(self, l, s, try self.tokenAt(&l.seq, s, position, mask, null));
        }

        /// The first token's handle, its pick kept for firstRow (a stream without logprobs keeps none).
        pub fn takeFirst(self: *Cuda, l: anytype, s: *lanes.Stream, token: u32) u64 {
            if (s.logprobs != null) {
                l.first = null;
                l.first_pick = token;
            }
            return self.take(token);
        }

        /// The prompt's last row's row for the drawn first token, over the host copy the pass left in the sequence.
        pub fn firstRow(self: *Cuda, l: anytype, k: ?u8) !LogRow {
            if (l.first) |row| return row;
            const count = k orelse return error.NoFirstRow;
            const lp = try ensure(self);
            if (l.seq.logits.len != prompt.vocabulary * 2) return error.LogprobsUnsupported;
            @memcpy(lp.row.slice(u8)[0..l.seq.logits.len], l.seq.logits);
            lp.picks.slice(u32)[0] = l.first_pick;
            try lp.draws.logprobRows(self.stream, try lp.row.device(), prompt.vocabulary, try lp.picks.device(), count, false, try lp.words.device(), 1);
            try self.stream.synchronize();
            const row = LogRow.fromWords(lp.words.slice(u32)[0..row_words], l.first_pick, count);
            l.first = row;
            return row;
        }

        /// The same table with `first_row` and `prompt_rows` dropped: DFlash2 does not offer logprobs.
        pub fn withoutFirstRow(t: be.Backend.VTable) be.Backend.VTable {
            var out = t;
            out.first_row = null;
            out.prompt_rows = false;
            return out;
        }

        /// Whether any window asked for rows and the hook for them; a penalized asker is served, not refused.
        pub fn hookFor(self: *Cuda, out: []const be.Verified) !?verify.LogprobLaunch {
            for (out) |o| if (o.rows.len > 0) return hook(self);
            return null;
        }

        /// Copy one window's rows into a per-slot scratch buffer before `penalize` lowers them; returns its address.
        pub fn keepRaw(ctx: *anyopaque, src: u64, rows: usize, slot: usize) !u64 {
            const self: *Cuda = @ptrCast(@alignCast(ctx));
            const lp = try ensure(self);
            const width = lp.rows * prompt.vocabulary * 2;
            if (lp.raw == null) lp.raw = try cuda.DeviceBuffer.alloc(self.engine.driver, windows * width);
            const at = slot * width;
            try self.stream.d.check(self.stream.d.api.cuMemcpyDtoDAsync_v2(lp.raw.?.ptr + at, src, rows * prompt.vocabulary * 2, self.stream.handle), "cuMemcpyDtoDAsync");
            return lp.raw.?.ptr + at;
        }

        /// A plain round's rows and samples for one batch: launches when asked, then the read-back.
        pub fn plainBatch(self: *Cuda, wins: []const be.Window, out: []be.Verified, seqs: []const *prompt.Seq, at_window: []const usize, at: usize, n: usize, asked: bool) !void {
            for (0..n) |i| {
                const wi = at_window[at + i];
                out[wi].sampled[0] = try self.tokenAt(seqs[at + i], wins[wi].stream, wins[wi].positions[0], wins[wi].masks, wins[wi]);
                if (asked and out[wi].rows.len > 0) try launch(self, self.logits.ptr + i * prompt.vocabulary * 2, &.{out[wi].sampled[0]}, wins[wi].stream.logprobs.?, wi);
            }
        }

        /// Each window's rows once the verify's stream has settled; the words wait in its slot until then.
        pub fn readBack(self: *Cuda, wins: []const be.Window, out: []be.Verified) !void {
            const lp = self.lp orelse return error.LogprobsUnsupported;
            try self.stream.synchronize();
            for (wins, out, 0..) |w, *o, wi| {
                if (o.rows.len == 0) continue;
                readRowsTop(o, lp.words.slice(u32)[wi * lp.rows * row_words ..][0 .. lp.rows * row_words], w.stream.logprobs.?);
            }
        }

        test {
            _ = @import("cuda_lanes_logprobs_test.zig").NS(S, Cuda);
        }
    };
}
