//! Nemotron CUDA streams own their sequences and share window rounds.
const std = @import("std");
const vision = @import("cuda_vision.zig");
const cuda = @import("cuda");
const lanes = @import("lanes");
const core = @import("core");
const engine = @import("cuda_engine.zig");
const Engine = engine.Engine;
const reuse = @import("cuda_reuse.zig");
const mtp = @import("cuda_mtp.zig");
const sampler = @import("cuda_sampler.zig");
const Head = mtp.Head;
const state = @import("cuda_state.zig");
const prompt_rows = @import("cuda_prompt_rows.zig");
const config = @import("config.zig");
const seq_graphs = @import("cuda_seq_graphs.zig");
const costs = @import("cuda_costs.zig");
const lesson_route = @import("living").lesson_route;
const Pages = @import("cuda_pages.zig").Pages;
const fill = @import("cuda_lanes_fill.zig");
const be = lanes.backend;
const LogRow = lanes.LogprobRow;
const row_words = lanes.logprob.words;
/// Host-mapped words for every row a shared window holds (the switch's streams), then the first token's row.
pub fn rowSlots(c: config.Config) usize {
    return @import("cuda_wide.zig").streams(c) * state.max_rows + 1;
}
/// First tokens a handle names (the prompt's draw is on the host once prefill returns).
const ring = 1024;
/// A stream's sequence (`own`: the engine's, the graphs' buffers; `paged`: the pool's) and its first logprob row.
const Lane = struct { seq: *state.Seq, own: bool = false, paged: bool = false, pending_rows: ?usize = null, first: ?LogRow = null, stats: seq_graphs.Stats = .{}, keep: usize = 0, taps: Taps = .{} };
/// A recorded stream's rows: its prompt's on the host until its first verify, then where its last verify started.
const Taps = struct { prompt: std.ArrayList(u8) = .empty, from: usize = 0, verified: ?u64 = null };

pub const Cuda = struct {
    gpa: std.mem.Allocator,
    e: *Engine,
    head: ?*Head,
    lanes: std.AutoHashMapUnmanaged(*const lanes.Stream, Lane) = .empty,
    own_free: bool = true, // no stream holds the engine's own sequence
    fills: fill.Fills = .empty, // prompt passes a chunk a call (prefill_step), between their chunks
    pages: ?*Pages = null, // the other streams' sequences and KV pages, made at load (null: a window each, at prefill)
    paged_only: bool = false, // TF_KV_PAGES=all: every stream on pages, the engine's own sequence left idle (checks)
    drawn: [ring]u32 = undefined,
    next: u64 = 0,
    pinned: cuda.HostBuffer, // each window's held drafts read back (state.max_rows words a stream)
    rows_out: cuda.HostBuffer, // logprob rows the kernel writes straight to the host (rowSlots of row_words)
    rows_dev: u64,
    prompt_out: cuda.HostBuffer, // a prompt pass's rows (batch_rows of row_words), then its picks; apart from pending window rows
    prompt_dev: u64,
    prompt_logits: ?cuda.DeviceBuffer = null, // batch_rows rows of logits for prompt_logprobs, made at first use
    costs: [state.max_rows]lanes.config.Cost = undefined,
    cost_count: usize = 0,
    mtp_ms: f64 = 0,
    measured: ?costs.Measured = null, // a lone stream's depth rules price its rounds by these
    mtp_drafts: ?u32 = null,
    mtp_confidence: ?f64 = null,
    bits: ?cuda.HostBuffer = null, // structured output's row bits, device-mapped (rowSlots rows), made at first use
    bits_dev: u64 = 0,
    tapped: ?cuda.HostBuffer = null, // a recorder's rows on their way to the host (state.pass_rows of them)
    usage_enabled: bool = false,
    usage_reads: std.AutoHashMapUnmanaged(*const lanes.Stream, @import("cuda_usage.zig").Read) = .empty,
    test_step: if (@import("builtin").is_test) ?@import("cuda_usage.zig").StepHook else void = if (@import("builtin").is_test) null else {},
    copy_drafts: bool = false, // the global draft switch also controls lane-core copy proposals
    pub fn init(gpa: std.mem.Allocator, e: *Engine, head: ?*Head) !Cuda {
        const slots = rowSlots(e.c);
        var pinned = try cuda.HostBuffer.alloc(e.ctx.d, @import("cuda_wide.zig").streams(e.c) * state.max_rows * 4);
        errdefer pinned.free();
        var rows_out = try cuda.HostBuffer.allocMapped(e.ctx.d, slots * row_words * 4);
        errdefer rows_out.free();
        var prompt_out = try cuda.HostBuffer.allocMapped(e.ctx.d, prompt_rows.batch_rows * (row_words + 1) * 4);
        errdefer prompt_out.free();
        return .{ .gpa = gpa, .e = e, .head = head, .pinned = pinned, .rows_out = rows_out, .rows_dev = try rows_out.device(), .prompt_out = prompt_out, .prompt_dev = try prompt_out.device() };
    }
    pub fn deinit(self: *Cuda) void {
        var it = self.lanes.valueIterator();
        while (it.next()) |l| if (l.paged) {
            _ = self.pages.?.close(l.seq);
        } else if (!l.own) self.e.freeSeq(l.seq);
        self.lanes.deinit(self.gpa);
        self.fills.deinit(self.gpa); // passes left between their chunks
        @import("cuda_usage.zig").deinit(self);
        self.pinned.free();
        self.rows_out.free();
        if (self.bits) |*b| b.free();
        if (self.prompt_logits) |*b| b.free();
        if (self.tapped) |*b| b.free();
        self.prompt_out.free();
    }
    pub fn backend(self: *Cuda) be.Backend {
        return .{
            .ptr = self,
            .vtable = &.{
                .prefill = @import("cuda_usage.zig").prefill,
                .prefill_step = @import("cuda_usage.zig").prefillStep,
                .cancel_prefill = fill.keepCancelled,
                .first = firstFn,
                .queue = queueFn,
                .read = readFn,
                .verify = verifyFn,
                .keep = keepFn,
                .draft = draftFn,
                .release = releaseFn,
                .first_row = firstRowFn,
                .first_masked = firstMaskedFn,
                .held = heldFn,
                .probabilities = probabilitiesFn,
                .prepare_features = prepareFeaturesFn,
                .features = featuresFn,
                .prompt_rows = true,
                .reports_fill = true, // each chunk's rows in fill_at: the host's accounting and Drafted's stepping read them
            },
        };
    }
    /// Structured output's bits for rows from `slot` (a forward's rows; a first token's: the last slot), device-read.
    pub fn putBits(self: *Cuda, slot: usize, masks: []const u32) !engine.Mask {
        const words = (self.e.c.vocab + 31) / 32;
        if (masks.len == 0) return .{};
        if (masks.len % words != 0 or slot * words + masks.len > rowSlots(self.e.c) * words) return error.InvalidGrammarMasks;
        if (self.bits == null) {
            self.bits = try cuda.HostBuffer.allocMapped(self.e.ctx.d, rowSlots(self.e.c) * words * 4);
            self.bits_dev = try self.bits.?.device();
        }
        @memcpy(self.bits.?.slice(u32)[slot * words ..][0..masks.len], masks);
        return .{ .bits = self.bits_dev + slot * words * 4, .words = words };
    }
    /// The first token drawn again among `mask`'s allowed tokens (prefill drew it unmasked); a fresh handle to it.
    fn firstMaskedFn(ptr: *anyopaque, s: *lanes.Stream, position: u64, mask: []const u32) anyerror!u64 {
        const self = of(ptr);
        if (position != s.prompt_len) return error.PositionMismatch;
        const l = self.lanes.getPtr(s) orelse return error.UnknownStream;
        self.e.bind(l.seq);
        return self.take(try self.e.redrawFirst(position, try self.putBits(rowSlots(self.e.c) - 1, mask)));
    }

    /// The head's drafts in the stream's window rows after the pending one, once they land (Backend.held).
    fn heldFn(ptr: *anyopaque, s: *lanes.Stream, out: []u32) anyerror!void {
        const self = of(ptr);
        const l = self.lanes.getPtr(s) orelse return error.UnknownStream;
        if (out.len + 1 > state.windowRows(self.e.c)) return error.WindowTooWide;
        self.e.bind(l.seq);
        const held = self.pinned.slice(u32)[0..out.len];
        try self.e.ops().download(std.mem.sliceAsBytes(held), self.e.b.ids + 4);
        try self.e.waiter.synchronize(self.e.stream);
        @memcpy(out, held);
    }

    pub fn draftControls(self: *const Cuda) lanes.mtp_policy.Controls {
        return .{ .cap = self.mtp_drafts, .floor = self.mtp_confidence };
    }
    fn probabilitiesFn(ptr: *anyopaque, s: *lanes.Stream, out: []f64) anyerror!bool {
        return @import("cuda_mtp_policy.zig").probabilities(of(ptr), s, out);
    }
    /// The checkpoint's verify width, shared target forwards and this GPU's measured costs.
    pub fn facts(self: *const Cuda) lanes.Model {
        const drafting = self.head != null;
        const width = state.windowRows(self.e.c);
        return .{
            .exact_width = @intCast(width),
            .copy_drafts = self.copy_drafts,
            .root_copies = self.copy_drafts,
            .context_copies = self.copy_drafts,
            .copy_match = if (self.copy_drafts) 4 else 8,
            .gpu_tokens = false,
            .mtp = drafting,
            .allocate_shared_drafts = drafting,
            .limit_shared_drafts = drafting and self.mtp_confidence == null,
            .speculate = drafting,
            .speculate_early = false,
            .draft_prior = &config.draft_prior,
            .drafts = @intCast(self.draftControls().limit(width - 1)),
            .draft_confidence = self.mtp_confidence,
            .draft_probabilities = self.mtp_confidence != null,
            .draft_streams = drafting, // a shared round's heads draft in one batch (Head.chains)
            .window_costs = self.costs[0..self.cost_count],
            .mtp_step_ms = self.mtp_ms,
            .hidden_rows = true, // copy-only models retain the landed shared target forward
            .batch_rows = @intCast(state.sharedRows(self.e.c)), // 32 with TF_NEMOTRON_WIDE_ROUNDS; 17-32 priced linearly
            .learn_row_costs = self.e.c.wide_rounds, // 17-32 rows are unmeasured: learn their cost, not a fixed overhead
            .max_streams = @intCast(@import("cuda_wide.zig").streams(self.e.c)),
        };
    }

    /// costs.measure on the engine's own sequence: windows of every width it takes and each head's level, in ms.
    pub fn measure(self: *Cuda, io: std.Io, model_dir: []const u8) !void {
        const h = self.head orelse return;
        self.e.bind(&self.e.own);
        const m = try costs.measure(self.gpa, io, self.e, h, model_dir);
        const shared = m.full orelse m.subset; // a shared round's streams may draft on either head: priced as the dearer
        self.cost_count = 0;
        for (1..shared.rows + 1) |w| {
            self.costs[self.cost_count] = .{ .width = @intCast(w), .ms = shared.verify[w] };
            self.cost_count += 1;
        }
        self.mtp_ms = shared.level;
        self.measured = m;
    }

    /// A lone driver's hand-over: the head absorbs the last `kept` rows; the stream stands as a lane round leaves it.
    pub fn handOver(self: *Cuda, s: *lanes.Stream, kept: usize) !void {
        const l = self.lanes.getPtr(s) orelse return error.UnknownStream;
        l.pending_rows = null;
        l.keep = 0;
        if (self.head) |h| {
            try h.begin(kept);
            try h.launch(0, .subset); // an absorb reads no head
        }
        s.cache_len = self.e.pos;
        s.pending = s.context.items[s.context.items.len - 1];
    }

    /// The kept rows of a lane-core stream's last draft, its sequence bound for the lone driver; null if not settled.
    pub fn reclaim(self: *Cuda, s: *const lanes.Stream) !?usize {
        const l = self.lanes.getPtr(s) orelse return error.UnknownStream;
        if (l.pending_rows != null or l.keep == 0 or self.head == null) return null;
        self.e.bind(l.seq);
        return l.keep;
    }

    /// Bind the lane and commit its kept rows, accounting for shared-round drafting.
    fn bindLane(self: *Cuda, s: *const lanes.Stream, kept: ?usize) !*Lane {
        const l = self.lanes.getPtr(s) orelse return error.UnknownStream;
        self.e.bind(l.seq);
        if (l.pending_rows) |rows| try self.e.commit(kept orelse rows);
        l.pending_rows = null;
        return l;
    }

    pub fn take(self: *Cuda, token: u32) u64 {
        const h = self.next;
        self.drawn[h % ring] = token;
        self.next += 1;
        return h;
    }

    fn value(self: *const Cuda, feed: be.Feed) u32 {
        return switch (feed) {
            .handle => |h| self.drawn[h % ring],
            .value => |v| v,
        };
    }

    fn of(ptr: *anyopaque) *Cuda {
        return @ptrCast(@alignCast(ptr));
    }

    /// A cancel, or a background pass stepping aside for a foreground request, stops the prompt at its next chunk.
    pub fn cancelled(ptr: *anyopaque) bool {
        const s: *lanes.Stream = @ptrCast(@alignCast(ptr));
        return s.isCancelled() or s.yields();
    }

    /// The prompt pass stands at a keep: the lane host copies the GPU state there.
    pub fn keptAt(ctx: *anyopaque, at: u32) void {
        const s: *lanes.Stream = @ptrCast(@alignCast(ctx));
        if (s.reuse.hook) |k| k.at(k.ptr, s, at);
    }

    /// The stream's kept state on its bound sequence: where its prompt pass starts (0: none, or nothing restored).
    pub fn restoreKept(self: *Cuda, s: *lanes.Stream, len: usize) usize {
        const saved = s.reuse.saved orelse return 0;
        var target: reuse.Target = .{ .e = self.e, .head = self.head };
        if (s.reuse.at >= len) {
            s.reuse_failed = true;
            return 0;
        }
        reuse.restore(&target, null, saved) catch {
            s.reuse_failed = true;
            return 0;
        };
        s.cached = s.reuse.at;
        return s.reuse.at;
    }

    /// A new sequence for the stream, its sampling, then its prompt in chunks; the head absorbs every row but the last.
    fn prefillFn(ptr: *anyopaque, s: *lanes.Stream) anyerror!void {
        return fill.whole(of(ptr), s);
    }

    /// A stream's prompt rows as the engine reads them back, in prompt order.
    pub const PromptSink = struct {
        gpa: std.mem.Allocator,
        s: *lanes.Stream,

        pub fn take(ctx: *anyopaque, words: []const u32, picks: []const u32) anyerror!void {
            const p: *PromptSink = @ptrCast(@alignCast(ctx));
            for (picks, 0..) |pick, i| try p.s.prompt_rows.append(p.gpa, LogRow.fromWords(words[i * row_words ..][0..row_words], pick, p.s.prompt_logprobs.?));
        }
    };

    pub fn servedPrefill(e: anytype, head: ?*Head, s: *lanes.Stream, from: usize, keep: ?engine.Keep) !u32 {
        const ids = s.prompt();
        const first = e.prefillFrom(ids, from, null, head, .{ .ptr = s, .check = cancelled, .yields = s.yield_check != null }, keep, lanes.cutPoints(s)) catch |err| {
            if (err == error.Cancelled) s.keepInterruptedPrefill(@intCast(e.pos));
            return err;
        };
        if (e.last_chunk == from) lanes.prefill_widths.completed(e.gpa, s, ids.len - from);
        return first;
    }

    /// A prompt chunk's rows copied to the stream's host rows, a staging buffer at a time.
    pub const TapSink = struct {
        self: *Cuda,
        taps: *Taps,

        pub fn take(ctx: *anyopaque, hidden: u64, row: usize, rows: usize) anyerror!void {
            const p: *TapSink = @ptrCast(@alignCast(ctx));
            const e = p.self.e;
            const d = e.c.hidden * 2;
            if (row != p.taps.from + p.taps.prompt.items.len / d) return error.TapRowsOutOfOrder;
            const stage = p.self.tapped.?.slice(u8);
            var done: usize = 0;
            while (done < rows) {
                const n = @min(rows - done, stage.len / d);
                try e.ops().download(stage[0 .. n * d], hidden + done * d);
                try e.waiter.synchronize(e.stream);
                try p.taps.prompt.appendSlice(p.self.gpa, stage[0 .. n * d]);
                done += n;
            }
        }
    };

    /// Recording asks the final norm's rows here; the drafter's taps, ring already armed, verify and return.
    fn prepareFeaturesFn(ptr: *anyopaque, taps: []const u32) anyerror!void {
        const self = of(ptr);
        if (self.e.n_draft_taps > 0) {
            // a count set without its ring is a partial open: serving it hands out a stale or null ring
            if (self.e.tap_ring == 0) return error.TapsNotArmed;
            if (taps.len != self.e.n_draft_taps) return error.UnsupportedTaps;
            for (taps, self.e.draft_taps[0..taps.len]) |t, armed| if (t != armed) return error.UnsupportedTaps;
            return;
        }
        if (taps.len != 1 or taps[0] != engine.finalTap(self.e.c)) return error.UnsupportedTaps;
        if (self.tapped == null) self.tapped = try cuda.HostBuffer.alloc(self.e.ctx.d, state.pass_rows * self.e.c.hidden * 2);
    }

    /// The prompt's rows until the first verify, then the last verify's; the drafter's taps read the engine's ring.
    fn featuresFn(ptr: *anyopaque, s: *lanes.Stream, taps: []const u32, start: u64, count: u32) anyerror!be.Features {
        const self = of(ptr);
        if (self.e.n_draft_taps > 0) {
            if (self.e.tap_ring == 0) return error.TapsNotArmed;
            if (taps.len != self.e.n_draft_taps) return error.TapsMismatch;
            for (taps, self.e.draft_taps[0..taps.len]) |t, armed| if (t != armed) return error.TapsMismatch;
            // Ring view wraps at (start + i) % tap_rows, so a span wider than tap_rows aliases slots; refuse it.
            if (count > self.e.tap_rows) return error.RowsNotHeld;
            const own = if (self.e.tap_rings) (self.lanes.getPtr(s) orelse return error.UnknownStream).seq.taps orelse return error.TapsNotArmed else null;
            return .{ .buffer = if (own) |r| r.ptr else self.e.tap_ring, .offset = start, .rows = count, .row_bytes = @intCast(self.e.n_draft_taps * self.e.c.hidden * 2), .space = .device, .dtype = .bf16 };
        }
        if (self.tapped == null or taps.len != 1 or taps[0] != engine.finalTap(self.e.c)) return error.UnsupportedTaps;
        const l = self.lanes.getPtr(s) orelse return error.UnknownStream;
        const d = self.e.c.hidden * 2;
        const t = &l.taps;
        if (t.verified == null) {
            if (start < t.from or start + count > t.from + t.prompt.items.len / d) return error.RowsNotHeld;
            return .{ .buffer = @intFromPtr(t.prompt.items.ptr), .offset = (start - t.from) * d, .rows = count, .row_bytes = @intCast(d), .space = .host, .dtype = .bf16 };
        }
        if (start != t.verified.? or count > state.windowRows(self.e.c)) return error.RowsNotHeld;
        self.e.bind(l.seq);
        const host = self.tapped.?.slice(u8)[0 .. count * d];
        try self.e.ops().download(host, self.e.b.hidden);
        try self.e.waiter.synchronize(self.e.stream);
        return .{ .buffer = @intFromPtr(host.ptr), .rows = count, .row_bytes = @intCast(d), .space = .host, .dtype = .bf16 };
    }

    fn firstRowFn(ptr: *anyopaque, s: *lanes.Stream) anyerror!LogRow {
        const l = of(ptr).lanes.getPtr(s) orelse return error.UnknownStream;
        return l.first orelse error.NoFirstRow;
    }

    fn firstFn(ptr: *anyopaque, s: *lanes.Stream, position: u64) anyerror!u64 {
        const self = of(ptr);
        if (position != s.prompt_len) return error.PositionMismatch;
        return self.next - 1;
    }

    fn queueFn(ptr: *anyopaque, s: *lanes.Stream, feed: be.Feed, position: u64) anyerror!u64 {
        _ = ptr;
        _ = s;
        _ = feed;
        _ = position;
        return error.NotPipelined;
    }

    fn readFn(ptr: *anyopaque, handle: u64) anyerror!u32 {
        const self = of(ptr);
        if (handle >= self.next or self.next - handle > ring) return error.NoSuchToken;
        return self.drawn[handle % ring];
    }

    /// A stream window contains its pending token and position-keyed device or host drafts.
    fn verifyFn(ptr: *anyopaque, windows: []const be.Window, out: []be.Verified) anyerror!void {
        const self = of(ptr);
        if (windows.len > 1) return self.verifyShared(windows, out);
        const w = windows[0];
        if (w.parents != null) return error.TreesNotBuilt;
        const l = try self.bindLane(w.stream, null);
        const e = self.e;
        verified(self.gpa, l, e.pos);
        const rows = w.rows();
        if (rows > state.windowRows(e.c)) return error.WindowTooWide;
        for (w.positions, 0..) |p, r| if (p != e.pos + 1 + r) return error.PositionMismatch;
        var ids: [state.max_rows]u32 = undefined;
        ids[0] = w.pending;
        @memcpy(ids[1..][0..w.tokens.len], w.tokens);
        try e.verifyMasked(ids[0 .. 1 + w.tokens.len], rows, null, try self.putBits(0, w.masks));
        if (out[0].rows.len > 0) try e.ops().logprobRows(e.b.logits, e.c.vocab, e.b.sampled, w.stream.logprobs.?, false, self.rows_dev, rows);
        const held = self.pinned.slice(u32)[0 .. rows - 1];
        if (w.held > 0) try e.ops().download(std.mem.sliceAsBytes(held), e.b.ids + 4);
        try e.waiter.synchronize(e.stream);
        @memcpy(out[0].sampled, try e.tokens());
        @memcpy(out[0].drafts, if (w.held > 0) held else w.tokens);
        if (out[0].rows.len > 0) self.readRows(out[0], 0, w.stream.logprobs.?);
        l.pending_rows = rows;
    }

    /// A verify starts at the cache length `at`: a recorded stream's prompt rows are no longer held.
    fn verified(gpa: std.mem.Allocator, l: *Lane, at: u64) void {
        l.taps.prompt.clearAndFree(gpa);
        l.taps.verified = at;
    }

    /// A window's rows from the words its kernel wrote at slot `row0` (after the stream synchronized).
    fn readRows(self: *Cuda, o: be.Verified, row0: usize, k: u8) void {
        const words = self.rows_out.slice(u32);
        for (o.rows, o.sampled, row0..) |*r, pick, slot| r.* = LogRow.fromWords(words[slot * row_words ..][0..row_words], pick, k);
    }

    /// Several windows in one forward (Engine.verifyShared), each stream's rows on its own sequence.
    fn verifyShared(self: *Cuda, windows: []const be.Window, out: []be.Verified) !void {
        const e = self.e;
        if (windows.len > @import("cuda_wide.zig").streams(self.e.c)) return error.WindowTooWide; // 8 with the switch off
        var parts: [engine.max_streams]engine.Shared = undefined;
        var ids: [engine.max_streams][state.max_rows]u32 = undefined;
        var bits_row: usize = 0;
        for (windows, 0..) |w, k| {
            if (w.parents != null) return error.TreesNotBuilt;
            const l = try self.bindLane(w.stream, null);
            verified(self.gpa, l, e.pos);
            for (w.positions, 0..) |p, r| if (p != e.pos + 1 + r) return error.PositionMismatch;
            ids[k][0] = w.pending;
            @memcpy(ids[k][1..][0..w.tokens.len], w.tokens);
            parts[k] = .{ .seq = l.seq, .ids = ids[k][0 .. 1 + w.tokens.len], .rows = w.rows(), .mask = try self.putBits(bits_row, w.masks) };
            bits_row += w.rows();
        }
        try e.verifyShared(parts[0..windows.len]);
        const held = self.pinned.slice(u32);
        var row0: usize = 0;
        for (windows, out, 0..) |w, o, k| {
            e.bind(parts[k].seq);
            if (w.held > 0) try e.ops().download(std.mem.sliceAsBytes(held[k * state.max_rows ..][0 .. w.rows() - 1]), e.b.ids + 4);
            // the shared scratch holds every part's logits, part k's from its first row; its picks are its own
            if (o.rows.len > 0) try e.ops().logprobRows(e.b.logits + row0 * @as(u64, e.c.vocab) * 2, e.c.vocab, e.b.sampled, w.stream.logprobs.?, false, self.rows_dev + row0 * row_words * 4, w.rows());
            row0 += w.rows();
        }
        try e.waiter.synchronize(e.stream);
        row0 = 0;
        for (windows, out, 0..) |w, *o, k| {
            @memcpy(o.sampled, try e.sharedTokens(k, w.rows()));
            @memcpy(o.drafts, if (w.held > 0) held[k * state.max_rows ..][0 .. w.rows() - 1] else w.tokens);
            if (o.rows.len > 0) self.readRows(o.*, row0, w.stream.logprobs.?);
            row0 += w.rows();
            self.lanes.getPtr(w.stream).?.pending_rows = w.rows();
        }
    }

    /// Each window keeps its path's rows (a shared round's draft requests may have committed them already).
    fn keepFn(ptr: *anyopaque, windows: []const be.Window, paths: []const []const u32) anyerror!void {
        const self = of(ptr);
        for (windows, paths) |w, path| {
            if (path.len == 0) return error.EmptyPath;
            for (path, 0..) |r, i| if (r != i) return error.TreesNotBuilt;
            _ = try self.bindLane(w.stream, path.len);
        }
    }

    /// Absorb kept rows with their following tokens, then draft: several drafting streams batched (Head.chains).
    fn draftFn(ptr: *anyopaque, requests: []const be.DraftRequest) anyerror!void {
        const self = of(ptr);
        const h = self.head orelse return error.NoDraftHead;
        var drafting: usize = 0;
        for (requests) |r| drafting += @intFromBool(r.depth > 0);
        var parts: [engine.max_streams]mtp.Part = undefined;
        var batched: usize = 0;
        var rows: usize = 0;
        for (requests) |r| {
            const l = try self.bindLane(r.stream, if (r.rows) |path| path.len else null);
            if (r.position != self.e.pos + 1) return error.PositionMismatch;
            var first: [1]u32 = undefined;
            const follow = if (r.rows) |path| blk: {
                for (path, 0..) |row, i| if (row != i) return error.TreesNotBuilt;
                break :blk r.follow[0..path.len];
            } else blk: {
                first[0] = self.value(r.first orelse return error.NoFirstToken);
                break :blk first[0..];
            };
            const v = h.vocab(r.stream.context.items);
            if (drafting < 2 or r.depth == 0 or !@import("cuda_wide.zig").batches(self.e.c, batched, rows, follow.len)) {
                try h.chain(follow, r.depth, v);
                l.keep = h.keep;
                continue;
            }
            if (r.depth >= state.windowRows(self.e.c)) return error.BadDraftRequest;
            try h.stage(follow);
            parts[batched] = .{ .k_cache = h.k_cache, .v_cache = h.v_cache, .table = self.e.b.table, .probs = h.probs, .ids = self.e.b.ids, .hidden = self.e.b.hidden, .sampled = self.e.b.sampled, .rule = if (self.e.sampling != null) self.e.b.rule else null, .rule_host = if (self.e.sampling) |x| sampler.rule(x) else null, .pos = h.pos, .keep = follow.len, .depth = r.depth, .vocab = v };
            l.keep = follow.len; // as h.chain records h.keep: a reclaim begins this head again at these rows
            h.pos += follow.len;
            batched += 1;
            rows += follow.len;
        }
        if (batched > 0) try h.chains(parts[0..batched]);
    }

    fn releaseFn(ptr: *anyopaque, s: *lanes.Stream) void {
        of(ptr).release(s);
    }

    /// The stream's pass and lane gone once its GPU work has landed; again, nothing.
    pub fn release(self: *Cuda, s: *const lanes.Stream) void {
        fill.forget(self, s); // a pass released between its chunks
        @import("cuda_usage.zig").release(self, s);
        const kv = self.lanes.fetchRemove(s) orelse return;
        self.e.stream.synchronize() catch {};
        self.drop(kv.value);
    }

    pub fn drop(self: *Cuda, l: Lane) void {
        var taps = l.taps.prompt;
        taps.deinit(self.gpa);
        if (seq_graphs.logFromEnv()) {
            const d = self.e.stats.since(l.stats);
            const ms = @as(f64, @floatFromInt(d.capture_ns)) / 1e6;
            std.log.info("graphs while a request on {s} sequence ran: {d} captures in {d:.1} ms, {d} replays of graphs it captured for itself, {d} eager windows", .{ if (l.own) "the own" else "another", d.captures, ms, d.replays, d.eager });
        }
        if (l.own) self.own_free = true else if (l.paged) {
            _ = self.pages.?.close(l.seq);
        } else self.e.freeSeq(l.seq);
    }

    /// The lane host's admission: the engine's own sequence is free, or the pool holds the request's pages now.
    pub fn fits(self: *const Cuda, prompt: usize, max_tokens: usize) bool {
        if (self.own_free and !self.paged_only) return true;
        const p = self.pages orelse return true;
        return p.fits(prompt, max_tokens);
    }
};

test "latent Bolt allows copy drafts and shared rounds without an MTP head" {
    var e: Engine = undefined;
    e.c.latent = 128;
    var c: Cuda = undefined;
    c.e = &e;
    c.head = null;
    c.copy_drafts = true;
    c.cost_count = 0;
    c.mtp_ms = 0;
    c.mtp_drafts = null;
    c.mtp_confidence = null;
    const f = c.facts();
    try std.testing.expectEqual(@as(u32, state.max_rows), f.exact_width);
    try std.testing.expect(f.hidden_rows);
    try std.testing.expect(f.max_streams > 1);
    try std.testing.expect(!f.mtp);
}

test "zero grant: Nemotron CUDA preserves later drafts through a long shared skip" {
    var e: Engine = undefined;
    e.c.latent = 0;
    var b: Cuda = undefined;
    b.e = &e;
    b.head = @ptrFromInt(16);
    b.copy_drafts = true;
    b.cost_count = 0;
    b.mtp_ms = 0;
    b.mtp_drafts = null;
    b.mtp_confidence = null;
    try lanes.shared_draft_check.check(b.facts(), false);
}

test "the drafter's ring view: bounded by the ring's rows, refused without its ring (BLOCKER 1, WARNING 3)" {
    var e: Engine = undefined;
    e.c.hidden = 128;
    e.n_draft_taps = 2;
    e.draft_taps = .{ 5, 7, 0, 0, 0, 0, 0, 0 };
    e.tap_rows = 64;
    e.tap_ring = 0x9A0000;
    e.tap_rings = false;
    var c: Cuda = undefined;
    c.e = &e;
    const taps = [_]u32{ 5, 7 };
    const f = try Cuda.featuresFn(@ptrCast(&c), undefined, &taps, 40, 64);
    try std.testing.expectEqual(@as(u64, 0x9A0000), f.buffer);
    try std.testing.expectError(error.RowsNotHeld, Cuda.featuresFn(@ptrCast(&c), undefined, &taps, 40, 65));
    e.tap_ring = 0; // a partial open: the count armed, the ring never did
    try std.testing.expectError(error.TapsNotArmed, Cuda.prepareFeaturesFn(@ptrCast(&c), &taps));
    try std.testing.expectError(error.TapsNotArmed, Cuda.featuresFn(@ptrCast(&c), undefined, &taps, 0, 4));
}
