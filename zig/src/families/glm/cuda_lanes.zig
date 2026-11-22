//! GLM-5.3-Flash's CUDA lane backend (as nemotron/cuda_lanes.zig): a slot per stream, shared verify, chunked prompts.
const std = @import("std");
const lanes = @import("lanes");
const engine = @import("cuda_engine.zig");
const follow = @import("cuda_follow.zig");
const fw = @import("cuda_forward.zig");
const dflash = @import("dflash.zig");
const draw = @import("dflash_draw.zig");
const sampler = @import("cuda_sampler.zig");
const prompt_lp = @import("cuda_prompt_logprobs.zig");
const share_mod = @import("cuda_share.zig");
const cuda = @import("cuda");
const be = lanes.backend;
/// First tokens a handle names.
const ring = 1024;
/// The widest verify window: the pending token and a copy (the lane core proposes them), as the decode buffers hold.
pub const max_rows = fw.window_rows;
const max_held = dflash.BLOCK - 1; // a DFlash2 block's drafts (the MTP head's chains stop at max_drafts)
const shared_head_drafts = 3; // an MTP chain's most drafts in a shared round, whose chains step stream by stream
const copy_policy = @import("cuda_copy_policy.zig");
const lane_costs = @import("cuda_lane_costs.zig");
/// A stream's place in the backend: its sequence's slot, the rows its last verify left uncommitted, its held drafts.
const Lane = struct {
    slot: u32,
    pending_rows: ?usize = null,
    held: [@max(max_held, engine.max_drafts)]u32 = undefined,
    chances: [@max(max_held, engine.max_drafts)]f64 = undefined, // each held draft's chance: DFlash2's selector's, or the MTP head's (--mtp-confidence)
    held_n: usize = 0,
    first: ?u64 = null,
    fill: ?usize = null, // a prompt pass going a chunk at a time: where its next chunk starts
    marks: []const u32 = &.{}, // TF_KV_SHARE: where the shared prompt store keeps this stream's pass (owned)
};
pub const Lanes = struct {
    x: follow.Leader,
    whole: bool = false, // prompt passes run whole (TF_GLM_PROMPT_STEPS=0): no other stream's round between chunks
    alone: bool = false, // each window in its own forward (TF_GLM_SHARED=0)
    mtp_confidence: ?f64 = null, // --mtp-confidence: the MTP head's chains stop where their chance falls under it
    copy_confidence: bool = false, // copy mode keeps head confidence in probabilities so target copies stay priced
    costs: ?lane_costs.Table = null, // Target window and drafter prices, timed at load (cuda_lane_costs)
    shared: u64 = 0, // forwards that held several streams' windows (checks read it)
    lanes: std.AutoHashMapUnmanaged(*const lanes.Stream, Lane) = .empty,
    drawn: [ring]u32 = undefined,
    next: u64 = 0,
    bits: ?cuda.HostBuffer = null, // structured output's grammar words (shared_rows rows), device-read, at first use
    bits_dev: u64 = 0,

    pub fn deinit(self: *Lanes) void {
        if (self.bits) |*b| b.free();
        var it = self.lanes.valueIterator();
        while (it.next()) |l| self.x.e.gpa.free(l.marks);
        self.lanes.deinit(self.x.e.gpa);
    }

    /// A window's grammar rows (rows of the vocabulary's words) at row `row` of the bits, device-read; 0 for none.
    pub fn putBits(self: *Lanes, row: usize, rows: usize, masks: []const u32) !u64 {
        if (masks.len == 0) return 0;
        const words = (self.x.e.c.vocab + 31) / 32;
        if (masks.len != rows * words or row + rows > engine.shared_rows) return error.InvalidGrammarMasks;
        if (self.bits == null) {
            var buf = try cuda.HostBuffer.allocMapped(self.x.e.d, engine.shared_rows * words * 4);
            errdefer buf.free();
            self.bits_dev = try buf.device();
            self.bits = buf;
        }
        @memcpy(self.bits.?.slice(u32)[row * words ..][0..masks.len], masks);
        return self.bits_dev + row * words * 4;
    }

    pub fn backend(self: *Lanes) be.Backend {
        return .{ .ptr = self, .vtable = if (self.whole) &whole_vt else &steps_vt };
    }

    const whole_vt: be.Backend.VTable = .{
        .prefill = prefillFn,
        .prefill_many = prefillManyFn,
        .first = firstFn,
        .queue = queueFn,
        .read = readFn,
        .verify = verifyFn,
        .keep = keepFn,
        .draft = draftFn,
        .probabilities = chancesFn,
        .tree = copy_policy.held,
        .release = releaseFn,
        .first_masked = firstMaskedFn,
        .held = heldFn,
        .prompt_rows = true,
    };
    const steps_vt: be.Backend.VTable = vt: {
        var v = whole_vt;
        v.prefill_step = prefillStepFn;
        v.cancel_prefill = cancelPrefillFn;
        v.prefill_many = null;
        v.many_rows = 0;
        break :vt v;
    };

    /// Round loop facts: copies up to max_rows, head chains to max_drafts, shared windows unless TF_GLM_SHARED=0.
    pub fn facts(self: *const Lanes) lanes.Model {
        const block = self.x.e.drafter != null;
        const priced = block and self.x.e.m.priced_windows;
        const drafting = self.x.e.mtp;
        const costs = if (block and !priced) null else if (self.costs) |*c| c else null;
        const sharing = drafting and !self.alone;
        return .{
            .priced_windows = priced,
            .fixed_draft_block = priced,
            .plain_guard = priced,
            .lone_cost_tile = if (priced) 16 else 0,
            .allocate_shared_drafts = drafting and !block, // cut chances would price a block's stream at none
            .exact_width = if (drafting) max_rows else 1,
            .first_copy_rows = 4, // a first copy starts narrow; it grows as its tokens land
            .mtp = drafting,
            .speculate = drafting,
            .speculate_early = false,
            .drafts = if (block) max_held else engine.max_drafts,
            .draft_streams = block, // one block pass drafts every stream of the round
            .mtp_step_ms = if (costs) |c| c.step_ms else if (block) 1.6 / @as(f64, max_held) else 0, // a block's seven drafts share one pass
            .shared_step_ms = if (costs == null) null else 0,
            .draft_probabilities = block or self.mtp_confidence != null, // chances size each window (DFlash2's by the costs)
            .draft_confidence = if (block) null else self.mtp_confidence,
            .window_costs = if (costs) |c| &c.window else if (block) &copy_policy.window_costs else &.{},
            .shared_costs = if (block) &copy_policy.shared_costs else &.{}, // DFlash2's shared rounds keep main's prices
            .window_costs_lone = costs != null, // timed windows are one stream's: shared rounds keep the rule they had
            .shared_drafts = if (block) 0 else shared_head_drafts,
            .floor_rates = !block, // a chain's step costs a forward: --mtp-confidence cuts the rates' depth, not max_drafts
            .hidden_rows = sharing,
            .batch_rows = if (sharing) engine.shared_rows else 0,
            .max_streams = if (sharing) engine.max_shared else 1,
        };
    }

    /// Root/context copies use the same verify/keep path and shared cost allocator as every target window.
    pub fn factsWithCopies(self: *Lanes, enabled: bool) lanes.Model {
        self.copy_confidence = enabled and self.x.e.mtp;
        return copy_policy.apply(self.facts(), enabled, (self.x.e.drafter == null or self.x.e.m.priced_windows) and self.costs != null);
    }

    fn of(ptr: *anyopaque) *Lanes {
        return @ptrCast(@alignCast(ptr));
    }

    fn take(self: *Lanes, token: u32) u64 {
        const h = self.next;
        self.drawn[h % ring] = token;
        self.next += 1;
        return h;
    }

    fn value(self: *const Lanes, feed: be.Feed) u32 {
        return switch (feed) {
            .handle => |h| self.drawn[h % ring],
            .value => |v| v,
        };
    }

    /// The lowest slot no stream holds.
    fn freeSlot(self: *const Lanes) u32 {
        var slot: u32 = 0;
        while (true) : (slot += 1) {
            var it = self.lanes.valueIterator();
            const taken = while (it.next()) |l| {
                if (l.slot == slot) break true;
            } else false;
            if (!taken) return slot;
        }
    }

    pub fn claim(self: *Lanes, s: *const lanes.Stream) !*Lane {
        return self.claimUsing(s, freeSlot);
    }

    pub fn claimUsing(self: *Lanes, s: *const lanes.Stream, comptime choose: anytype) !*Lane {
        if (self.lanes.getPtr(s)) |existing| return existing;
        const slot = choose(self);
        const gop = try self.lanes.getOrPut(self.x.e.gpa, s);
        gop.value_ptr.* = .{ .slot = slot };
        return gop.value_ptr;
    }

    /// The stream's sequence bound, its last verify committed (`kept` rows, else all of them).
    fn bind(self: *Lanes, s: *const lanes.Stream, kept: ?usize) !*Lane {
        const l = self.lanes.getPtr(s) orelse return error.UnknownStream;
        try self.x.bind(l.slot);
        if (l.pending_rows) |rows| try self.x.keep(kept orelse rows);
        l.pending_rows = null;
        return l;
    }

    fn cancelled(ptr: ?*anyopaque) bool {
        return @as(*lanes.Stream, @ptrCast(@alignCast(ptr.?))).isCancelled();
    }

    // -- the vtable ---------------------------------------------------------------------------------------------

    fn prefillFn(ptr: *anyopaque, s: *lanes.Stream) anyerror!void {
        const self = of(ptr);
        const from = try self.opening(s);
        try self.images(s, from);
        var sink: Sink = .{ .gpa = self.x.e.gpa, .s = s };
        try sink.prepare();
        self.x.e.prompt_logprobs = sink.want();
        defer self.x.e.prompt_logprobs = null;
        var keeps: share_mod.Keeps = undefined;
        const first = try self.x.prefill(s.prompt(), from, .{ .ptr = s, .check = cancelled }, self.marksOf(s, &keeps));
        self.lanes.getPtr(s).?.first = self.take(first);
    }

    fn prefillManyFn(ptr: *anyopaque, ss: []const *lanes.Stream) anyerror!bool {
        const self = of(ptr);
        if (!self.x.e.m.tiled or ss.len > engine.max_together or share_mod.of(self.x.e) != null) return false; // the store keeps a pass alone
        for (ss) |s| if (!canBatch(s)) return false;
        var opened: usize = 0;
        errdefer for (ss[0..opened]) |s| releaseFn(ptr, s);
        var parts: [engine.max_together]engine.Prompt = undefined;
        var firsts: [engine.max_together]u32 = undefined;
        var lo: usize = 0;
        var rows: usize = 0;
        for (ss, 0..) |s, i| {
            if (rows + s.prompt_len > engine.prompt_rows) { // this pass is full: run it, the next starts here
                try self.many(ss[lo..i], parts[lo..i], firsts[lo..i]);
                lo = i;
                rows = 0;
            }
            if (try self.opening(s) != null) return error.BadPrompts; // no kept state (checked above)
            opened += 1;
            parts[i] = .{ .slot = self.lanes.getPtr(s).?.slot, .ids = s.prompt() };
            rows += s.prompt_len;
        }
        try self.many(ss[lo..], parts[lo..ss.len], firsts[lo..ss.len]);
        return true;
    }

    pub fn many(self: anytype, ss: []const *lanes.Stream, parts: []const engine.Prompt, firsts: []u32) !void {
        try self.x.prefillMany(parts, firsts);
        for (ss) |s| lanes.prefill_widths.completed(self.x.e.gpa, s, s.prompt_len);
        for (ss, firsts) |s, t| self.lanes.getPtr(s).?.first = self.take(t);
    }

    /// One chunk of the stream's prompt pass (other rounds run between); true once the first token is drawn.
    fn prefillStepFn(ptr: *anyopaque, s: *lanes.Stream, cap: u32) anyerror!bool {
        return prefillStep(of(ptr), s, cap);
    }
    pub fn prefillStep(self: anytype, s: *lanes.Stream, cap: u32) !bool {
        const going: ?usize = if (self.lanes.getPtr(s)) |l| l.fill else null;
        const from = if (going == null) try self.opening(s) else null;
        if (going == null) try self.images(s, from);
        const l = self.lanes.getPtr(s).?;
        if (going != null) try self.x.bind(l.slot);
        const at = going orelse if (from) |r| r.at else 0;
        errdefer l.fill = null;
        var sink: Sink = .{ .gpa = self.x.e.gpa, .s = s };
        try sink.prepare();
        self.x.e.prompt_logprobs = sink.want();
        defer self.x.e.prompt_logprobs = null;
        var keeps: share_mod.Keeps = undefined;
        const step = try self.x.chunkCapped(s.prompt(), at, !@import("cuda_prompt_solo.zig").othersDecode(&self.lanes, s), from, .{ .ptr = s, .check = cancelled }, self.marksOf(s, &keeps), cap); // the lane host's row cap
        if (step.first) |first| {
            lanes.prefill_widths.completed(self.x.e.gpa, s, step.rows);
            l.first = self.take(first);
            l.fill = null;
            return true;
        }
        l.fill = at + step.rows; // a cold cut, or full GLM-5.3's capped step's end on its chunk's grid (cuda_prompt_cuts)
        if (s.settle_step) { // its tail would land in the next decode round's time
            try self.x.e.stream.synchronize();
            lanes.prefill_widths.completed(self.x.e.gpa, s, step.rows);
        }
        return false;
    }

    fn cancelPrefillFn(ptr: *anyopaque, s: *lanes.Stream) !void {
        const self = of(ptr);
        const l = self.lanes.getPtr(s) orelse return;
        const at = l.fill orelse return;
        if (at <= s.cached) return;
        var keeps: share_mod.Keeps = undefined;
        const marks = self.marksOf(s, &keeps) orelse return;
        try self.x.bind(l.slot);
        _ = self.x.chunk(s.prompt(), at, false, null, .{ .ptr = null, .check = cancelNow }, marks) catch |err| {
            if (err == error.Cancelled) return;
            return err;
        };
        return error.CancellationIgnored;
    }

    fn cancelNow(_: ?*anyopaque) bool {
        return true;
    }

    /// A prompt pass begins: the stream's slot bound and its sequence fresh; where the pass resumes (a kept state).
    fn opening(self: *Lanes, s: *lanes.Stream) !?engine.Resume {
        const ids = s.prompt();
        if (ids.len + s.max_new + max_rows >= self.x.e.capacity) return error.PromptTooLong;
        const gpa = self.x.e.gpa;
        const share = self.cached(s);
        var owner: share_mod.Owner = .{};
        var adopt: std.ArrayList(u32) = .empty;
        defer adopt.deinit(gpa);
        // TF_KV_SHARE: the deepest kept state's pages, held for this call until the seat takes them
        const marks: []const u32 = if (share) (try share_mod.begin(self.x.e, s, &owner, &adopt)).marks else &.{};
        var held = true;
        errdefer if (held) gpa.free(marks);
        const pages = try self.seat(s, ids.len, s.max_new, adopt.items);
        errdefer {
            self.x.e.release(self.lanes.get(s).?.slot);
            _ = self.lanes.remove(s);
        }
        if (self.x.e.images) |v| v.clear(); // no earlier request's rows splice into this one
        try self.x.beginOn(s.sampling, pages, adopt.items.len);
        if (s.chunks.len > 0) try self.x.cuts(s.chunks); // TF_GLM_REQUEST_STARTS: every rank cuts the pass there too
        s.cached = 0;
        s.prompt_rows.clearRetainingCapacity();
        const l = self.lanes.getPtr(s).?;
        gpa.free(l.marks);
        l.marks = marks;
        held = false;
        if (share) {
            const k = owner.pending orelse return null;
            s.cached = k.at;
            return .{ .id = k.id, .at = k.at };
        }
        return if (s.prompt_logprobs != null) null else self.resumeFrom(s, ids.len); // prompt rows need every row
    }

    /// Whether the shared prompt store keeps this content-keyed pass, with no prompt logprob rows asked.
    fn cached(self: *const Lanes, s: *const lanes.Stream) bool {
        return share_mod.of(self.x.e) != null and share_mod.cacheable(s);
    }

    /// The stream's slot, its pages (the cache's `adopted` first, given back on a refusal), then its sequence.
    pub fn seat(self: *Lanes, s: *const lanes.Stream, prompt: usize, max_new: usize, adopted: []const u32) ![]const u32 {
        const l = self.claim(s) catch |err| {
            if (self.x.e.pages) |p| p.give(adopted);
            return err;
        };
        l.pending_rows = null;
        l.held_n = 0;
        l.fill = null;
        l.first = null;
        errdefer {
            if (self.x.e.pages) |p| p.close(l.slot);
            _ = self.lanes.remove(s);
        }
        const pages = try self.pagesFor(l.slot, prompt, max_new, adopted);
        try self.x.bind(l.slot);
        return pages;
    }

    /// A slot's pages for a prompt and its reply (none without a pool); LaneMemory: the pool lacks them now.
    fn pagesFor(self: *Lanes, slot: u32, prompt: usize, max_new: usize, adopted: []const u32) ![]const u32 {
        const p = self.x.e.pages orelse return &.{};
        if (!p.paged(slot)) { // every paged sequence is taken
            p.give(adopted);
            return error.LaneMemory;
        }
        p.close(slot); // a stream that opens again gives its earlier pages back first
        return p.openWith(slot, prompt, max_new, adopted);
    }

    /// The lane host's admission: with a pool, a paged sequence and the request's pages are free.
    pub fn fits(self: *const Lanes, prompt: usize, max_tokens: usize) bool {
        const p = self.x.e.pages orelse return true;
        return p.fits(prompt, max_tokens);
    }

    /// A prompt pass with images: rank 0's tower encodes those past `from`, then every rank holds their rows.
    fn images(self: *Lanes, s: *lanes.Stream, from: ?engine.Resume) !void {
        if (s.images.len == 0) return;
        const v = self.x.e.images orelse return error.NoVision;
        try self.x.encode(v, s.images, if (from) |r| r.at else 0);
    }
    const Sink = @import("cuda_prompt_sink.zig").Sink;

    fn marksOf(self: *Lanes, s: *lanes.Stream, keeps: *share_mod.Keeps) ?engine.Marks {
        if (self.cached(s)) {
            const l = self.lanes.getPtr(s) orelse return null;
            return share_mod.marks(self.x.e, l.slot, s, l.marks, keeps);
        }
        return if (s.reuse.hook == null) null else .{
            .at = s.reuse.marks,
            .ctx = s,
            .call = keptAt,
            .interrupted = keptInterrupted,
        };
    }

    /// The stream's kept state where its pass starts (null: none, not at a cold cut over the same chunks, or not held).
    pub fn resumeFrom(self: *Lanes, s: *lanes.Stream, len: usize) ?engine.Resume {
        const saved = s.reuse.saved orelse return null;
        const k: *const engine.Kept = @ptrCast(@alignCast(saved));
        if (k.at != s.reuse.at or k.at == 0 or k.at >= len or !engine.prompt_cuts.resumes(len, s.chunks, k.at, k.below) or !self.x.e.holds(k.id)) {
            s.reuse_failed = true;
            s.reuse_error = if (k.at == 0 or k.at >= len) error.SnapshotNotPrefix else if (k.at != s.reuse.at or !engine.prompt_cuts.resumes(len, s.chunks, k.at, k.below)) error.SnapshotOutOfStep else error.SnapshotStale;
            return null;
        }
        s.cached = k.at;
        return .{ .id = k.id, .at = k.at };
    }

    /// The prompt pass stands at a mark: the lane host keeps the state there (cuda_native's snap_save).
    fn keptAt(ctx: *anyopaque, at: u32) void {
        const s: *lanes.Stream = @ptrCast(@alignCast(ctx));
        if (s.reuse.hook) |k| k.at(k.ptr, s, at);
    }

    fn keptInterrupted(ctx: *anyopaque, at: u32) void {
        const s: *lanes.Stream = @ptrCast(@alignCast(ctx));
        s.keepInterruptedPrefill(at);
    }

    fn firstFn(ptr: *anyopaque, s: *lanes.Stream, position: u64) anyerror!u64 {
        const self = of(ptr);
        if (position != s.prompt_len) return error.PositionMismatch;
        const l = self.lanes.getPtr(s) orelse return error.UnknownStream;
        return l.first orelse error.NoFirstToken;
    }

    /// The first token drawn again among `mask`'s allowed tokens (prefill drew it unmasked); a fresh handle to it.
    fn firstMaskedFn(ptr: *anyopaque, s: *lanes.Stream, position: u64, mask: []const u32) anyerror!u64 {
        const self = of(ptr);
        if (position != s.prompt_len) return error.PositionMismatch;
        const l = self.lanes.getPtr(s) orelse return error.UnknownStream;
        const bits = try self.putBits(0, 1, mask);
        if (bits == 0) return error.InvalidGrammarMasks;
        try self.x.bind(l.slot);
        return self.take(try self.x.redraw(@intCast(position), bits));
    }

    /// The head's drafts for the stream's next window as the host holds them (draftFn), for a grammar to walk.
    fn heldFn(ptr: *anyopaque, s: *lanes.Stream, out: []u32) anyerror!void {
        const l = of(ptr).lanes.getPtr(s) orelse return error.UnknownStream;
        if (out.len > l.held_n) return error.NoHeldDrafts;
        @memcpy(out, l.held[0..out.len]);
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

    /// Each window in its own forward on its stream's sequence (the core sends one when no forward is shared).
    fn verifyFn(ptr: *anyopaque, windows: []const be.Window, out: []be.Verified) anyerror!void {
        const self = of(ptr);
        if (windows.len > 1) return self.verifyShared(windows, out);
        for (windows, out) |w, *o| {
            if (w.parents != null) return error.TreesNotBuilt;
            const l = try self.bind(w.stream, null);
            const rows = w.rows();
            if (rows > max_rows) return error.WindowTooWide;
            if (w.held > l.held_n) return error.NoHeldDrafts;
            const pos = self.x.e.pos();
            for (w.positions, 0..) |p, r| if (p != pos + 1 + r) return error.PositionMismatch;
            var ids: [max_rows]u32 = undefined;
            ids[0] = w.pending;
            const drafts = if (w.held > 0) l.held[0..w.held] else w.tokens;
            @memcpy(ids[1..][0..drafts.len], drafts);
            var sampled: [max_rows]u32 = undefined;
            const bits = try self.putBits(0, rows, w.masks); // before the step goes out: a refusal after it strands the ranks
            self.x.e.structured = bits != 0;
            defer self.x.e.structured = false;
            try self.x.verify(ids[0..rows], sampled[0..rows], bits);
            @memcpy(o.sampled[0..rows], sampled[0..rows]);
            @memcpy(o.drafts[0..drafts.len], drafts);
            l.pending_rows = rows;
        }
    }

    /// A round's windows in one forward (Engine.verifyShared), each stream's rows on its own sequence.
    fn verifyShared(self: *Lanes, windows: []const be.Window, out: []be.Verified) !void {
        if (windows.len > engine.max_shared) return error.WindowTooWide;
        var parts: [engine.max_shared]engine.Part = undefined;
        var ids: [engine.max_shared][max_rows]u32 = undefined;
        var sampled: [engine.max_shared][max_rows]u32 = undefined;
        var lane: [engine.max_shared]*Lane = undefined;
        var row: usize = 0; // the windows' rows so far: each one's grammar rows start there in the bits
        var structured = false;
        for (windows, 0..) |w, k| {
            if (w.parents != null) return error.TreesNotBuilt;
            const l = try self.bind(w.stream, null);
            const rows = w.rows();
            if (rows > max_rows) return error.WindowTooWide;
            if (w.held > l.held_n) return error.NoHeldDrafts;
            const pos = self.x.e.pos();
            for (w.positions, 0..) |p, r| if (p != pos + 1 + r) return error.PositionMismatch;
            ids[k][0] = w.pending;
            const drafts = if (w.held > 0) l.held[0..w.held] else w.tokens;
            @memcpy(ids[k][1..][0..drafts.len], drafts);
            const bits = try self.putBits(row, rows, w.masks);
            structured = structured or bits != 0;
            parts[k] = .{ .slot = l.slot, .ids = ids[k][0..rows], .out = sampled[k][0..rows], .bits = bits };
            lane[k] = l;
            row += rows;
        }
        self.x.e.structured = structured; // one window under a grammar: the whole step draws from whole rows
        defer self.x.e.structured = false;
        try self.x.verifyShared(parts[0..windows.len]);
        self.shared += 1;
        for (out[0..windows.len], parts[0..windows.len], lane[0..windows.len]) |*o, p, l| {
            const rows = p.ids.len;
            @memcpy(o.sampled[0..rows], p.out);
            @memcpy(o.drafts[0 .. rows - 1], p.ids[1..rows]);
            l.pending_rows = rows;
        }
    }

    fn keepFn(ptr: *anyopaque, windows: []const be.Window, paths: []const []const u32) anyerror!void {
        const self = of(ptr);
        for (windows, paths) |w, path| {
            if (path.len == 0) return error.EmptyPath;
            for (path, 0..) |r, i| if (r != i) return error.TreesNotBuilt;
            _ = try self.bind(w.stream, path.len);
        }
    }

    fn draftFn(ptr: *anyopaque, requests: []const be.DraftRequest) anyerror!void {
        const self = of(ptr);
        if (self.x.e.drafter != null) return self.draftBlock(requests);
        if (!self.x.e.mtp) return error.NoDraftHead;
        for (requests) |r| {
            const l = try self.bind(r.stream, if (r.rows) |rows| rows.len else null);
            if (r.position != self.x.e.pos() + 1) return error.PositionMismatch;
            if (r.lanes != null) return error.TreesNotBuilt;
            const depth = @min(r.depth, engine.max_drafts);
            const chances: ?[]f64 = if (self.mtp_confidence != null) l.chances[0..depth] else null;
            if (r.rows) |rows| {
                for (rows, 0..) |row, i| if (row != i) return error.TreesNotBuilt;
                try self.x.draft(false, r.follow[0..rows.len], depth, &l.held, chances);
            } else {
                const first = self.value(r.first orelse return error.NoFirstToken);
                try self.x.draft(true, &.{first}, depth, &l.held, chances);
            }
            l.held_n = depth;
        }
    }

    /// DFlash2: every request's kept rows committed, then one block round for them all (cuda_follow's block step).
    fn draftBlock(self: *Lanes, requests: []const be.DraftRequest) !void {
        if (requests.len > dflash.MAX_S) return error.TooManyStreams;
        var reqs: [dflash.MAX_S]dflash.Req = undefined;
        var held: [dflash.MAX_S]*Lane = undefined;
        for (requests, 0..) |r, i| {
            const l = try self.bind(r.stream, if (r.rows) |rows| rows.len else null);
            if (r.position != self.x.e.pos() + 1) return error.PositionMismatch;
            if (r.lanes != null) return error.TreesNotBuilt;
            var n: usize = 0;
            const anchor = if (r.rows) |rows| a: {
                for (rows, 0..) |row, j| if (row != j) return error.TreesNotBuilt;
                n = rows.len;
                break :a r.follow[rows.len - 1];
            } else self.value(r.first orelse return error.NoFirstToken);
            reqs[i] = .{ .slot = l.slot, .pos = 0, .n = n, .anchor = anchor, .propose = r.depth > 0, .out = &l.held, .probs = &l.chances, .sampling = sampler.check(r.stream.sampling) };
            held[i] = l;
        }
        try self.x.block(reqs[0..requests.len]);
        var drafting: usize = 0; // the streams this pass drafts for (the block's S): the chain cut is chosen by their count
        for (requests) |r| drafting += @intFromBool(r.depth > 0);
        const cut = self.x.e.drafter.?.knobs.cutFor(drafting, try dflash.confidence());
        for (requests, held[0..requests.len]) |r, l| {
            l.held_n = @min(r.depth, max_held);
            if (!self.x.e.m.priced_windows) draw.holdChain(l.chances[0..l.held_n], cut);
        }
    }

    /// Each held draft's chance, DFlash2's or the MTP head's under --mtp-confidence (else the per-depth rates stand).
    fn chancesFn(ptr: *anyopaque, s: *lanes.Stream, out: []f64) anyerror!bool {
        const self = of(ptr);
        if (self.x.e.drafter == null and self.mtp_confidence == null) return false;
        const l = self.lanes.getPtr(s) orelse return false;
        if (l.held_n == 0) return false;
        const n = @min(out.len, l.held_n);
        var chain: f64 = 1; // a draft lands only if every one before it does: the selector's chances chained
        for (out[0..n], l.chances[0..n]) |*c, p| {
            chain *= p;
            c.* = chain;
        }
        if (self.mtp_confidence != null and self.copy_confidence and self.x.e.drafter == null) copy_policy.confidence(self.mtp_confidence, out[0..n]);
        for (out[n..]) |*c| c.* = 0;
        return true;
    }

    /// The stream left the rounds: its sequence is freed, or its pages given back, on every rank (slot 0 stays).
    fn releaseFn(ptr: *anyopaque, s: *lanes.Stream) void {
        const self = of(ptr);
        const kv = self.lanes.fetchRemove(s) orelse return;
        self.x.e.gpa.free(kv.value.marks);
        self.x.release(kv.value.slot) catch |err| std.log.err("releasing slot {d}: {s}", .{ kv.value.slot, @errorName(err) });
        if (self.lanes.count() == 0) self.x.idle() catch |err| std.log.err("the other ranks' idle step: {s}", .{@errorName(err)});
    }
};

/// Eligibility for the maintained fresh-prompt batching path.
pub fn canBatch(s: anytype) bool {
    return s.prompt_logprobs == null and s.images.len == 0 and s.reuse.saved == null and s.prompt_len <= engine.prompt_rows and s.chunks.len == 0; // a batched pass keeps nothing at a request start
}
