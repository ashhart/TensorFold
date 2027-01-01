//! GLM-5.3-Flash's CUDA lane backend (as nemotron/cuda_lanes.zig): a slot per stream, shared verify, chunked prompts.
const std = @import("std");
const lanes = @import("lanes");
const engine = @import("cuda_engine.zig");
const follow = @import("cuda_follow.zig");
const fw = @import("cuda_forward.zig");
const dflash = @import("dflash.zig");
const sampler = @import("cuda_sampler.zig");
const chance = @import("cuda_mtp_chance.zig");
const prompt_lp = @import("cuda_prompt_logprobs.zig");
const share_mod = @import("cuda_share.zig");
const cuda = @import("cuda");
const repetition = @import("cuda_repetition.zig");
const be = lanes.backend;
/// First tokens a handle names.
const ring = 1024;
/// The widest verify window: the pending token and a copy (the lane core proposes them), as the decode buffers hold.
pub const max_rows = fw.window_rows;
const max_held = dflash.BLOCK - 1; // a DFlash2 block's drafts (the MTP head's chains stop at max_drafts)
const copy_policy = @import("cuda_copy_policy.zig");
const facts_mod = @import("cuda_lanes_facts.zig");
const prefill_stop = @import("cuda_prefill_stop.zig");
/// A refused request's words: the server answers with these rather than failing its pass on a rank.
pub const over_capacity_why = "this request's prompt, reply and verify window do not fit the engine's context window: lower the prompt or max_tokens";
pub const over_table_why = "this request's keys and values exceed the engine's KV page table or pool: lower the prompt or max_tokens";
const lane_costs = @import("cuda_lane_costs.zig");
/// A stream's place in the backend: its sequence's slot, the rows its last verify left uncommitted, its held drafts.
pub const Lane = struct {
    slot: u32,
    history: ?repetition.History = null,
    pending_rows: ?usize = null,
    draft_failed: bool = false, // a partially executed shared draft cannot be retried before release
    held: [@max(max_held, engine.max_drafts)]u32 = undefined,
    chances: [@max(max_held, engine.max_drafts)]f64 = undefined, // each held draft's chance: DFlash2's selector's, or the MTP head's (--mtp-confidence)
    calibration: chance.Calibration = .{},
    held_n: usize = 0,
    first: ?u64 = null,
    fill: ?usize = null, // a prompt pass going a chunk at a time: where its next chunk starts
    marks: []const u32 = &.{}, // TF_KV_SHARE: where the shared prompt store keeps this stream's pass (owned)
};
pub const Lanes = struct {
    x: follow.Leader,
    whole: bool = false, // prompt passes run whole (TF_GLM_PROMPT_STEPS=0): no other stream's round between chunks
    steps: ?*const be.Backend.VTable = null, // PROMPT_MANY / MULTI_FILL: stepped vtable batching prompt passes
    alone: bool = false, // each window in its own forward (TF_GLM_SHARED=0)
    mtp_confidence: ?f64 = null, // --mtp-confidence: the MTP head's chains stop where their chance falls under it
    copy_confidence: bool = false, // copy mode keeps head confidence in probabilities so target copies stay priced
    costs: ?lane_costs.Table = null, // Target window and drafter prices, timed at load (cuda_lane_costs)
    shared: u64 = 0, // forwards that held several streams' windows (checks read it)
    lanes: std.AutoHashMapUnmanaged(*const lanes.Stream, Lane) = .empty,
    drawn: [ring]u32 = undefined,
    next: u64 = 0,
    processor_stage: ?repetition.Stage = null,
    bits: ?cuda.HostBuffer = null, // structured output's grammar words (shared_rows rows), device-read, at first use
    bits_dev: u64 = 0,

    pub fn deinit(self: *Lanes) void {
        if (self.bits) |*b| b.free();
        var it = self.lanes.valueIterator();
        while (it.next()) |l| {
            self.x.e.gpa.free(l.marks);
            if (l.history) |*h| h.deinit(self.x.e.gpa);
        }
        if (self.processor_stage) |*s| s.deinit(self.x.e.gpa);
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
        return .{ .ptr = self, .vtable = if (self.whole) &whole_vt else self.steps orelse &steps_vt };
    }

    const whole_vt: be.Backend.VTable = .{
        .prefill = prefillFn,
        .prefill_many = prefillManyFn,
        .many_streams = engine.max_together, // its prompt pass holds this many; the core passes more in turns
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
    pub const steps_vt: be.Backend.VTable = vt: {
        var v = whole_vt;
        v.prefill_step = prefillStepFn;
        v.cancel_prefill = cancelPrefillFn;
        v.prefill_many = null;
        v.many_rows = 0;
        break :vt v;
    };

    /// Round loop facts: copies up to max_rows, head chains to max_drafts, shared windows unless TF_GLM_SHARED=0.
    pub fn facts(self: *const Lanes) lanes.Model {
        return facts_mod.of(self);
    }

    /// Root/context copies use the same verify/keep path and shared cost allocator as every target window.
    pub fn factsWithCopies(self: *Lanes, policy: copy_policy.Policy) lanes.Model {
        self.copy_confidence = policy.copies and self.x.e.mtp;
        return copy_policy.apply(self.facts(), policy, (self.x.e.drafter == null or self.x.e.m.priced_windows) and self.costs != null);
    }

    fn of(ptr: *anyopaque) *Lanes {
        return @ptrCast(@alignCast(ptr));
    }

    pub fn take(self: *Lanes, token: u32) u64 {
        const h = self.next;
        self.drawn[h % ring] = token;
        self.next += 1;
        return h;
    }

    pub fn value(self: *const Lanes, feed: be.Feed) u32 {
        return switch (feed) {
            .handle => |h| self.drawn[h % ring],
            .value => |v| v,
        };
    }

    pub fn resetProcessors(self: *Lanes) !*repetition.Stage {
        if (self.processor_stage == null) self.processor_stage = try repetition.Stage.init(self.x.e.c.vocab);
        self.processor_stage.?.reset();
        return &self.processor_stage.?;
    }

    pub fn addProcessor(self: *Lanes, s: *const lanes.Stream, first: u64, prefix: []const u32, ids: []const u32) !void {
        const l = self.lanes.getPtr(s) orelse return error.UnknownStream;
        const factor = s.penalties.repetition;
        if (factor != 1) {
            if (l.history == null) l.history = try repetition.History.init(self.x.e.gpa, self.x.e.c.vocab, s.prompt());
            _ = try l.history.?.sync(self.x.e.gpa, prefix);
        }
        try self.processor_stage.?.add(self.x.e.gpa, l.slot, first, factor, if (l.history) |*h| h else null, ids);
    }

    pub fn promptProcessor(self: *Lanes, s: *const lanes.Stream) !void {
        const stage = try self.resetProcessors();
        try self.addProcessor(s, s.prompt_len, s.prompt(), &.{});
        try self.x.processors(stage);
    }

    fn forget(self: *Lanes, s: *const lanes.Stream) void {
        var kv = self.lanes.fetchRemove(s) orelse return;
        if (kv.value.history) |*h| h.deinit(self.x.e.gpa);
        self.x.e.gpa.free(kv.value.marks);
    }

    fn slotTaken(self: *const Lanes, slot: u32) bool {
        var it = self.lanes.valueIterator();
        while (it.next()) |l| if (l.slot == slot) return true;
        return false;
    }

    /// The lowest slot no stream holds.
    fn freeSlot(self: *const Lanes) u32 {
        var slot: u32 = 0;
        while (self.slotTaken(slot)) : (slot += 1) {}
        return slot;
    }

    /// Resident slot of the stream's matched snapshot when still live and free; null otherwise.
    pub fn preferredSlot(self: *const Lanes, s: *const lanes.Stream) ?u32 {
        if (s.prompt_logprobs != null) return null;
        const saved = s.reuse.saved orelse return null;
        const k: *const engine.Kept = @ptrCast(@alignCast(saved));
        const len = s.prompt().len;
        if (k.at != s.reuse.at or k.at == 0 or k.at >= len or !engine.prompt_cuts.resumes(len, s.chunks, k.at, k.below)) return null;
        const snap = self.x.e.snaps.get(k.id) orelse return null;
        if (snap.len == 0) return null;
        const home = snap.home orelse return null;
        return if (!self.slotTaken(home)) home else null;
    }

    pub fn claim(self: *Lanes, s: *const lanes.Stream) !*Lane {
        return self.claimUsing(s, freeSlot);
    }

    pub fn claimAt(self: *Lanes, s: *const lanes.Stream, preferred: ?u32) !*Lane {
        if (self.lanes.getPtr(s)) |existing| return existing;
        const slot = if (preferred) |want| (if (!self.slotTaken(want)) want else self.freeSlot()) else self.freeSlot();
        const gop = try self.lanes.getOrPut(self.x.e.gpa, s);
        gop.value_ptr.* = .{ .slot = slot };
        return gop.value_ptr;
    }

    pub fn claimUsing(self: *Lanes, s: *const lanes.Stream, comptime choose: anytype) !*Lane {
        if (self.lanes.getPtr(s)) |existing| return existing;
        const slot = choose(self);
        const gop = try self.lanes.getOrPut(self.x.e.gpa, s);
        gop.value_ptr.* = .{ .slot = slot };
        return gop.value_ptr;
    }

    /// The stream's sequence bound, its last verify committed (`kept` rows, else all of them).
    pub fn bind(self: *Lanes, s: *const lanes.Stream, kept: ?usize) !*Lane {
        const l = self.lanes.getPtr(s) orelse return error.UnknownStream;
        if (l.draft_failed) return error.SharedDraftFailed;
        try self.x.bind(l.slot);
        if (l.pending_rows) |rows| try self.x.keep(kept orelse rows);
        l.pending_rows = null;
        return l;
    }

    fn cancelled(ptr: ?*anyopaque) bool {
        return prefill_stop.stop(@ptrCast(@alignCast(ptr.?)));
    }
    fn prefillFn(ptr: *anyopaque, s: *lanes.Stream) anyerror!void {
        return prefill(of(ptr), s);
    }
    pub fn prefill(self: anytype, s: *lanes.Stream) !void {
        try prefill_stop.beforeOpen(s);
        const from = try self.opening(s);
        try self.images(s, from);
        var sink: Sink = .{ .gpa = self.x.e.gpa, .s = s };
        try sink.prepare();
        self.x.e.prompt_logprobs = sink.want();
        defer self.x.e.prompt_logprobs = null;
        try self.promptProcessor(s);
        var keeps: share_mod.Keeps = undefined;
        const first = self.x.prefill(s.prompt(), from, .{ .ptr = s, .check = cancelled }, self.marksOf(s, &keeps)) catch |err| return prefill_stop.finishError(s, err);
        self.lanes.getPtr(s).?.first = self.take(first);
    }

    pub fn prefillManyFn(ptr: *anyopaque, ss: []const *lanes.Stream) anyerror!bool {
        const self = of(ptr);
        if (!self.x.e.m.tiled or self.x.e.c.kv_ranks or ss.len > engine.max_together or self.x.e.local.len > 0 or share_mod.of(self.x.e) != null) return false; // the store, local shares or an untiled rank keep a pass alone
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
        const stage = try self.resetProcessors();
        for (ss) |s| try self.addProcessor(s, s.prompt_len, s.prompt(), &.{});
        try self.x.processors(stage);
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
        if (going == null) try prefill_stop.beforeOpen(s);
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
        try self.promptProcessor(s);
        var keeps: share_mod.Keeps = undefined;
        const step = self.x.chunkCapped(s.prompt(), at, !@import("cuda_prompt_solo.zig").othersDecode(&self.lanes, s), from, .{ .ptr = s, .check = cancelled }, self.marksOf(s, &keeps), cap) catch |err| return prefill_stop.finishError(s, err); // the lane host's row cap
        if (step.first) |first| {
            lanes.prefill_widths.completed(self.x.e.gpa, s, step.rows);
            l.first = self.take(first);
            l.fill = null;
            return true;
        }
        l.fill = at + step.rows; // a cold cut, or full GLM-5.3's capped step's end on its chunk's grid (cuda_prompt_cuts)
        if (s.settle_step) { // its tail would land in the next decode round's time
            try self.x.e.waiter.synchronize(self.x.e.stream);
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
    pub fn opening(self: *Lanes, s: *lanes.Stream) !?engine.Resume {
        const ids = s.prompt();
        if (ids.len + s.max_new + max_rows >= self.x.e.capacity) return error.PromptTooLong;
        const gpa = self.x.e.gpa;
        const share = self.cached(s);
        var owner: share_mod.Owner = .{};
        defer owner.close(self.x.e);
        var adopt: std.ArrayList(u32) = .empty;
        defer adopt.deinit(gpa);
        // TF_KV_SHARE: the deepest kept state's pages, held for this call until the seat takes them
        const marks: []const u32 = if (share) (try share_mod.begin(self.x.e, s, &owner, &adopt)).marks else &.{};
        var held = true;
        errdefer if (held) gpa.free(marks);
        if (self.x.e.pages) |p| p.capReply(ids.len, &s.max_new);
        const preferred = if (share) null else self.preferredSlot(s);
        const pages = try self.seatAt(s, ids.len, s.max_new, adopt.items, preferred);
        errdefer {
            self.x.e.release(self.lanes.get(s).?.slot);
            self.forget(s);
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
            self.x.e.cur.resume_pin = owner.pin;
            owner.pin = null;
            s.cached = k.at;
            return .{ .id = k.id, .at = k.at };
        }
        return if (s.prompt_logprobs != null) null else self.resumeFrom(s, ids.len); // prompt rows need every row
    }
    /// Whether the shared prompt store keeps this content-keyed pass, with no prompt logprob rows asked.
    fn cached(self: *const Lanes, s: *const lanes.Stream) bool {
        return share_mod.of(self.x.e) != null and @import("core").kv_prompts.cacheable(s);
    }
    /// The stream's slot, its pages (the cache's `adopted` first, given back on a refusal), then its sequence.
    pub fn seat(self: *Lanes, s: *const lanes.Stream, prompt: usize, max_new: usize, adopted: []const u32) ![]const u32 {
        return self.seatAt(s, prompt, max_new, adopted, null);
    }

    fn seatAt(self: *Lanes, s: *const lanes.Stream, prompt: usize, max_new: usize, adopted: []const u32, preferred: ?u32) ![]const u32 {
        const l = self.claimAt(s, preferred) catch |err| {
            if (self.x.e.pages) |p| p.give(adopted);
            return err;
        };
        l.pending_rows = null;
        l.held_n = 0;
        l.fill = null;
        l.first = null;
        errdefer {
            if (self.x.e.pages) |p| p.close(l.slot);
            self.forget(s);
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
        const p = self.x.e.pages orelse return true; // its wait note is rank 0's, on the engine thread
        return p.fits(prompt, max_tokens);
    }

    /// Whether a prompt, its reply and a last window pass `capacity`: `opening`'s own bound, never wrapped.
    pub fn overCapacity(prompt: usize, max_tokens: usize, capacity: usize) bool {
        const rows = std.math.add(u64, prompt, max_tokens) catch return true;
        const end = std.math.add(u64, rows, max_rows) catch return true;
        return end >= capacity;
    }

    /// Why a request can never fit this engine (null: it may), for the lane host's admission before any pass.
    pub fn refuse(self: *const Lanes, prompt: usize, max_tokens: usize) ?[]const u8 {
        if (overCapacity(prompt, max_tokens, self.x.e.capacity)) {
            if (!@import("builtin").is_test) std.log.err("request refused at admission: prompt {d} + max_tokens {d} + window {d} >= capacity {d}", .{ prompt, max_tokens, max_rows, self.x.e.capacity });
            return over_capacity_why;
        }
        if (self.x.e.pages) |p| if (p.tableRefusal(prompt, max_tokens)) {
            if (!@import("builtin").is_test) std.log.err("request refused at admission: prompt {d} + max_tokens {d} exceed the KV pages' table", .{ prompt, max_tokens });
            return over_table_why;
        };
        return null;
    }

    /// A prompt pass with images: rank 0's tower encodes those past `from`, then every rank holds their rows.
    fn images(self: *Lanes, s: *lanes.Stream, from: ?engine.Resume) !void {
        if (s.images.len == 0) return;
        const v = self.x.e.images orelse return error.NoVision;
        try self.x.encode(v, s.images, if (from) |r| r.at else 0);
    }
    const Sink = @import("cuda_prompt_sink.zig").Sink;

    pub fn marksOf(self: *Lanes, s: *lanes.Stream, keeps: *share_mod.Keeps) ?engine.Marks {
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
        try self.promptProcessor(s);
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
        try @import("cuda_lane_verify.zig").run(self, windows, out);
        if (self.mtp_confidence == null or self.copy_confidence or self.x.e.drafter != null) return;
        for (windows, out) |w, o| {
            if (w.held == 0 or sampler.check(w.stream.sampling) == null) continue;
            const l = self.lanes.getPtr(w.stream) orelse return error.UnknownStream;
            l.calibration.observe(&l.chances, o.drafts[0..w.held], o.sampled, chance.prior(w.stream));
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
    pub const draftRound = @import("cuda_mtp_lanes.zig").draftLanes;
    fn draftFn(ptr: *anyopaque, requests: []const be.DraftRequest) anyerror!void {
        const self = of(ptr);
        if (self.x.e.drafter != null) return self.draftBlock(requests);
        return draftRound(self, requests);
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
        copy_policy.blockChancesWithCut(requests, held[0..requests.len], self.x.e.m.priced_windows, cut);
    }
    /// Each held draft's chance, DFlash2's or the MTP head's under --mtp-confidence (else the per-depth rates stand).
    fn chancesFn(ptr: *anyopaque, s: *lanes.Stream, out: []f64) anyerror!bool {
        const self = of(ptr);
        if (self.x.e.drafter == null and self.mtp_confidence == null) return false;
        const sampled = self.x.e.drafter == null and sampler.check(s.sampling) != null;
        if (self.x.e.drafter == null and s.sampling != null and self.copy_confidence) return false;
        const l = self.lanes.getPtr(s) orelse return false;
        if (l.held_n == 0) return false;
        const n = @min(out.len, l.held_n);
        var chain: f64 = 1; // a draft lands only if every one before it does: the selector's chances chained
        for (out[0..n], l.chances[0..n], 0..) |*c, p, j| {
            chain *= if (sampled) l.calibration.estimate(j, p, chance.prior(s)) else p;
            c.* = chain;
        }
        if (self.mtp_confidence != null and self.copy_confidence and self.x.e.drafter == null) copy_policy.confidence(self.mtp_confidence, out[0..n]);
        for (out[n..]) |*c| c.* = 0;
        return true;
    }
    /// The stream left the rounds: its sequence is freed, or its pages given back, on every rank (slot 0 stays).
    pub fn releaseFn(ptr: *anyopaque, s: *lanes.Stream) void {
        const self = of(ptr);
        var kv = self.lanes.fetchRemove(s) orelse return;
        if (kv.value.history) |*h| h.deinit(self.x.e.gpa);
        self.x.e.gpa.free(kv.value.marks);
        self.x.release(kv.value.slot) catch |err| std.log.err("releasing slot {d}: {s}", .{ kv.value.slot, @errorName(err) });
        if (self.lanes.count() == 0) self.x.idle() catch |err| std.log.err("the other ranks' idle step: {s}", .{@errorName(err)});
    }
};
pub const canBatch = @import("cuda_lanes_fill.zig").canBatch;
