//! Kolibri-1 behind lanes.Backend: a cache slot a stream, prompts a chunk a step, one forward a round of windows.
const std = @import("std");
const cuda = @import("cuda");
const lanes = @import("lanes");
const fwd = @import("forward.zig");
const rounds = @import("rounds.zig");
const indexed = @import("indexed.zig");
const exit = @import("exit.zig");
const kern = @import("kernels.zig");
const snap = @import("snap.zig");
const limits = @import("context.zig");
const kv = @import("core").kv_pool;
const kp = @import("core").kv_prompts;
const tap = @import("taps.zig");

const be = lanes.backend;
const Stream = lanes.Stream;

/// Prompt rows a step takes: the forward's chunk grid, from position 0.
pub const prompt_rows = fwd.prompt_rows;
/// Window rows a round takes over every stream.
pub const round_rows = fwd.round_rows;
/// The widest window a stream verifies: one-row steps and every wider window give a row the same bits.
pub const max_window = limits.reserve;
/// Drawn tokens a handle names (a ring; read before the round loop could wrap it).
const ring = 1024;

const Lane = struct {
    slot: usize,
    len: u64 = 0, // the cache length: positions [0, len) hold this stream's keys
    base: u64 = 0, // the cache length the last verify started from
    rows: std.ArrayList(u32) = .empty, // the last verify's row tokens
    last: u64, // the prompt's last row's fp32 logits [V] (the first draw reads them)
    rule: u64, // sample.cu's Rule, when the stream samples
    sampled: bool = false,
    fill: ?usize = null, // a prompt pass going a chunk at a time: where its next chunk starts
    lease: kv.Lease = .{}, // paged: the full layers' pages it holds and is promised
    marks: []const u32 = &.{}, // TF_KV_SHARE: where its pass keeps states, the store's plan (owned)
    from: u32 = 0, // TF_KV_SHARE: the position its adopted pages and restored rings resume at
    kept: u32 = 0, // TF_KV_SHARE: states its pass kept
};

/// Pages a request holds at most: its prompt, its reply and the verify reserve.
pub fn pagesFor(prompt: usize, max_new: usize) usize {
    return pagesOf(prompt + max_new + max_window);
}

/// Pages that hold positions [0, positions).
fn pagesOf(positions: usize) usize {
    return (positions + fwd.page_tokens - 1) / fwd.page_tokens;
}

pub const Kolibri = struct {
    priority_copies: bool = false,
    gpa: std.mem.Allocator,
    d: *const cuda.Driver,
    m: *fwd.Model,
    k: *const kern.Kernels,
    s: cuda.Stream,
    lanes: std.AutoHashMapUnmanaged(*const Stream, Lane) = .empty,
    free: []bool, // slot i is free
    logits: cuda.DeviceBuffer, // fp32 [round_rows, V]
    logits16: cuda.DeviceBuffer, // their bf16 copy for keyed draws
    tok: cuda.DeviceBuffer, // drawn tokens: the handle ring, then a round's rows
    meta: cuda.DeviceBuffer, // a draw's first position minus one, a window each
    slot_bufs: []cuda.DeviceBuffer, // a slot's last-row logits, then its rule: two a slot
    next: u64 = 0,
    steps: []?fwd.Model.Step, // a slot's one-row steps under and past the index capacity, captured at first use
    graphed: bool, // TENSORFOLD_KOLIBRI_GRAPHS=0 runs every step and round eager
    rounds: rounds.Rounds, // a decode round of several rows: its shape's graph (graphed)
    pool: ?kv.Pool = null, // paged: the pages every slot leases (attach)
    prompts: ?kp.Prompts = null, // TF_KV_SHARE: the store keeping prompts as the pool's pages (cuda_prompt_pages.zig)
    pending: ?*const snap.Saved = null, // TF_KV_SHARE: a resumed state's rings, put in once its lane opens
    taps: tap.Taps = .{}, // a drafter's tapped rows, once it names its layers (prepare_features)

    /// The device bytes `init` allocates: a round's logits, the token ring, and each slot's last row and rule.
    pub fn openBytes(vocab: usize, slots: usize) usize {
        return round_rows * vocab * 6 + (ring + round_rows) * 4 + round_rows * 16 + slots * (vocab * 4 + @sizeOf(cuda.sample.Rule));
    }

    pub fn init(gpa: std.mem.Allocator, d: *const cuda.Driver, m: *fwd.Model, k: *const kern.Kernels, s: cuda.Stream) !Kolibri {
        // counting: every launch enqueued anew, so a step or round counts each time it runs
        const graphed = try @import("sys").environment.read(bool, "TENSORFOLD_KOLIBRI_GRAPHS", true) and !@import("audit.zig").enabled;
        const v = m.c.vocab;
        const free = try gpa.alloc(bool, m.slotCap());
        errdefer gpa.free(free);
        @memset(free, true);
        var logits = try cuda.DeviceBuffer.alloc(d, round_rows * v * 4);
        errdefer logits.free();
        var logits16 = try cuda.DeviceBuffer.alloc(d, round_rows * v * 2);
        errdefer logits16.free();
        var tok = try cuda.DeviceBuffer.alloc(d, (ring + round_rows) * 4);
        errdefer tok.free();
        var meta = try cuda.DeviceBuffer.alloc(d, round_rows * 16);
        errdefer meta.free();
        const bufs = try gpa.alloc(cuda.DeviceBuffer, 2 * m.slotCap());
        errdefer gpa.free(bufs);
        var made: usize = 0;
        errdefer for (bufs[0..made]) |*b| b.free();
        for (bufs, 0..) |*b, i| {
            b.* = try cuda.DeviceBuffer.alloc(d, if (i % 2 == 0) v * 4 else @sizeOf(cuda.sample.Rule));
            made += 1;
        }
        const steps = try gpa.alloc(?fwd.Model.Step, 2 * m.slotCap());
        @memset(steps, null);
        return .{ .gpa = gpa, .d = d, .m = m, .k = k, .s = s, .free = free, .logits = logits, .logits16 = logits16, .tok = tok, .meta = meta, .slot_bufs = bufs, .steps = steps, .graphed = graphed, .rounds = .{ .engine = .{ .d = d } } };
    }

    /// Makes a paged model's arena of `pages` pages for `extra + 1` slots, and the pool that leases them.
    pub fn attach(x: *Kolibri, extra: usize, pages: usize) !void {
        try x.m.attach(x.s, extra, pages);
        for (x.steps) |*g| if (g.*) |*e| { // a step captured before the arena reads the linear caches attach freed
            e.exec.deinit();
            g.* = null;
        };
        x.rounds.drop(); // the same for every round's graph
        x.pool = try kv.Pool.init(x.gpa, pages, x.m.pageBytes());
    }

    /// The pool's free pages in a seeded random order, leased in that order (a check's hook).
    pub fn shufflePages(x: *Kolibri, seed: u64) void {
        var prng = std.Random.DefaultPrng.init(seed);
        if (x.pool) |*p| prng.random().shuffle(u32, p.free[0..p.nfree]);
    }

    pub fn deinit(x: *Kolibri) void {
        var it = x.lanes.valueIterator();
        while (it.next()) |l| {
            if (x.pool) |*p| p.finish(&l.lease);
            l.rows.deinit(x.gpa);
            x.gpa.free(l.marks);
        }
        if (x.pool) |*p| p.deinit();
        x.lanes.deinit(x.gpa);
        x.taps.deinit(x.gpa);
        for (x.slot_bufs) |*b| b.free();
        x.gpa.free(x.slot_bufs);
        for (x.steps) |*g| if (g.*) |*e| e.exec.deinit();
        x.gpa.free(x.steps);
        x.rounds.deinit();
        x.gpa.free(x.free);
        x.logits.free();
        x.logits16.free();
        x.tok.free();
        x.meta.free();
    }

    pub fn backend(x: *Kolibri) be.Backend {
        return .{ .ptr = x, .vtable = &vtable };
    }

    const vtable: be.Backend.VTable = .{ .prefill = prefill, .prefill_step = prefillStep, .cancel_prefill = cancelPrefill, .first = first, .queue = queue, .read = read, .verify = verify, .keep = keep, .draft = draft, .release = release, .reports_fill = true, .prepare_features = prepareFeatures, .features = features, .prompt_held = promptHeld };

    /// The round loop's facts: no draft head; host copies verified in windows up to 16 rows, streams sharing a forward.
    pub fn facts(x: *const Kolibri) lanes.Model {
        return .{ .root_copies = x.priority_copies, .context_copies = x.priority_copies, .copy_match = if (x.priority_copies) 4 else 8, .exact_width = max_window, .gpu_tokens = false, .mtp = false, .speculate = false, .hidden_rows = true, .batch_rows = round_rows, .max_streams = @intCast(@min(x.m.slotCap(), round_rows)) };
    }

    fn self(ptr: *anyopaque) *Kolibri {
        return @ptrCast(@alignCast(ptr));
    }

    pub fn ops(x: *const Kolibri) kern.Ops {
        return .{ .k = x.k, .s = x.s };
    }

    fn upload(x: *Kolibri, dst: u64, bytes: []const u8) !void {
        try x.d.check(x.d.api.cuMemcpyHtoDAsync_v2(dst, bytes.ptr, bytes.len, x.s.handle), "cuMemcpyHtoDAsync");
    }

    /// Rows [row0, row0 + rows) of `logits` drawn into tok[at..], row r at `position0 + r` (argmax when greedy).
    fn drawRows(x: *Kolibri, l: *const Lane, logits: u64, row0: usize, rows: usize, position0: u64, at: usize, meta_at: usize) !void {
        const v = x.m.c.vocab;
        const o = x.ops();
        const src = logits + row0 * v * 4;
        if (!l.sampled) return o.argmax(src, rows, v, x.tok.ptr + at * 4);
        try o.toBf16(src, x.logits16.ptr, rows * v);
        const meta = [4]i32{ @intCast(position0 - 1), 0, 0, 0 };
        const mp = x.meta.ptr + meta_at * 16;
        try x.upload(mp, std.mem.asBytes(&meta));
        try x.k.draws.draw(x.s, x.logits16.ptr, v, l.rule, mp, 0, x.tok.ptr + at * 4, rows, null, null);
    }

    /// The stream's cache state at `at` for the prompt cache, copied behind the chunk that ends there.
    pub fn saveState(x: *Kolibri, owner: ?*anyopaque, at: u32) !*snap.Saved {
        const s: *const Stream = @ptrCast(@alignCast(owner orelse return error.NoOwner));
        const l = x.lanes.getPtr(s) orelse return error.UnknownStream;
        if ((l.fill orelse l.len) != at) return error.NotAtMark; // a state is copied only where the pass stands
        if (x.prompts == null) return snap.save(x.gpa, x.m, x.s, l.slot, at, 0, &.{});
        // TF_KV_SHARE: the store holds [0, at) as pages, and the sliding rings in pages it holds too
        var blob = try kp.holdBlob(x.gpa, &x.pool.?, snap.blobPages(x.m, at, at));
        return snap.save(x.gpa, x.m, x.s, l.slot, at, at, blob) catch |e| {
            kp.dropBlob(x.gpa, &x.pool.?, &blob);
            return e;
        };
    }

    /// The stream's slot made to hold `k`'s state (a restore outside its prompt pass); TF_KV_SHARE: before its lane.
    pub fn restoreState(x: *Kolibri, owner: ?*anyopaque, k: *const snap.Saved) !void {
        if (x.prompts != null) {
            x.pending = k; // put in once the lane holds the adopted pages (opening)
            return;
        }
        const s: *const Stream = @ptrCast(@alignCast(owner orelse return error.NoOwner));
        const l = x.lanes.getPtr(s) orelse return error.UnknownStream;
        try snap.restore(x.m, x.s, l.slot, k);
        l.len = k.at;
    }

    pub fn dropState(x: *Kolibri, k: *snap.Saved) void {
        if (k.blob.len > 0) {
            x.s.synchronize() catch {}; // a restore's queued copies out of them are done
            kp.dropBlob(x.gpa, &x.pool.?, &k.blob);
        }
        snap.drop(x.gpa, x.s, k);
    }

    /// The lowest free slot.
    fn freeSlot(x: *const Kolibri) ?usize {
        return std.mem.indexOfScalar(bool, x.free[0..x.m.slots], true);
    }

    /// Whether a request could start now: a free slot and (paged) its pages; one that never fits passes.
    pub fn admits(x: *const Kolibri, prompt: usize, max_new: usize) bool {
        if (!limits.fits(x.m.context, prompt, max_new)) return true; // its prompt pass refuses it by name
        const p = x.pool orelse return x.freeSlot() != null;
        return x.freeSlot() != null and p.fits(pagesFor(prompt, max_new));
    }

    const Map = struct {
        x: *Kolibri,
        slot: usize,
        fn write(ctx: *anyopaque, ids: []const u32, from: usize) anyerror!void {
            const m: *const Map = @ptrCast(@alignCast(ctx));
            try m.x.m.mapPages(m.x.s, m.slot, ids[from..], from);
        }
    };

    /// The lane's pages cover positions [0, end): pages taken from its promise as its context grows.
    fn reach(x: *Kolibri, l: *Lane, end: usize) !void {
        const p = if (x.pool) |*p| p else return;
        const n = pagesOf(end);
        if (n <= l.lease.ids.items.len) return;
        var map: Map = .{ .x = x, .slot = l.slot };
        try p.cover(&l.lease, n, .{ .ctx = &map, .write = Map.write });
    }

    /// A free slot for the request, its pages promised now when paged (taken as its rows need them, `held` adopted).
    fn takeSlot(x: *Kolibri, lease: *kv.Lease, prompt: usize, max_new: usize, held: usize) !usize {
        const slot = x.freeSlot() orelse return error.NoFreeSlot;
        if (x.pool) |*p| try p.promise(lease, pagesFor(prompt, max_new) - held);
        return slot;
    }

    /// TF_KV_SHARE: the store's plan for this prompt, its pages in `adopt` and its rings pending; none without a store.
    fn plan(x: *Kolibri, s: *Stream, adopt: *std.ArrayList(u32)) !kp.Plan {
        const pr = x.prompts orelse return .{};
        x.pending = null;
        const got = try pr.plan(x.gpa, &x.pool.?, .of(s.prompt()), s.history_len, s.shared_prefixes, @ptrCast(s), adopt);
        s.cache_why = got.why;
        return got;
    }

    /// A new lane's table starts with the kept pages, held once more by its lease (rows below `from`, never written).
    fn adoptHeld(x: *Kolibri, l: *Lane, ids: []const u32) !void {
        try x.pool.?.adopt(&l.lease, ids); // releases them again if it fails
        try x.m.mapPages(x.s, l.slot, ids, 0);
    }

    /// A prompt pass begins: a slot, the stream's rule, a kept state restored; where its first chunk starts.
    fn opening(x: *Kolibri, s: *Stream) !*Lane {
        const p = s.prompt();
        if (p.len == 0) return error.EmptyPrompt;
        if (!limits.fits(x.m.context, p.len, @as(usize, s.max_new))) return error.PastContext;
        const got = try x.lanes.getOrPut(x.gpa, s);
        if (!got.found_existing) {
            var lease: kv.Lease = .{};
            var adopt: std.ArrayList(u32) = .empty;
            defer adopt.deinit(x.gpa);
            const kept = x.plan(s, &adopt) catch |e| {
                x.lanes.removeByPtr(got.key_ptr);
                return e;
            };
            const slot = x.takeSlot(&lease, p.len, s.max_new, adopt.items.len) catch |e| {
                for (adopt.items) |id| x.pool.?.release(id);
                x.gpa.free(kept.marks);
                x.lanes.removeByPtr(got.key_ptr);
                return e;
            };
            x.free[slot] = false;
            got.value_ptr.* = .{ .slot = slot, .last = x.slot_bufs[2 * slot].ptr, .rule = x.slot_bufs[2 * slot + 1].ptr, .lease = lease, .marks = kept.marks, .from = kept.from };
            if (adopt.items.len > 0) x.adoptHeld(got.value_ptr, adopt.items) catch |e| {
                x.dropLane(s);
                return e;
            };
        }
        const l = got.value_ptr;
        try x.reach(l, p.len); // the prompt's pages (a kept state's restore writes into them too)
        l.sampled = false;
        if (cuda.sample.ruleFor(s.sampling)) |r| {
            try x.upload(l.rule, std.mem.asBytes(&r));
            l.sampled = true;
        }
        s.cached = 0;
        s.rebuilt = null;
        s.fed = 0;
        l.fill = if (x.prompts != null) try x.resumeShared(s, l) else x.resumeAt(s, l, p.len);
        s.fill_at.store(@intCast(l.fill.?), .monotonic);
        if (x.rebuild(s)) |from| l.fill = from;
        return l;
    }

    /// A drafted prompt within the slab, restored below a sliding window: re-run from row 0, its taps as cold.
    fn rebuild(x: *const Kolibri, s: *Stream) ?u32 {
        if (s.cached == 0 or !s.drafts or s.max_new < 2 or x.taps.slab == null) return null;
        const from: u32 = @intCast(s.prompt().len -| tap.slab_rows);
        if (from >= s.cached) return null; // the pass from the restore fills the whole slab already
        if (from > 0 or s.cached >= x.m.c.window) return null; // a kept state: a sliding window's keys only
        s.rebuilt = from;
        return from;
    }

    /// The kept state's position, restored into the slot (0: none, or not this prompt's); any row resumes exactly.
    fn resumeAt(x: *Kolibri, s: *Stream, l: *const Lane, len: usize) usize {
        const saved = s.reuse.saved orelse return 0;
        const k: *const snap.Saved = @ptrCast(@alignCast(saved));
        if (k.at != s.reuse.at or k.at == 0 or k.at >= len) {
            s.reuse_failed = true;
            return 0;
        }
        snap.restore(x.m, x.s, l.slot, k) catch {
            s.reuse_failed = true;
            return 0;
        };
        s.cached = k.at;
        return k.at;
    }

    /// TF_KV_SHARE: where the adopted pages end, the pending rings put in (a failure fails the pass: pages are shared).
    fn resumeShared(x: *Kolibri, s: *Stream, l: *Lane) !usize {
        const k = x.pending orelse return if (l.from == 0) 0 else error.KeptStateMismatch;
        x.pending = null;
        if (k.at != l.from) return error.KeptStateMismatch;
        try snap.restore(x.m, x.s, l.slot, k);
        s.cached = l.from;
        return l.from;
    }

    /// TF_KV_SHARE: at mark `at` the store takes the lane's pages and rings; pages it held already replace the lane's.
    fn keepPages(x: *Kolibri, pr: kp.Prompts, s: *Stream, l: *Lane, at: usize) !void {
        var map: Map = .{ .x = x, .slot = l.slot };
        if (try pr.keepPages(x.gpa, &x.pool.?, &l.lease, .of(s.prompt()), at, @ptrCast(s), fwd.page_tokens, .{ .ctx = &map, .write = Map.write })) l.kept += 1;
    }

    /// One chunk from `l.fill` to the next grid line or mark; true once the prompt's last row is in. `_: u32`.
    fn chunk(x: *Kolibri, s: *Stream, l: *Lane, _: u32) !bool {
        const p = s.prompt();
        const at = l.fill.?;
        const marks = if (x.prompts != null) l.marks else s.reuse.marks;
        if (s.isCancelled()) {
            x.keepCancelled(s, l, at);
            return error.Cancelled;
        }
        var end = @min(p.len, (at / prompt_rows + 1) * prompt_rows);
        for (marks) |mk| if (mk > @max(at, s.cached) and mk < end) {
            end = mk;
        };
        const late = if (x.taps.n > 0) 0 else exit.from(x.m.c, end, marks, p.len);
        const ch: fwd.Chain = .{ .slot = l.slot, .p0 = at, .tokens = p[at..end], .late = late };
        try x.m.forward(x.ops(), &.{ch}, true, null, l.last);
        try x.taps.keptPrompt(x.gpa, x.m, x.s, ch, p.len);
        s.fill_at.store(@intCast(@max(end, s.cached)), .monotonic);
        s.fed = @intCast(end); // the drafter's frontier: a replay below the restore reports its real end
        const done = end == p.len;
        l.fill = if (done) null else end;
        if (done) l.len = p.len;
        if (x.prompts) |pr| {
            if (!done and end > s.cached and std.mem.indexOfScalar(u32, l.marks, @intCast(end)) != null) x.keepPages(pr, s, l, end) catch |e| {
                std.log.warn("kolibri1: prompt pages not kept: {s}", .{@errorName(e)});
            };
            if (done) pr.report(p.len, s.cached, l.kept);
            return done;
        }
        if (s.reuse.hook) |hk| if (end > s.cached and std.mem.indexOfScalar(u32, s.reuse.marks, @intCast(end)) != null) hk.at(hk.ptr, s, @intCast(end));
        return done;
    }

    fn prefill(ptr: *anyopaque, s: *Stream) anyerror!void {
        const x = self(ptr);
        const l = try x.opening(s);
        errdefer x.dropLane(s);
        while (!try x.chunk(s, l, 0)) {}
    }

    fn prefillStep(ptr: *anyopaque, s: *Stream, _: u32) anyerror!bool {
        const x = self(ptr);
        const going = if (x.lanes.getPtr(s)) |l| l.fill != null else false;
        const l = if (going) x.lanes.getPtr(s).? else try x.opening(s);
        errdefer x.dropLane(s);
        return x.chunk(s, l, 0);
    }

    fn cancelPrefill(ptr: *anyopaque, s: *Stream) !void {
        const l = self(ptr).lanes.getPtr(s) orelse return;
        if (l.fill) |at| self(ptr).keepCancelled(s, l, at);
    }

    /// A cancelled prefill keeps its prefix only where the late layers ran it (exit.whole); both cancel paths ask here.
    fn keepCancelled(x: *Kolibri, s: *Stream, l: *const Lane, at: usize) void {
        const marks = if (x.prompts != null) l.marks else s.reuse.marks;
        const kept = @max(at, s.cached);
        if (x.taps.n > 0 or exit.whole(x.m.c, kept, marks, s.prompt().len)) s.keepInterruptedPrefill(@intCast(kept));
    }

    fn handle(x: *Kolibri) usize {
        const h = x.next;
        x.next += 1;
        return @intCast(h % ring);
    }

    fn first(ptr: *anyopaque, s: *Stream, position: u64) anyerror!u64 {
        const x = self(ptr);
        const l = x.lanes.getPtr(s) orelse return error.UnknownStream;
        if (position != l.len or l.fill != null) return error.PositionMismatch;
        const h = x.next;
        try x.drawRows(l, l.last, 0, 1, position, x.handle(), 0);
        return h;
    }

    fn value(x: *Kolibri, feed: be.Feed) !u32 {
        return switch (feed) {
            .value => |v| v,
            .handle => |h| read(x, h),
        };
    }

    fn queue(ptr: *anyopaque, s: *Stream, feed: be.Feed, position: u64) anyerror!u64 {
        const x = self(ptr);
        const l = x.lanes.getPtr(s) orelse return error.UnknownStream;
        const t = try x.value(feed);
        if (position != l.len + 1) return error.PositionMismatch;
        const logits = try x.step(l, t);
        l.len += 1;
        const h = x.next;
        try x.drawRows(l, logits, 0, 1, position, x.handle(), 0);
        return h;
    }

    /// One row at the lane's cache length: the slot's captured graph (captured at its first step), else eager.
    fn step(x: *Kolibri, l: *Lane, token: u32) !u64 {
        try x.reach(l, l.len + 1);
        const ch: fwd.Chain = .{ .slot = l.slot, .p0 = l.len, .tokens = &.{token} };
        if (!x.graphed) {
            try x.m.forward(x.ops(), &.{ch}, false, null, x.logits.ptr);
            try x.taps.kept(x.gpa, x.m, x.s, &.{ch}, false);
            return x.logits.ptr;
        }
        const past = indexed.pastCap(x.m, l.len);
        const g = &x.steps[2 * l.slot + @intFromBool(past)];
        if (g.* == null) g.* = try x.m.captureStep(x.ops(), l.slot, past);
        try x.m.step(x.ops(), &g.*.?, token, l.len);
        try x.taps.kept(x.gpa, x.m, x.s, &.{ch}, false);
        return g.*.?.logits;
    }

    fn read(ptr: *anyopaque, h: u64) anyerror!u32 {
        const x = self(ptr);
        if (h >= x.next or x.next - h > ring) return error.NoSuchToken;
        var out: [1]u32 = undefined;
        try x.s.synchronize();
        try x.tok.download(@intCast((h % ring) * 4), std.mem.sliceAsBytes(&out));
        return out[0];
    }

    fn verify(ptr: *anyopaque, windows: []const be.Window, out: []be.Verified) anyerror!void {
        const x = self(ptr);
        const chains = try x.gpa.alloc(fwd.Chain, windows.len);
        defer x.gpa.free(chains);
        var total: usize = 0;
        for (windows, chains) |w, *c| {
            if (w.held != 0) return error.NoHeldDrafts; // no draft head: every draft comes from the host
            if (w.parents != null) return error.ChainsOnly;
            if (w.masks.len != 0) return error.StructuresUnsupported;
            const l = x.lanes.getPtr(w.stream) orelse return error.UnknownStream;
            if (w.rows() > max_window) return error.WindowTooWide;
            l.base = l.len;
            l.rows.clearRetainingCapacity();
            try l.rows.append(x.gpa, w.pending);
            try l.rows.appendSlice(x.gpa, w.tokens);
            for (w.positions, 0..) |pos, r| if (pos != l.base + r + 1) return error.PositionMismatch;
            try x.reach(l, l.base + l.rows.items.len);
            c.* = .{ .slot = l.slot, .p0 = l.base, .tokens = l.rows.items };
            total += l.rows.items.len;
        }
        if (total > round_rows) return error.RoundTooWide;
        var logits = x.logits.ptr;
        if (total == 1) {
            logits = try x.step(x.lanes.getPtr(windows[0].stream).?, chains[0].tokens[0]); // a lone row: the step
        } else {
            if (x.graphed) {
                try x.rounds.forward(x.m, x.ops(), chains, logits); // every row's logits, as the eager forward below
            } else {
                const rows = try x.gpa.alloc(usize, total);
                defer x.gpa.free(rows);
                for (rows, 0..) |*r, i| r.* = i;
                try x.m.forward(x.ops(), chains, false, rows, logits);
            }
            try x.taps.kept(x.gpa, x.m, x.s, chains, false); // graphed or eager, the round's copies wrote tap_rows
        }
        var at: usize = 0;
        for (windows, 0..) |w, i| {
            const l = x.lanes.getPtr(w.stream).?;
            try x.drawRows(l, logits, at, l.rows.items.len, w.positions[0], ring + at, i);
            at += l.rows.items.len;
        }
        const got = try x.gpa.alloc(u32, total);
        defer x.gpa.free(got);
        try x.s.synchronize();
        try x.tok.download(ring * 4, std.mem.sliceAsBytes(got));
        at = 0;
        for (windows, out) |w, o| {
            const l = x.lanes.getPtr(w.stream).?;
            const n = l.rows.items.len;
            @memcpy(o.sampled[0..n], got[at..][0..n]);
            @memcpy(o.drafts[0 .. n - 1], l.rows.items[1..]);
            l.len = l.base + n; // a chain keeps every row unless rolled back
            at += n;
        }
    }

    fn keep(ptr: *anyopaque, windows: []const be.Window, paths: []const []const u32) anyerror!void {
        const x = self(ptr);
        for (windows, paths) |w, path| {
            const l = x.lanes.getPtr(w.stream) orelse return error.UnknownStream;
            if (path.len == 0 or path.len > l.rows.items.len) return error.EmptyPath;
            for (path, 0..) |r, i| if (r != i) return error.ChainsOnly; // a chain keeps a prefix of its rows
            l.len = l.base + path.len; // caches are positional: later rows overwrite what the rejected ones wrote
            x.taps.keepTo(l.slot, l.len); // nor are the rejected rows' taps handed out
        }
    }

    /// No draft head is loaded: absorbing is a no-op, and a request for drafts is refused by name.
    fn draft(_: *anyopaque, requests: []const be.DraftRequest) anyerror!void {
        for (requests) |r| if (r.depth != 0 or r.lanes != null) return error.NoDraftHead;
    }

    /// The drafter's layers, before any stream: forwards copy them out from now on (graphs captured again).
    fn prepareFeatures(ptr: *anyopaque, taps: []const u32) anyerror!void {
        const x = self(ptr);
        if (x.lanes.count() != 0) return error.TapsAfterStreams;
        for (x.steps) |*g| if (g.*) |*e| { // a step captured before copies no taps
            e.exec.deinit();
            g.* = null;
        };
        x.rounds.drop(); // nor does a round's
        try x.taps.prepare(x.gpa, x.m, taps);
    }

    /// Rows [start, start + count) of the stream's taps, while the target still holds them.
    fn features(ptr: *anyopaque, s: *Stream, taps: []const u32, start: u64, count: u32) anyerror!be.Features {
        const x = self(ptr);
        if (!std.mem.eql(u32, taps, x.taps.ids[0..x.taps.n])) return error.TapsMismatch;
        const l = x.lanes.getPtr(s) orelse return error.UnknownStream;
        return x.taps.view(x.m, l.slot, start, count);
    }

    /// The first prompt position whose taps wait for the stream's first draft (its slab's), else null.
    fn promptHeld(ptr: *anyopaque, s: *Stream) ?u64 {
        const x = self(ptr);
        const l = x.lanes.getPtr(s) orelse return null;
        return x.taps.slabFrom(l.slot);
    }

    fn dropLane(x: *Kolibri, s: *const Stream) void {
        if (x.lanes.fetchRemove(s)) |entry| {
            var l = entry.value;
            if (x.pool) |*p| { // one CUDA stream: a later lease's writes queue behind this stream's last reads
                p.finish(&l.lease);
                x.m.unmapPages(l.slot);
            }
            x.free[l.slot] = true;
            x.taps.drop(l.slot);
            l.rows.deinit(x.gpa);
            x.gpa.free(l.marks);
            if (x.lanes.count() == 0) x.report();
        }
    }

    /// The idle server's line: nothing promised, every page free (kept states are copies, not pages).
    fn report(x: *const Kolibri) void {
        kp.idleLine(&(x.pool orelse return), x.prompts != null); // TF_KV_SHARE: the store holds pages
    }

    fn release(ptr: *anyopaque, s: *Stream) void {
        self(ptr).dropLane(s);
    }
};

test "a request holds its prompt, its reply and the verify reserve in whole pages of 512 positions" {
    try std.testing.expectEqual(@as(usize, 1), pagesFor(1, 1));
    try std.testing.expectEqual(@as(usize, 1), pagesFor(400, 96));
    try std.testing.expectEqual(@as(usize, 2), pagesFor(400, 97));
    try std.testing.expectEqual(@as(usize, 65), pagesFor(32768, 0));
}
