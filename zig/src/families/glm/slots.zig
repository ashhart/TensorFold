//! Stream slots on one Mac: a stream's caches each; prompt chunks, shared windows, keeps and drafts run on them.
const std = @import("std");
const platform = @import("sys");
const mtl = @import("metal");
const st = @import("state.zig");
const fwd = @import("forward.zig");
const mtp = @import("mtp.zig");
const prompt_mod = @import("prompt.zig");
const snapshot = @import("snapshot.zig");
const pool_mod = @import("pool.zig");
const kept_mod = @import("kept.zig");
const Pass = @import("pass.zig").Pass;
const Engine = @import("engine.zig").Engine;
const Ref = @import("weights.zig").Ref;
const Fence = @import("../../core/fence.zig").Fence;
const Masks = @import("../../core/grammar_mask.zig").Masks;
const slot_masks = @import("slot_masks.zig");
const warmup = @import("warmup.zig");
const slots_drafts = @import("slots_drafts.zig");
const lanes = @import("lanes");
const rp = @import("round_prof.zig");

/// Handles of tokens on the GPU: queued rounds' picks and the host tokens they read, a slot each.
const ring_len = 64;

/// One stream's rows in a shared window: its pending token, then the drafts the slot holds, then host drafts.
pub const Win = struct { slot: u32, pending: u32, held: u32, tokens: []const u32, masks: []const u32 = &.{} };
/// A pass encoded in each window's buffer behind its forward, and told whether that buffer completed.
pub const Follow = struct {
    ctx: *anyopaque,
    encode: *const fn (*anyopaque, *Slots, mtl.CommandBuffer, mtl.ComputeEncoder, []const Win) void,
    land: *const fn (*anyopaque, *Slots, bool) void,
};

/// One stream's head: it absorbs the prompt's last row or the last window's first rows (a next token each), drafts.
pub const Draft = struct { slot: u32, prompt: bool, follow: []const u32, depth: u32, sampling: ?lanes.Sampling = null };

pub const Slot = struct {
    s: st.State,
    held: Ref, // u32 [max_rows]: the head's drafts for the next window
    last: Ref, // bf16 [hidden]: the prompt's last row, the head's first input
    used: bool = false,
    mtp: bool = false, // the head follows this stream (it drafts)
    held_n: u32 = 0,
    prompt_len: u32 = 0,
    prompt_tokens: []u32 = &.{}, // owned while a prompt fills: another stream may replace the shared ID scratch
    row0: u32 = 0, // the last window's first row
    rows: u32 = 0, // the last window's rows until a keep settles them (0: settled)
    width: u32 = 0, // the last window's rows
    seen: u64 = 0, // the window that last ran this slot's rows
    region: ?pool_mod.Region = null, // pooled: this stream's share of the MLA pool (pool.zig)
};

pub const Slots = struct {
    gpa: std.mem.Allocator,
    e: *Engine,
    slots: []Slot,
    snaps: std.AutoHashMapUnmanaged(u32, *snapshot.Snap) = .empty, // kept prompt states by id (a pair's ranks agree)
    next_snap: u32 = 1,
    uses: u64 = 0, // the clock kept states' use stamps come from
    disk: @import("learned_pair.zig").State = .{},
    learned: ?[:0]const u8 = null, // --learn: this Mac's learned-state directory (rank 1 names its files in it)
    rows: Ref, // bf16 [max_rows, hidden]: the rows every stream's head absorbs, gathered
    ids: Ref, // u32 [max_rows]: their next tokens
    lasts: Ref, // bf16 [max_rows, hidden]: each drafting stream's last absorbed row (m_x), gathered
    picks: Ref, // u32 [max_rows]: a draft level's picks, a stream each
    open: ?Open = null, // keeps and drafts encode here; the next window commits them with its forward
    windows: u64 = 0,
    follow: ?Follow = null, // the drafter's same-buffer pass behind each verify window
    prof: ?*rp.Prof = null, // GLM_ROUND_PROF=1: windows and host phases by shape, summarized when streams end
    log: bool = false, // GLM_WINDOWS=1: each window's streams, rows, GPU time and the GPU's idle gap before it
    last_end: f64 = 0,
    last_ret: u64 = 0, // when the last window's wait returned (host clock ticks)
    ahead: [2]f64 = .{ 0, 0 }, // the last launch's GPU start and end (0: none)
    launched: ?mtl.CommandBuffer = null, // keeps and drafts committed ahead: the window after them encodes while they run
    digest: u64 = 0, // the last window's picks hashed: a pair's ranks compare theirs
    grow: ?kept_mod.Grow = null, // the prompt cache's leave to make a resident state whole before its slot writes below it
    expire: ?kept_mod.Expire = null, // invalidates lookup immediately; destruction waits for the host's safe boundary
    borrowed: ?kept_mod.Borrowed = null, // a lookup still restoring this state: eviction spares it while anything else fits
    ring: Ref, // u32 [ring_len]: tokens by handle, a queued round's input read from its slot on the GPU
    ring_at: u32 = 0,
    ring_cb: [ring_len]?mtl.CommandBuffer = @splat(null), // the queued round writing each slot (retained) until read
    fence: ?Fence = null, // orders queued rounds on the GPU
    pool: ?pool_mod.Pool = null, // one Mac: the streams share the engine's MLA caches (GLM_POOL=0: a window each)
    masks: ?Masks = null, // structured output's bits: a window's rows and a first token's, made at the first grammar

    const Open = struct { pass: Pass, pool: mtl.objc.Pool };
    const draftDraws = slots_drafts.draftDraws;
    /// `n` slots: the engine's caches first (no generate while they serve), the rest sharing its projections.
    pub fn init(gpa: std.mem.Allocator, e: *Engine, n: u32) !Slots {
        const slots = try gpa.alloc(Slot, @max(n, 1));
        errdefer gpa.free(slots);
        for (slots, 0..) |*slot, i| slot.* = .{
            .s = if (i == 0) e.s else try st.initState(&e.arena, &e.c, if (pool_mod.on(e)) 0 else e.s.cap, &e.s),
            .held = try e.arena.buffer(st.max_rows * 4),
            .last = try e.arena.buffer(@as(usize, e.c.hidden) * 2),
        };
        const prof = try rp.fromEnvironment(gpa);
        errdefer rp.destroy(prof, gpa);
        const plane = @as(usize, st.max_rows) * e.c.hidden * 2;
        var sl: Slots = .{ .gpa = gpa, .e = e, .slots = slots, .prof = prof, .log = platform.c.getenv("GLM_WINDOWS") != null, .rows = try e.arena.buffer(plane), .ids = try e.arena.buffer(st.max_rows * 4), .lasts = try e.arena.buffer(plane), .picks = try e.arena.buffer(st.max_rows * 4), .ring = try e.arena.buffer(ring_len * 4) };
        if (pool_mod.on(e)) pool_mod.setUp(&sl);
        return sl;
    }

    pub fn deinit(sl: *Slots, gpa: std.mem.Allocator) void {
        sl.land() catch {};
        sl.e.sync() catch {}; // logged; the slots' memory goes either way at close
        rp.report(sl.prof);
        rp.destroy(sl.prof, gpa);
        sl.dropRing();
        if (sl.fence) |f| f.deinit();
        if (sl.masks) |*m| m.deinit();
        var it = sl.snaps.valueIterator();
        while (it.next()) |snap| kept_mod.freeSnap(gpa, snap.*);
        sl.snaps.deinit(gpa);
        for (sl.slots) |slot| gpa.free(slot.prompt_tokens);
        gpa.free(sl.slots);
    }

    pub const save = kept_mod.save;
    pub const restore = kept_mod.restore;
    pub const usable = kept_mod.usable;
    pub const probe = kept_mod.probe;
    pub const writeSnap = kept_mod.writeSnap;
    pub const readSnap = kept_mod.readSnap;
    pub const blank = kept_mod.blank;
    pub const drop = kept_mod.drop;
    pub const pick = kept_mod.pick;
    pub const copyOut = kept_mod.copyOut;
    pub const copyIds = kept_mod.copyIds;

    /// Prompt states stay resident (their MLA prefixes in their slots) unless learned ones go to files.
    pub fn resident(sl: *const Slots) bool {
        return sl.learned == null;
    }

    pub fn ctx(sl: *Slots, slot: *Slot) fwd.Ctx {
        var x = sl.e.ctx();
        x.s = &slot.s;
        return x;
    }

    /// The open command buffer's encoder; its autorelease pool stays pushed until `flush` (one thread drives them).
    fn encoder(sl: *Slots) *Pass {
        if (sl.open == null) {
            const pool = mtl.objc.Pool.push();
            const b = sl.e.begin();
            if (sl.launched != null) sl.fence.?.wait(b.enc);
            sl.open = .{ .pass = b, .pool = pool };
        }
        return &sl.open.?.pass;
    }

    /// Commit the open command buffer and wait for it (and for work committed ahead of it).
    pub fn flush(sl: *Slots) !void {
        return sl.flushBy(false, null);
    }

    /// The open buffer committed without a wait, ahead of a drafter that reads what it wrote; the next one reaps it.
    pub fn commitAhead(sl: *Slots) !void {
        try sl.launch();
    }

    /// flush; `spin`: the host spins on the buffer's status (Engine.finishBy).
    fn flushBy(sl: *Slots, spin: bool, boundary: ?mtl.resident.trace.Kind) !void {
        const o = sl.open orelse return sl.land();
        sl.open = null;
        defer o.pool.pop();
        if (sl.e.ep != null) {
            // Encoding overlaps the drafts, but a failed draft must never be a GPU dependency of this buffer.
            errdefer o.pass.enc.end();
            try sl.land();
            try sl.e.checkPair();
        }
        const done = sl.e.finishBoundary(o.pass.cb, o.pass.enc, spin, boundary);
        try sl.land();
        return done;
    }

    /// The open buffer's keeps and drafts committed now, ordered before the next buffer by the fence.
    fn launch(sl: *Slots) !void {
        const o = sl.open orelse return;
        try sl.land();
        if (sl.fence == null) sl.fence = try Fence.init(sl.e.device);
        sl.open = null;
        defer o.pool.pop();
        sl.fence.?.update(o.pass.enc);
        o.pass.enc.end();
        o.pass.cb.commit();
        if (sl.e.ep) |ep| ep.submit();
        sl.launched = o.pass.cb.retain();
    }

    /// Work committed ahead, finished: its GPU span kept for the window log, its failure returned.
    fn land(sl: *Slots) !void {
        const cb = sl.launched orelse return;
        sl.launched = null;
        defer cb.release();
        cb.wait();
        sl.ahead = .{ cb.gpuStart(), cb.gpuEnd() };
        if (cb.failure()) |msg| {
            std.log.err("glm: keeps and drafts committed ahead failed: {s}", .{msg});
            if (sl.e.ep) |ep| ep.gpuFailed();
            return error.GpuFailed;
        }
        try sl.e.checkPair();
    }

    /// Slot `i`'s cache length once its last window settles (a window no keep has settled keeps every row).
    pub fn length(sl: *const Slots, i: u32) u32 {
        const slot = &sl.slots[i];
        return slot.s.pos + slot.rows;
    }

    pub fn slotAt(sl: *Slots, i: u32) !*Slot {
        if (i >= sl.slots.len or !sl.slots[i].used) return error.SlotOutOfStep;
        return &sl.slots[i];
    }

    /// A new stream in slot `i`: its prompt into the engine's prompt ids, its caches cleared.
    pub fn begin(sl: *Slots, i: u32, prompt: []const u32, drafts: bool) !void {
        if (i >= sl.slots.len or sl.slots[i].used) return error.SlotOutOfStep;
        if (prompt.len == 0 or prompt.len + st.max_rows + 1 > pool_mod.capacity(sl)) return error.ContextFull;
        for (prompt) |t| if (t >= sl.e.c.vocab) return error.TokenOutsideVocabulary; // the embed reads w[id] unchecked
        const least: u32 = @intCast(prompt.len + st.max_rows + 1);
        if (sl.pool != null and sl.slots[i].region == null) try pool_mod.reserve(sl, i, least, null);
        if (prompt.len + st.max_rows + 1 > sl.slots[i].s.cap) return error.ContextFull;
        const tokens = try sl.gpa.dupe(u32, prompt);
        errdefer sl.gpa.free(tokens);
        sl.settleAll(); // the prompt pass overwrites the projections a window's keep replays
        try sl.flush();
        try sl.e.sync();
        sl.dropRing(); // a released stream's last queued round, finished and never read
        const slot = &sl.slots[i];
        slot.s.reset();
        slot.used = true;
        slot.mtp = drafts and sl.e.hasMtp();
        slot.held_n = 0;
        slot.rows = 0;
        slot.prompt_len = @intCast(prompt.len);
        slot.prompt_tokens = tokens;
    }

    /// The rows the prompt chunk at `at` takes up to `end` (a planned start or the prompt's end): generate's split.
    pub fn chunkRows(sl: *const Slots, at: u32, end: u32) u32 {
        const left = end - at;
        const chunked = sl.e.pr != null and left > st.max_rows;
        return @min(if (chunked) sl.e.chunk_rows else st.max_rows, left);
    }

    /// Prompt rows [at, at + n) of slot `i`; `draws` rules a pass row, the first reply token's rule.
    pub fn chunk(sl: *Slots, i: u32, at: u32, n: u32, draws: ?*const fwd.Draws) !void {
        const e = sl.e;
        const slot = try sl.slotAt(i);
        const P = slot.prompt_len;
        if (n == 0 or at != slot.s.pos or at + n > P or n > @max(e.chunk_rows, st.max_rows)) return error.ChunkOutOfStep;
        kept_mod.overwrite(sl, i, at); // what the backend did not copy out goes stale
        const D = e.c.hidden;
        const last = at + n == P;
        const absorb = if (last) n - 1 else n;
        try @import("prompt_input.zig").prepare(PromptInput{ .sl = sl }, slot.prompt_tokens, at, n);
        const pool = mtl.objc.Pool.push();
        defer pool.pop();
        var x = sl.ctx(slot);
        x.inject = if (e.vision) |v| v.injected(i) else null; // an image prompt's rows over its placeholders (slot_images.zig)
        if (draws) |d| x.draws = d; // the head's one output row reads rule row 0, keyed at the prompt's length
        var b = e.begin();
        const ids = e.prompt_ids.at(@as(usize, at) * 4);
        const next = e.prompt_ids.at(@as(usize, at + 1) * 4);
        if (e.pr != null and n > st.max_rows) {
            const pr = &e.pr.?;
            var px = x;
            px.sc = &pr.streams;
            prompt_mod.backbone(pr, &px, &b, ids, n, at);
            fwd.flipKda(&x);
            if (last) Engine.copyRow(&x, b.enc, pr.streams.hidden.at(@as(usize, n - 1) * D * 2), slot.last, D);
            if (slot.mtp and absorb > 0) prompt_mod.mtp(pr, &px, b.enc, pr.streams.hidden, next, absorb, at);
        } else {
            fwd.backbone(&x, &b, ids, n, at);
            fwd.flipKda(&x);
            if (last) Engine.copyRow(&x, b.enc, e.sc.hidden.at(@as(usize, n - 1) * D * 2), slot.last, D);
            if (slot.mtp and absorb > 0) mtp.absorb(&x, b.enc, e.sc.hidden, next, absorb, at);
        }
        if (slot.mtp and absorb > 0) slot.s.mtp_pos = at + absorb;
        if (last) fwd.head(&x, &b, slot.last, e.sc.logits, e.sc.picks, 1);
        try e.finish(b.cb, b.enc);
        slot.s.pos = at + n; // the pass stands here: a snapshot of it is this prefix's state
        if (last) {
            sl.gpa.free(slot.prompt_tokens);
            slot.prompt_tokens = &.{};
        }
    }

    const PromptInput = struct {
        sl: *Slots,
        pub fn settle(p: @This()) void {
            p.sl.settleAll();
        }
        pub fn flush(p: @This()) !void {
            try p.sl.flush();
        }
        pub fn stage(p: @This(), at: u32, tokens: []const u32) void {
            @memcpy(Engine.u32s(p.sl.e.prompt_ids.at(@as(usize, at) * 4), tokens.len), tokens);
        }
    };

    /// One forward over every window, each stream's rows against its own caches; `draws` rules its rows.
    pub fn window(sl: *Slots, wins: []const Win, draws: ?*const fwd.Draws) !void {
        const e = sl.e;
        var segs: [st.max_rows]fwd.Seg = undefined;
        if (wins.len == 0 or wins.len > segs.len) return error.WindowOutOfStep;
        const masks = try slot_masks.stage(sl, wins);
        const t_in = platform.c.mach_absolute_time();
        sl.settleAll();
        try sl.launch(); // the GPU runs the keeps and drafts while the window encodes
        const ids = Engine.u32s(e.sc.ids, st.max_rows);
        var x = e.ctx();
        if (draws) |d| x.draws = d; // each row's rule is its stream's, keyed at its own position
        const pass = sl.encoder();
        var total: u32 = 0;
        for (wins, segs[0..wins.len], 0..) |w, *g, wi| {
            const slot = try sl.slotAt(w.slot);
            const rows: u32 = 1 + w.held + @as(u32, @intCast(w.tokens.len));
            for (wins[0..wi]) |o| if (o.slot == w.slot) return error.WindowOutOfStep;
            if (w.held > slot.held_n or total + rows > st.max_rows or slot.s.pos + rows + 1 > slot.s.cap) return error.WindowOutOfStep;
            ids[total] = w.pending;
            @memcpy(ids[total + 1 + w.held ..][0..w.tokens.len], w.tokens);
            if (w.held > 0) copyWords(&x, pass.enc, slot.held, e.sc.ids.at(@as(usize, total + 1) * 4), w.held);
            g.* = .{ .s = &slot.s, .row0 = total, .rows = rows, .pos = slot.s.pos };
            slot.row0 = total;
            slot.rows = rows;
            slot.width = rows;
            total += rows;
        }
        x.s = segs[0].s;
        x.segs = segs[0..wins.len];
        x.masks = masks;
        fwd.backbone(&x, pass, e.sc.ids, total, segs[0].pos);
        fwd.head(&x, pass, e.sc.hidden, e.sc.logits, e.sc.picks, total);
        if (sl.follow) |f| f.encode(f.ctx, sl, sl.open.?.pass.cb, pass.enc, wins);
        sl.ahead = .{ 0, 0 };
        const waited = sl.flushBy(true, null);
        if (sl.follow) |f| f.land(f.ctx, sl, if (waited) |_| true else |_| false);
        try waited;
        const ret = platform.c.mach_absolute_time();
        if (sl.log) {
            const first = if (sl.ahead[1] > 0) sl.ahead[0] else e.gpu[0];
            // start: commit to GPU start; seen: GPU end to the host seeing it (GPU times are host-clock seconds)
            const s_of = @as(f64, @floatFromInt(e.committed)) / 24e6;
            std.log.info("glm window: streams {d} rows {d} gpu {d:.2} ms gap {d:.2} ms ahead {d:.2} join {d:.3} host {d:.2} encode {d:.2} ms start {d:.3} seen {d:.3} ms", .{ wins.len, total, (e.gpu[1] - e.gpu[0]) * 1e3, (first - sl.last_end) * 1e3, (sl.ahead[1] - sl.ahead[0]) * 1e3, if (sl.ahead[1] > 0) (e.gpu[0] - sl.ahead[1]) * 1e3 else 0, @as(f64, @floatFromInt(t_in -| sl.last_ret)) / 24e3, @as(f64, @floatFromInt(e.committed - t_in)) / 24e3, (e.gpu[0] - s_of) * 1e3, (@as(f64, @floatFromInt(ret)) / 24e6 - e.gpu[1]) * 1e3 });
        }
        if (sl.prof) |p| rp.window(p, .{ .rows = total, .streams = @intCast(wins.len), .drafted = rp.draftedRows(wins), .t_in = t_in, .committed = e.committed, .ret = ret, .gpu = e.gpu, .ahead = sl.ahead, .last_end = sl.last_end });
        sl.last_ret = ret;
        sl.last_end = e.gpu[1];
        sl.windows += 1;
        for (wins) |w| sl.slots[w.slot].seen = sl.windows;
        sl.digest = std.hash.Wyhash.hash(sl.windows, std.mem.sliceAsBytes(Engine.u32s(e.sc.picks, total)));
    }

    /// Slot `i`'s first token drawn again from its prompt's last row, among `mask`'s allowed tokens.
    pub fn firstMasked(sl: *Slots, i: u32, mask: []const u32, draws: ?*const fwd.Draws) !u32 {
        return slot_masks.firstMasked(sl, i, mask, draws);
    }

    /// Slot `i`'s first `out.len` held drafts as host tokens: the open buffer's drafts land first.
    pub fn heldTokens(sl: *Slots, i: u32, out: []u32) !void {
        return slot_masks.heldTokens(sl, i, out);
    }

    /// A handle for host token `t`: its ring slot.
    pub fn ringPut(sl: *Slots, t: u32) u32 {
        const h = sl.ring_at;
        sl.ring_at = (h + 1) % ring_len;
        Engine.u32s(sl.ring, ring_len)[h] = t;
        return h;
    }

    /// Handle `h`'s token, once the round writing it has finished.
    pub fn ringGet(sl: *Slots, h: u32) !u32 {
        if (h >= ring_len) return error.HandleOutOfStep;
        if (sl.ring_cb[h]) |cb| {
            sl.ring_cb[h] = null;
            defer mtl.objc.release(cb.id);
            cb.wait();
            sl.e.gpu = .{ cb.gpuStart(), cb.gpuEnd() };
            if (cb.failure()) |msg| {
                sl.e.event.set(sl.e.ev); // a failed buffer may never signal: the next one must not wait on it
                std.log.err("glm: a queued round failed: {s}", .{msg});
                if (sl.e.ep) |ep| ep.gpuFailed();
                return error.GpuFailed;
            }
        }
        try sl.e.checkPair();
        return Engine.u32s(sl.ring, ring_len)[h];
    }

    /// Queued rounds the host will not read (their work done): their command buffers let go.
    fn dropRing(sl: *Slots) void {
        for (&sl.ring_cb) |*cb| if (cb.*) |c| {
            c.wait();
            mtl.objc.release(c.id);
            cb.* = null;
        };
    }

    /// Slot `i`'s next row queued ahead: its token from `from`, the row before settled; `sampling` arms its keyed draw.
    pub fn queueRound(sl: *Slots, i: u32, from: u32, sampling: ?lanes.Sampling) !u32 {
        const e = sl.e;
        const slot = try sl.slotAt(i);
        if (from >= ring_len) return error.HandleOutOfStep;
        if (slot.rows > 0) sl.settle(slot, slot.rows);
        try sl.flush();
        if (slot.s.pos + 2 > slot.s.cap) return error.ContextFull;
        if (sl.fence == null) sl.fence = try Fence.init(e.device);
        const fence = sl.fence.?;
        const to = sl.ring_at;
        if (sl.ring_cb[to] != null) return error.HandleOutOfStep; // a round 64 handles back is still unread
        sl.ring_at = (to + 1) % ring_len;
        const pool = mtl.objc.Pool.push();
        defer pool.pop();
        const cb = e.queue.commandBuffer();
        var pass: Pass = .{ .cb = cb, .enc = cb.compute(.serial) };
        fence.wait(pass.enc); // after the round queued before it; synchronous work has finished before this is encoded
        var x = sl.ctx(slot);
        const draws = @import("draw_rule.zig").promptDraws(sampling, slot.s.pos + 1, e.c.vocab);
        x.draws = &draws;
        copyWords(&x, pass.enc, sl.ring.at(@as(usize, from) * 4), e.sc.ids, 1);
        fwd.backbone(&x, &pass, e.sc.ids, 1, slot.s.pos);
        fwd.head(&x, &pass, e.sc.hidden, e.sc.logits, sl.ring.at(@as(usize, to) * 4), 1);
        fence.update(pass.enc);
        pass.enc.end();
        e.ev += 1;
        cb.signal(e.event, e.ev); // a synchronous window after it waits for this
        cb.commit();
        if (e.ep) |ep| ep.submit();
        sl.ring_cb[to] = .{ .id = mtl.objc.retain(cb.id) };
        slot.row0 = 0;
        slot.rows = 1;
        slot.width = 1;
        if (sl.prof) |p| p.queued += 1;
        sl.windows += 1;
        slot.seen = sl.windows;
        return to;
    }

    /// The last window's first `kept` rows of slot `i` stay in its caches.
    pub fn keep(sl: *Slots, i: u32, kept: u32) !void {
        const slot = try sl.slotAt(i);
        if (slot.rows == 0 or kept == 0 or kept > slot.rows) return error.KeepOutOfStep;
        if (sl.prof) |p| rp.kept(p, kept, slot.rows);
        sl.settle(slot, kept);
    }

    /// A slot's last window settled at its first `kept` rows: rejected rows replayed out of its KDA states, flipped.
    fn settle(sl: *Slots, slot: *Slot, kept: u32) void {
        var x = sl.ctx(slot);
        if (kept < slot.rows) fwd.keepKdaAt(&x, sl.encoder().enc, slot.row0, slot.rows, kept);
        fwd.flipKda(&x);
        slot.s.pos += kept;
        slot.rows = 0;
    }

    /// Every window no keep settled kept all its rows.
    pub fn settleAll(sl: *Slots) void {
        for (sl.slots) |*slot| if (slot.used and slot.rows > 0) sl.settle(slot, slot.rows);
    }

    /// Drafts every slot can take now: distinct streams with the head, at most 16 rows to absorb, each its own.
    pub fn checkDrafts(sl: *Slots, reqs: []const Draft) !void {
        var total: usize = 0;
        if (reqs.len == 0 or reqs.len > st.max_rows) return error.DraftOutOfStep;
        for (reqs, 0..) |r, k| {
            const slot = try sl.slotAt(r.slot);
            const n = r.follow.len;
            if (!slot.mtp or n == 0 or r.depth >= st.max_rows or (r.prompt and n != 1)) return error.DraftOutOfStep;
            if (!r.prompt and (slot.seen != sl.windows or n > slot.width)) return error.DraftOutOfStep; // this window's
            for (reqs[0..k]) |o| if (o.slot == r.slot) return error.DraftOutOfStep;
            total += n;
        }
        if (total > st.max_rows) return error.DraftOutOfStep;
    }

    /// Every stream's head at once: one absorb over all their rows, then a chained step a level for those drafting on.
    pub fn draftAll(sl: *Slots, reqs: []const Draft) !void {
        const e = sl.e;
        const D: usize = e.c.hidden;
        const direct = e.early_draft and reqs.len == 1;
        try sl.checkDrafts(reqs);
        var order: [st.max_rows]u32 = undefined; // deepest first: each level's streams are a prefix
        for (reqs, 0..) |r, k| {
            var at = k;
            while (at > 0 and reqs[order[at - 1]].depth < r.depth) : (at -= 1) order[at] = order[at - 1];
            order[at] = @intCast(k);
        }
        const ids = Engine.u32s(sl.ids, st.max_rows);
        var segs: [st.max_rows]fwd.Seg = undefined;
        var x = e.ctx();
        const pass = sl.encoder();
        var input = sl.rows;
        var row: u32 = 0;
        for (order[0..reqs.len], segs[0..reqs.len]) |k, *g| {
            const r = reqs[k];
            const slot = &sl.slots[r.slot];
            const n: u32 = @intCast(r.follow.len);
            const h = if (r.prompt) slot.last else e.sc.hidden.at(@as(usize, slot.row0) * D * 2);
            if (direct) input = h else copyWords(&x, pass.enc, h, sl.rows.at(row * D * 2), @intCast(n * D / 2));
            @memcpy(ids[row..][0..n], r.follow);
            g.* = .{ .s = &slot.s, .row0 = row, .rows = n, .pos = slot.s.mtp_pos };
            row += n;
        }
        x.s = segs[0].s;
        x.segs = segs[0..reqs.len];
        mtp.absorb(&x, pass.enc, input, sl.ids, row, 0); // every row's cache entries; only last rows go on to draft
        var drafting: u32 = 0;
        var solo_row: u32 = 0;
        var lasts: [st.max_rows]fwd.Seg = undefined;
        for (order[0..reqs.len], segs[0..reqs.len], 0..) |k, g, i| {
            const slot = &sl.slots[reqs[k].slot];
            slot.s.mtp_pos += g.rows;
            slot.held_n = reqs[k].depth;
            if (reqs[k].depth == 0) continue;
            const at_r = g.row0 + g.rows - 1;
            if (drafting == 0) solo_row = at_r;
            const at = at_r * D * 2;
            if (!direct or !x.q_normed) {
                copyWords(&x, pass.enc, e.sc.m_x.at(at), sl.lasts.at(i * D * 2), @intCast(D / 2));
                copyWords(&x, pass.enc, e.sc.m_xn.at(at), sl.rows.at(i * D * 2), @intCast(D / 2));
            }
            lasts[i] = .{ .s = &slot.s, .row0 = @intCast(i), .rows = 1, .pos = slot.s.mtp_pos - 1 };
            drafting += 1;
        }
        if (drafting == 0) {
            if (e.early_draft and sl.follow == null) try sl.launch();
            return;
        }
        x.s = lasts[0].s;
        x.segs = lasts[0..drafting];
        if (direct and drafting == 1 and x.q_normed) {
            const last = segs[0].row0 + segs[0].rows - 1;
            const at = @as(usize, last) * D * 2;
            var scratch = x.sc.*;
            scratch.qr = scratch.qr.at(@as(usize, last) * x.c.q_lora * 2);
            scratch.iw = scratch.iw.at(@as(usize, last) * x.c.i_heads * 2);
            var one = x;
            one.sc = &scratch;
            one.q_normed = true;
            mtp.finish(&one, pass, e.sc.m_x.at(at), e.sc.m_xn.at(at), 1, lasts[0].pos, false);
        } else if (drafting == 1 and e.c.xProj() % 2 == 0 and e.c.i_heads % 2 == 0 and e.c.q_lora % 2 == 0) {
            if (solo_row == 0) {
                mtp.finish(&x, pass, e.sc.m_x, e.sc.m_xn, 1, 0, false);
            } else {
                const iw_row = @as(usize, solo_row) * e.c.i_heads * 2;
                copyWords(&x, pass.enc, e.sc.iw.at(iw_row), e.sc.iw, @intCast(e.c.i_heads / 2));
                if (x.q_normed) {
                    const qr_row = @as(usize, solo_row) * e.c.q_lora * 2;
                    copyWords(&x, pass.enc, e.sc.qr.at(qr_row), e.sc.qr, @intCast(e.c.q_lora / 2));
                } else {
                    const xp_row = @as(usize, solo_row) * e.c.xProj() * 2;
                    copyWords(&x, pass.enc, e.sc.xp.at(xp_row), e.sc.xp, @intCast(e.c.xProj() / 2));
                }
                mtp.finish(&x, pass, sl.lasts, sl.rows, 1, 0, false);
            }
        } else mtp.finish(&x, pass, sl.lasts, sl.rows, drafting, 0, true);
        var y = e.ctx();
        var dd: fwd.Draws = .{};
        y.draft_draws = sl.draftDraws(&dd, order[0..drafting], reqs, 0);
        mtp.drafts(&y, pass, e.sc.m_x, drafting, sl.picks);
        sl.hold(pass.enc, order[0..drafting], reqs, 0);
        var level: u32 = 1;
        while (true) : (level += 1) {
            var n: u32 = 0; // the streams drafting past this level: a prefix of `order`
            while (n < drafting and reqs[order[n]].depth > level) : (n += 1) {
                const slot = &sl.slots[reqs[order[n]].slot];
                segs[n] = .{ .s = &slot.s, .row0 = n, .rows = 1, .pos = slot.s.mtp_pos + level - 1 };
            }
            if (n == 0) break;
            x.s = segs[0].s;
            x.segs = segs[0..n];
            mtp.layer(&x, pass, e.sc.m_x, sl.picks, n, 0); // the level before's outputs, a prefix
            y.draft_draws = sl.draftDraws(&dd, order[0..n], reqs, level);
            mtp.drafts(&y, pass, e.sc.m_x, n, sl.picks);
            sl.hold(pass.enc, order[0..n], reqs, level);
        }
        if (e.early_draft and sl.follow == null) try sl.launch();
    }

    /// Level `level`'s picks (one a stream, in `order`) into each stream's held drafts.
    fn hold(sl: *Slots, enc: mtl.ComputeEncoder, order: []const u32, reqs: []const Draft, level: u32) void {
        const x = sl.e.ctx();
        for (order, 0..) |k, i| copyWords(&x, enc, sl.picks.at(i * 4), sl.slots[reqs[k].slot].held.at(level * 4), 1);
    }

    /// The stream in slot `i` left; once every slot is free, pending work commits on this thread (its pool's owner).
    pub fn release(sl: *Slots, i: u32) void {
        if (i >= sl.slots.len) return;
        const slot = &sl.slots[i];
        sl.gpa.free(slot.prompt_tokens);
        slot.prompt_tokens = &.{};
        slot.used = false;
        slot.rows = 0;
        slot.held_n = 0;
        if (sl.pool != null) pool_mod.leave(sl, i);
        for (sl.slots) |s| if (s.used) return;
        rp.report(sl.prof);
        sl.flushBy(false, .release) catch |err| std.log.err("glm: the slots' last command buffer failed: {s}", .{@errorName(err)});
    }
    pub const warmServedMtp = warmup.warmServedMtp;
};

/// `n` u32 words from `src` to `dst` on the GPU.
fn copyWords(x: *const fwd.Ctx, enc: mtl.ComputeEncoder, src: Ref, dst: Ref, n: u32) void {
    enc.setPipeline(x.k.copy_u32);
    enc.setBuffer(src.buf, src.off, 0);
    enc.setBuffer(dst.buf, dst.off, 1);
    enc.setValue(n, 2);
    enc.dispatchThreads(mtl.Size.of(n, 1, 1), mtl.Size.of(32, 1, 1));
}
