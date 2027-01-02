//! Serial submission, one owner per cache slot. A shared forward retains each lane's rows until the scheduler keeps it.
const std = @import("std");
const lanes = @import("lanes");
const be = lanes.backend;
const serve = @import("hip_serve");
const pc = @import("engine_api").prompt_cache;
const host = @import("host.zig");
const c = host.config;
const plan = host.plan;
const abi = host.abi;
const Engine = @import("engine.zig").Engine;
const width = @import("forward.zig").hidden_bytes;
const mtp = @import("mtp.zig");
const snap = @import("snap.zig");
const Stream = lanes.Stream;
const words = (c.vocab + 31) / 32;

/// Skip a vector only when no element beats the running winner. Resolve every contender in token order.
fn greedy(logits: []const f32) u32 {
    const n = 16;
    const V = @Vector(n, f32);
    var best: f32 = -std.math.inf(f32);
    var id: u32 = 0;
    var start: usize = 0;
    while (start + n <= logits.len) : (start += n) {
        const v: V = logits[start..][0..n].*;
        if (!@reduce(.Or, v > @as(V, @splat(best)))) continue;
        const pick = lanes.gpu_full.greedy(logits[start..][0..n]);
        id = @intCast(start + pick);
        best = logits[id];
    }
    if (start < logits.len) {
        const i = start + lanes.gpu_full.greedy(logits[start..]);
        if (logits[i] > best) return @intCast(i);
    }
    return id;
}

const Verify = struct {
    start: u32 = 0,
    first: usize = 0,
    rows: u32 = 0,
    ids: [abi.log_rows]u32 = undefined,
    parents: [abi.log_rows]i32 = undefined,
    kept: [abi.log_rows]u32 = undefined,
    kept_len: usize = 0,
    pending: bool = false,
    drafted: bool = false,

    pub fn checkPath(v: *const Verify, path: []const u32) !void {
        if (path.len == 0 or path.len > v.rows) return error.InvalidPath;
        var parent: i32 = -1;
        for (path) |row| {
            if (row >= v.rows or v.parents[row] != parent) return error.InvalidPath;
            parent = @intCast(row);
        }
    }

    pub fn samePath(v: *const Verify, path: []const u32) bool {
        return std.mem.eql(u32, v.kept[0..v.kept_len], path);
    }

    pub fn remember(v: *Verify, path: []const u32) void {
        v.kept_len = path.len;
        @memcpy(v.kept[0..path.len], path);
    }
};

pub const Slot = struct {
    id: u32,
    owner: ?*Stream = null,
    logits: []f32,
    last: [width]u8 = undefined,
    hidden: [abi.log_rows][width]u8 = undefined,
    head: mtp.Head = .{},
    verify: Verify = .{},
    canonical_prefix: bool = true, // a cut inside an earlier batch also affects every later snapshot
};

pub const Hip = struct {
    e: *Engine,
    slots: []Slot,
    memory: []f32,
    values: []f32,
    scored: []f32,
    next_logits: []f32,
    draws: serve.backend.Drawn = .{},
    store: pc.Store,
    disk_facts: [host.disk.facts(false).len + 3]u64 = undefined,

    pub fn init(e: *Engine) !*Hip {
        const a = e.gpa;
        const h = try a.create(Hip);
        errdefer a.destroy(h);
        const n = e.cache.layout.streams;
        const slots = try a.alloc(Slot, n);
        errdefer a.free(slots);
        const memory = try a.alloc(f32, (n + 2 + e.rows()) * c.vocab);
        for (slots, 0..) |*slot, i| slot.* = .{ .id = @intCast(i), .logits = memory[i * c.vocab ..][0..c.vocab] };
        h.* = .{
            .e = e,
            .slots = slots,
            .memory = memory,
            .values = memory[n * c.vocab ..][0..c.vocab],
            .next_logits = memory[(n + 1) * c.vocab ..][0..c.vocab],
            .scored = memory[(n + 2) * c.vocab ..],
            .store = snap.init(h, e),
        };
        return h;
    }

    pub fn deinit(h: *Hip) void {
        const a = h.e.gpa;
        const disk = h.store.disk;
        h.store.deinit();
        if (disk) |r| r.deinit();
        a.free(h.memory);
        a.free(h.slots);
        a.destroy(h);
    }

    pub fn backend(h: *Hip) be.Backend {
        return .{ .ptr = h, .keep_full_lone = true, .chunk_invariant = false, .vtable = &.{
            .prefill = prefill,
            .prefill_step = step,
            .cancel_prefill = cancelPrefill,
            .reports_fill = true,
            .first = first,
            .first_masked = firstMasked,
            .queue = queue,
            .read = read,
            .verify = verify,
            .keep = keep,
            .draft = draft,
            .tree = treeFn,
            .held = held,
            .release = release,
        } };
    }

    pub fn facts(h: *const Hip) lanes.Model {
        const e = h.e;
        const costs = &e.costs;
        const depth = @min(e.depth, e.context() -| 1);
        return .{
            .exact_width = @min(e.context(), abi.log_rows),
            .batch_rows = e.rows(),
            .hidden_rows = true,
            .max_streams = e.cache.layout.streams,
            .streams_exact = true,
            .shared_trees = false,
            .shared_heads = h.slots.len > 1 and costs.shareds != 0,
            .mtp = depth > 0,
            .speculate = depth > 0,
            .speculate_early = false,
            .drafts = depth,
            .window_costs = costs.window[0..costs.windows],
            .shared_costs = costs.shared[0..costs.shareds],
            .mtp_step_ms = costs.step_ms,
            .draft_step_ms = costs.step_ms,
        };
    }

    pub fn offer(h: *Hip) serve.Offer {
        return snap.offer(h);
    }

    pub fn of(ptr: *anyopaque) *Hip {
        return @ptrCast(@alignCast(ptr));
    }

    pub fn find(h: *Hip, s: *Stream) !*Slot {
        for (h.slots) |*slot| if (slot.owner == s) return slot;
        return error.UnknownStream;
    }

    fn acquire(h: *Hip, s: *Stream) !*Slot {
        const e = h.e;
        if (s.prompt_len == 0 or s.prompt_len > e.context()) return error.ContextFull;
        if (s.images.len != 0 or s.audios.len != 0) return error.UnsupportedNemochonkInput;
        try Engine.tokens(s.prompt());
        for (h.slots) |*slot| {
            if (slot.owner != null) continue;
            try e.cache.reset(slot.id);
            slot.owner = s;
            errdefer slot.owner = null;
            slot.head = .{};
            slot.verify = .{};
            slot.canonical_prefix = true;
            s.cached = 0;
            s.reuse_failed = false;
            s.reuse_error = null;
            if (s.reuse.saved) |saved| {
                snap.restore(e, slot, saved, s) catch |err| {
                    s.reuse_failed = true;
                    s.reuse_error = err;
                    try e.cache.reset(slot.id);
                };
                s.cached = e.cache.streams[slot.id].pos;
            }
            s.fill_at.store(s.cached, .release);
            return slot;
        }
        return error.NoFreeStream;
    }

    fn release(ptr: *anyopaque, s: *Stream) void {
        const slot = of(ptr).find(s) catch return;
        slot.owner = null;
        slot.verify = .{};
        slot.head = .{};
    }

    fn prefill(ptr: *anyopaque, s: *Stream) !void {
        while (!try step(ptr, s, 0)) {}
    }

    fn cancelPrefill(ptr: *anyopaque, s: *Stream) !void {
        const h = of(ptr);
        const slot = h.find(s) catch return;
        s.keepInterruptedPrefill(h.e.cache.streams[slot.id].pos);
    }

    fn step(ptr: *anyopaque, s: *Stream, max_rows: u32) !bool {
        const h = of(ptr);
        const e = h.e;
        try e.ctx.makeCurrent();
        const slot = h.find(s) catch try h.acquire(s);
        const st = &e.cache.streams[slot.id];
        if (s.isCancelled()) {
            s.keepInterruptedPrefill(st.pos);
            return error.Cancelled;
        }
        if (slot.verify.pending or st.pos > s.prompt_len) return error.NemochonkPosition;
        const limit = if (max_rows == 0) e.chunk else @min(max_rows, e.chunk);
        var fill = try plan.Prefill.withMarks(st.pos, @intCast(s.prompt_len), e.context(), limit, s.chunks, s.reuse.marks, st.kept);
        const part = fill.next() orelse return true;
        if (slot.canonical_prefix and s.reuse.hook != null) {
            for (s.reuse.marks) |at| {
                if (at <= part.start) continue;
                if (at >= part.start + part.rows) break;
                try interior(e, slot, s, at);
            }
        }
        try advance(e, slot, s, part);
        slot.canonical_prefix = slot.canonical_prefix and plan.snapshotBoundary(st.pos, @intCast(s.prompt_len), e.chunk);
        lanes.prefill_widths.completed(e.gpa, s, part.rows);
        s.fill_at.store(st.pos, .release);
        if (slot.canonical_prefix and fill.atMark())
            if (s.reuse.hook) |hook| hook.at(hook.ptr, s, st.pos);
        return part.is_final;
    }

    /// Capture an interior mark separately, then rewind GDP and cursors before overwriting the appended rows.
    fn interior(e: *Engine, slot: *Slot, s: *Stream, at: u32) !void {
        const hook = s.reuse.hook.?;
        const st = &e.cache.streams[slot.id];
        const before = st.*;
        const head = slot.head;
        var last: [width]u8 = undefined;
        if (before.pos != 0) last = slot.last;
        const backup = try e.gpa.alloc(u8, if (before.pos == 0) 0 else host.disk.recurrent_bytes);
        defer e.gpa.free(backup);
        if (before.pos != 0) try host.disk.recurrent(&e.cache, slot.id, backup, true);
        var cut = try plan.Prefill.init(before.pos, @intCast(s.prompt_len), e.context(), at - before.pos, &.{}, before.kept);
        try advance(e, slot, s, cut.next().?);
        if (st.pos != at) return error.NotAtMark;
        hook.at(hook.ptr, s, at);
        if (before.pos == 0)
            try e.cache.reset(slot.id)
        else
            try host.disk.recurrent(&e.cache, slot.id, backup, false);
        st.* = before;
        slot.head = head;
        if (before.pos != 0) slot.last = last;
    }

    fn advance(e: *Engine, slot: *Slot, s: *Stream, part: plan.Prefill.Part) !void {
        const st = &e.cache.streams[slot.id];
        var mr: [plan.prompt_rows]abi.DsaRow = undefined;
        const input = try part.inputs(s.prompt(), slot.id, if (e.depth > 0) st.mtp_pos else null, &mr);
        if (input.bridge != null) try slot.head.pair(e, slot, input.target_ids[0]);
        try e.target(&.{.{ .slot = slot.id, .rows = part.rows }}, input.target_ids, null, 1);
        // Keep the last logits at each cut for cancellation, exact prefix hits and keyed sampling.
        try e.readLogits(slot.logits);
        try e.readHidden(part.rows - 1, &slot.last);
        if (input.mtp_ids.len > 0) {
            try e.predict(slot.id, part.start, input.mtp_ids, try e.work.ref(.h_final), false);
            st.mtp_pos = part.start + @as(u32, @intCast(input.mtp_ids.len));
            slot.head.paired = input.mtp_ids[input.mtp_ids.len - 1];
        }
        try st.commit(part.rows, e.context());
    }

    fn draw(h: *Hip, s: *Stream, logits: []const f32, position: u64, mask: []const u32) !u32 {
        if (mask.len != 0 and mask.len != words) return error.InvalidMask;
        if (mask.len == 0 and lanes.gpu_full.activeSampling(s.sampling) == null) return greedy(logits);
        return lanes.gpu_full.sampleGreedyHost(f32, h.e.gpa, logits, h.values, s.sampling, null, position, mask);
    }

    fn first(ptr: *anyopaque, s: *Stream, position: u64) !u64 {
        return firstMasked(ptr, s, position, &.{});
    }

    fn firstMasked(ptr: *anyopaque, s: *Stream, position: u64, mask: []const u32) !u64 {
        const h = of(ptr);
        const slot = try h.find(s);
        const pos = h.e.cache.streams[slot.id].pos;
        if (slot.verify.pending or position != pos or pos < s.prompt_len) return error.NemochonkPosition;
        return h.draws.take(try h.draw(s, slot.logits, position, mask));
    }

    fn read(ptr: *anyopaque, handle: u64) !u32 {
        return of(ptr).draws.read(handle);
    }

    fn token(h: *Hip, feed: be.Feed) !u32 {
        return switch (feed) {
            .handle => |handle| h.draws.read(handle),
            .value => |value| value,
        };
    }

    fn queue(ptr: *anyopaque, s: *Stream, feed: be.Feed, position: u64) !u64 {
        const h = of(ptr);
        const e = h.e;
        const slot = try h.find(s);
        const st = &e.cache.streams[slot.id];
        if (slot.verify.pending or st.pos < s.prompt_len or st.pos + 1 != position) return error.NemochonkPosition;
        if (position > e.context()) return error.ContextFull;
        const id = try h.token(feed);
        try Engine.tokens(&.{id});
        try e.ctx.makeCurrent();
        try slot.head.pair(e, slot, id);
        try e.target(&.{.{ .slot = slot.id, .rows = 1 }}, &.{id}, null, 1);
        try e.readLogits(slot.logits);
        try e.readHidden(0, &slot.last);
        try st.commit(1, e.context());
        slot.verify = .{};
        slot.head.count = 0;
        return h.draws.take(try h.draw(s, slot.logits, position, &.{}));
    }

    fn verify(ptr: *anyopaque, windows: []const be.Window, out: []be.Verified) !void {
        const h = of(ptr);
        const e = h.e;
        if (windows.len == 0 or windows.len != out.len or windows.len > h.slots.len) return error.NemochonkWindow;
        for (h.slots) |*slot| if (slot.verify.pending) return error.NemochonkWindow;
        var slots: [c.max_streams]*Slot = undefined;
        var segs: [c.max_streams]plan.Segment = undefined;
        var ids: [abi.log_rows]u32 = undefined;
        var total: usize = 0;
        for (windows, out, 0..) |w, o, i| {
            const n = w.rows();
            const slot = try h.find(w.stream);
            const pos = e.cache.streams[slot.id].pos;
            if (n > e.rows() - total or n != w.positions.len or o.sampled.len != n or o.drafts.len != n - 1 or
                o.rows.len != 0 or w.early or w.held > slot.head.count or pos < w.stream.prompt_len or
                n > e.context() - pos) return error.NemochonkWindow;
            if (w.masks.len != 0 and w.masks.len != n * words) return error.InvalidMask;
            for (slots[0..i]) |earlier| if (slot == earlier) return error.NemochonkWindow;
            if (w.parents) |parents| {
                if (windows.len != 1 or parents.len != n or parents[0] != -1) return error.InvalidTree;
                for (parents[1..], 1..) |p, j| if (p < 0 or p >= j) return error.InvalidTree;
            }
            for (w.positions, 0..) |p, j| {
                const expected = if (w.parents != null and j != 0)
                    w.positions[@intCast(w.parents.?[j])] + 1
                else
                    @as(u64, pos) + j + 1;
                if (p != expected) return error.NemochonkPosition;
            }
            slots[i] = slot;
            segs[i] = .{ .slot = slot.id, .rows = @intCast(n), .commit = false };
            ids[total] = w.pending;
            @memcpy(ids[total + 1 ..][0..w.held], slot.head.held[0..w.held]);
            @memcpy(ids[total + 1 + w.held ..][0..w.tokens.len], w.tokens);
            total += n;
        }
        try Engine.tokens(ids[0..total]);
        try e.ctx.makeCurrent();
        for (slots[0..windows.len], windows) |slot, w| try slot.head.pair(e, slot, w.pending);
        try e.target(segs[0..windows.len], ids[0..total], windows[0].parents, @intCast(total));
        try e.readLogits(h.scored[0 .. total * c.vocab]);
        var at: usize = 0;
        for (windows, out, slots[0..windows.len]) |w, o, slot| {
            const n = w.rows();
            const st = &e.cache.streams[slot.id];
            // The verification kernel has replayed and materialized the previous round's kept GDP prefix.
            try st.commit(0, e.context());
            slot.verify = .{ .start = st.pos, .first = at, .rows = @intCast(n), .pending = true };
            @memcpy(slot.verify.ids[0..n], ids[at..][0..n]);
            for (slot.verify.parents[0..n], 0..) |*p, j|
                p.* = if (w.parents) |ps| ps[j] else @as(i32, @intCast(j)) - 1;
            try e.readHidden(at, std.mem.sliceAsBytes(slot.hidden[0..n]));
            @memcpy(o.drafts, ids[at + 1 ..][0 .. n - 1]);
            for (o.sampled, w.positions, 0..) |*sampled, pos, j| {
                const mask = if (w.masks.len != 0) w.masks[j * words ..][0..words] else &.{};
                sampled.* = try h.draw(w.stream, h.scored[(at + j) * c.vocab ..][0..c.vocab], pos, mask);
            }
            slot.head.count = 0;
            at += n;
        }
    }

    fn keep(ptr: *anyopaque, windows: []const be.Window, paths: []const []const u32) !void {
        const h = of(ptr);
        const e = h.e;
        if (paths.len == 0 or paths.len != windows.len or paths.len > h.slots.len) return error.NemochonkWindow;
        var next = e.cache.streams;
        var slots: [c.max_streams]*Slot = undefined;
        for (windows, paths, 0..) |w, path, i| {
            const slot = try h.find(w.stream);
            const v = &slot.verify;
            if (!v.pending or v.rows != w.rows() or v.start != next[slot.id].pos or v.ids[0] != w.pending)
                return error.NemochonkWindow;
            for (slots[0..i]) |earlier| if (slot == earlier) return error.NemochonkWindow;
            try v.checkPath(path);
            if (v.drafted and !v.samePath(path)) return error.InvalidPath;
            try next[slot.id].accept(path, v.rows, e.context());
            slots[i] = slot;
        }
        try e.ctx.makeCurrent();
        for (slots[0..paths.len], paths) |slot, path| {
            const v = &slot.verify;
            if (e.depth > 0 and !v.drafted and !slot.owner.?.drafts) {
                try slot.head.retain(e, slot, path);
                next[slot.id].mtp_pos = e.cache.streams[slot.id].mtp_pos;
            }
            const last = path[path.len - 1];
            if (last + 1 != path.len) try e.compact(slot.id, next[slot.id]);
            slot.last = slot.hidden[last];
            @memcpy(slot.logits, h.scored[(v.first + last) * c.vocab ..][0..c.vocab]);
            e.cache.streams[slot.id] = next[slot.id];
            v.remember(path);
            v.pending = false;
        }
    }

    fn draft(ptr: *anyopaque, requests: []const be.DraftRequest) !void {
        const h = of(ptr);
        if (h.e.depth == 0) {
            for (requests) |r| if (r.depth > 0) return error.NemochonkNoDraftHead;
            return;
        }
        try h.e.ctx.makeCurrent();
        for (requests) |r| {
            const slot = try h.find(r.stream);
            if (r.first != null and (r.rows != null or r.follow.len != 0)) return error.NemochonkDraftArgs;
            var id: [1]u32 = undefined;
            const ids = if (r.first) |feed| blk: {
                id[0] = try h.token(feed);
                break :blk &id;
            } else r.follow;
            const lone = requests.len == 1 and for (h.slots) |*other| {
                if (other != slot and other.owner != null) break false;
            } else true;
            try slot.head.draft(h.e, slot, r, ids, h.next_logits, lone);
        }
    }

    fn treeFn(ptr: *anyopaque, s: *Stream, gpa: std.mem.Allocator) !?lanes.stream.Held {
        return (try of(ptr).find(s)).head.tree(gpa);
    }

    fn held(ptr: *anyopaque, s: *Stream, out: []u32) !void {
        const slot = try of(ptr).find(s);
        try slot.head.copy(out);
    }
};

test "vector greedy scanning keeps the exact first winner, including nonfinite inputs and tails" {
    const t = std.testing;
    const inf = std.math.inf(f32);
    var values: [291]f32 = @splat(-inf);
    for ([_]f32{ std.math.nan(f32), -0.0, 0.0, 3.125, inf }) |v| {
        for (0..values.len) |at| {
            @memset(&values, -inf);
            values[at / 2] = v;
            values[at] = v;
            const row = values[0 .. at + 1];
            try t.expectEqual(lanes.gpu_full.greedy(row), greedy(row));
        }
    }
    var prng = std.Random.DefaultPrng.init(37);
    for (0..32) |_| {
        for (&values) |*v| v.* = @bitCast(prng.random().int(u32));
        try t.expectEqual(lanes.gpu_full.greedy(&values), greedy(&values));
    }
}
