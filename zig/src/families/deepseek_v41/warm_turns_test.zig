//! Host tests for DeepSeek-V4.1 idle warm turns: pieces gating, zero post-yield GPU work, reuse, accounting.
const std = @import("std");
const testing = std.testing;
const lanes = @import("lanes");
const api = @import("engine_api");
const sessions = @import("sessions");
const ced = @import("ced.zig");
const serve_engine = @import("serve_engine.zig");
const ln = @import("draft/lanes.zig");
const iface = @import("draft/iface.zig");
const warm = @import("draft/warm_turns.zig");
const costs_mod = @import("draft/costs.zig");
const NoDraft = @import("draft/drive.zig").NoDraft;

const page_tokens: u32 = 64;
const row_bytes: u32 = 16;
const families = [_]sessions.Family{.{ .name = "kv.0", .ratio = 1, .row_bytes = row_bytes }};

const HostBounded = struct {
    gpa: std.mem.Allocator,
    pos: u64,
    hash: u64,

    fn make(gpa: std.mem.Allocator, pos: u64, hash: u64) !sessions.store.Bounded {
        const b = try gpa.create(HostBounded);
        b.* = .{ .gpa = gpa, .pos = pos, .hash = hash };
        return .{ .ptr = b, .vtable = &vt, .logical_bytes = 64 };
    }
    const vt: sessions.store.Bounded.VTable = .{ .nbytes = nbytes, .blobs = blobs, .release = release };
    fn nbytes(_: *anyopaque) u64 {
        return 64;
    }
    fn blobs(_: *anyopaque, gpa: std.mem.Allocator) anyerror![]sessions.disk.Blob {
        return gpa.alloc(sessions.disk.Blob, 0);
    }
    fn release(p: *anyopaque) void {
        const b: *HostBounded = @ptrCast(@alignCast(p));
        b.gpa.destroy(b);
    }
};

fn rowByte(pos: u64, token: u32, lane_byte: u32) u8 {
    return @truncate((pos *% 131) ^ (@as(u64, token) *% 37) ^ (@as(u64, lane_byte) *% 17));
}

fn fillRow(host: *sessions.HostPool, slot: *const sessions.Slot, pos: u64, token: u32) void {
    const phys = slot.mapped()[@intCast(pos / page_tokens)];
    const off = @as(usize, phys) * page_tokens * row_bytes + @as(usize, @intCast(pos % page_tokens)) * row_bytes;
    for (0..row_bytes) |j| host.tensors[0][off + j] = rowByte(pos, token, @intCast(j));
}

fn readRow(host: *const sessions.HostPool, slot: *const sessions.Slot, pos: u64, out: *[row_bytes]u8) void {
    const phys = slot.mapped()[@intCast(pos / page_tokens)];
    const off = @as(usize, phys) * page_tokens * row_bytes + @as(usize, @intCast(pos % page_tokens)) * row_bytes;
    @memcpy(out, host.tensors[0][off .. off + row_bytes]);
}

const PieceSpan = struct { start: u64, end: u64, save: bool };

/// Host target backed by a real sessions.Store and HostPool to verify shared pages and zero post-yield ops.
const SessionTarget = struct {
    gpa: std.mem.Allocator,
    pool: sessions.Pool,
    host: sessions.HostPool,
    store: sessions.Store,
    slots: [2]*sessions.Slot,
    slot_pos: [2]u64 = .{ 0, 0 },
    slot_resumed: [2]u64 = .{ 0, 0 },
    slot_hist: [2]std.ArrayList(i32) = .{ .empty, .empty },
    begin_calls: u32 = 0,
    piece_calls: u32 = 0,
    save_calls: u32 = 0,
    prefill_calls: u32 = 0,
    finish_calls: u32 = 0,
    window_calls: u32 = 0,
    release_calls: u32 = 0,
    ops_after_yield: u32 = 0,
    return_no_pieces: bool = false,
    fail_piece_err: ?anyerror = null,
    spans: std.ArrayList(PieceSpan) = .empty,
    saved_ids: std.ArrayList(u32) = .empty,
    flip_yield_after_pieces: ?u32 = null,
    yield_flag: ?*bool = null,

    fn init(t: *SessionTarget, gpa: std.mem.Allocator) !void {
        t.* = .{
            .gpa = gpa,
            .pool = try sessions.Pool.init(gpa, .{ .families = &families, .page = page_tokens }, 64 * page_tokens, 1, 0),
            .host = undefined,
            .store = undefined,
            .slots = undefined,
        };
        errdefer t.pool.deinit();
        t.host = try sessions.HostPool.init(gpa, &t.pool);
        errdefer t.host.deinit();
        t.store = try sessions.Store.init(gpa, testing.io, &t.pool, t.host.store(), null, .{ .ram_bytes = 16 << 20 });
        errdefer t.store.deinit();
        t.slots[0] = try t.pool.newSlot(16 * page_tokens);
        t.slots[1] = try t.pool.newSlot(16 * page_tokens);
    }

    fn deinit(t: *SessionTarget) void {
        for (&t.slot_hist) |*h| h.deinit(t.gpa);
        t.spans.deinit(t.gpa);
        t.saved_ids.deinit(t.gpa);
        for (t.slots) |sl| _ = sl.releaseAll() catch {};
        t.store.deinit();
        t.host.deinit();
        t.pool.deinit();
    }

    fn target(t: *SessionTarget) iface.Target {
        return .{ .ptr = t, .vtable = &vtable };
    }

    fn noPiecesTarget(t: *SessionTarget) iface.Target {
        return .{ .ptr = t, .vtable = &no_pieces_vtable };
    }

    fn noteGpuOp(t: *SessionTarget) void {
        if (t.yield_flag) |flag| if (flag.*) {
            t.ops_after_yield += 1;
        };
    }

    fn saveSlotPrompt(t: *SessionTarget, slot: u32) !?u32 {
        t.noteGpuOp();
        const hist = t.slot_hist[slot].items;
        const b = try HostBounded.make(t.gpa, t.slot_pos[slot], @as(u64, @intCast(hist[hist.len - 1])));
        const id = try t.store.save(t.slots[slot], b, hist, ced.tag, 1);
        t.save_calls += 1;
        if (id) |saved_id| try t.saved_ids.append(t.gpa, saved_id);
        return id;
    }

    fn restorePrefix(t: *SessionTarget, slot: u32, ids: []const u32) !u64 {
        const sl = t.slots[slot];
        _ = try sl.releaseAll();
        t.slot_hist[slot].clearRetainingCapacity();
        t.slot_pos[slot] = 0;
        t.slot_resumed[slot] = 0;
        const i32_ids = try t.gpa.alloc(i32, ids.len);
        defer t.gpa.free(i32_ids);
        for (i32_ids, ids) |*d, tok| d.* = @intCast(tok);
        const hit = (try t.store.find(ced.tag, i32_ids)) orelse return 0;
        if (hit.pos >= ids.len) return 0;
        _ = try t.store.restoreRam(hit.id, sl);
        try t.slot_hist[slot].appendSlice(t.gpa, i32_ids[0..@intCast(hit.pos)]);
        t.slot_pos[slot] = hit.pos;
        t.slot_resumed[slot] = hit.pos;
        return hit.pos;
    }

    fn writeSpan(t: *SessionTarget, slot: u32, ids: []const u32, start: u64, end: u64) !void {
        const sl = t.slots[slot];
        try sl.ensure(end);
        var p: u64 = start;
        while (p < end) : (p += 1) {
            fillRow(&t.host, sl, p, ids[@intCast(p)]);
            try t.slot_hist[slot].append(t.gpa, @intCast(ids[@intCast(p)]));
        }
        t.slot_pos[slot] = end;
    }

    const vtable: iface.Target.VTable = .{
        .prefill = prefillFn,
        .window = windowFn,
        .keep = keepFn,
        .taps = tapsFn,
        .release = releaseFn,
        .begin = beginFn,
        .piece = pieceFn,
        .finish = finishFn,
        .resumed = resumedFn,
    };

    const no_pieces_vtable: iface.Target.VTable = .{
        .prefill = prefillFn,
        .window = windowFn,
        .keep = keepFn,
        .taps = tapsFn,
        .release = releaseFn,
        .resumed = resumedFn,
    };

    fn self_(p: *anyopaque) *SessionTarget {
        return @ptrCast(@alignCast(p));
    }

    fn beginFn(p: *anyopaque, slot: u32, ids: []const u32) anyerror!iface.Target.Begun {
        const t = self_(p);
        t.noteGpuOp();
        t.begin_calls += 1;
        if (t.return_no_pieces) return error.NoPieces;
        return .{ .at = try t.restorePrefix(slot, ids) };
    }

    fn pieceFn(p: *anyopaque, slot: u32, ids: []const u32, start: u64, end: u64, save: bool) anyerror!void {
        const t = self_(p);
        t.noteGpuOp();
        try t.spans.append(t.gpa, .{ .start = start, .end = end, .save = save });
        if (start == end and save) {
            if (t.slot_pos[slot] != start or start < ced.session_min or end + 1 > ids.len) return error.NotAChain;
            _ = try t.saveSlotPrompt(slot);
            return;
        }
        if (t.slot_pos[slot] != start or start >= end or end + 1 > ids.len) return error.NotAChain;
        t.piece_calls += 1;
        if (t.fail_piece_err) |err| return err;
        try t.writeSpan(slot, ids, start, end);
        if (save and end >= ced.session_min) _ = try t.saveSlotPrompt(slot);
        if (t.flip_yield_after_pieces) |limit| if (t.piece_calls >= limit) {
            if (t.yield_flag) |flag| flag.* = true;
        };
    }

    fn finishFn(p: *anyopaque, slot: u32, ids: []const u32, _: ?lanes.Sampling, _: u64) anyerror!u32 {
        const t = self_(p);
        t.noteGpuOp();
        t.finish_calls += 1;
        if (t.slot_pos[slot] != ids.len - 1) return error.NotAChain;
        try t.writeSpan(slot, ids, ids.len - 1, ids.len);
        return ids[ids.len - 1] +% 1;
    }

    fn prefillFn(p: *anyopaque, slot: u32, ids: []const u32, _: ?lanes.Sampling, _: u64) anyerror!u32 {
        const t = self_(p);
        t.noteGpuOp();
        t.prefill_calls += 1;
        const at = try t.restorePrefix(slot, ids);
        if (ced.savePoint(ids.len, at)) |cut| {
            try t.writeSpan(slot, ids, at, cut);
            _ = try t.saveSlotPrompt(slot);
            try t.writeSpan(slot, ids, cut, ids.len);
        } else try t.writeSpan(slot, ids, at, ids.len);
        return ids[ids.len - 1] +% 1;
    }

    fn windowFn(p: *anyopaque, segs: []const iface.Segment, choices: [][]u32) anyerror!void {
        const t = self_(p);
        t.noteGpuOp();
        t.window_calls += 1;
        for (segs, choices) |seg, out| {
            for (out, 0..) |*c, i| c.* = seg.tokens[i] +% 1;
        }
    }

    fn keepFn(_: *anyopaque, _: u32, _: []const u32) anyerror!void {}
    fn tapsFn(_: *anyopaque, _: u32) iface.Taps {
        return .{ .address = 0, .rows = 0, .stride = 0 };
    }
    fn releaseFn(p: *anyopaque, slot: u32) void {
        const t = self_(p);
        t.noteGpuOp();
        t.release_calls += 1;
        _ = t.slots[slot].releaseAll() catch {};
        t.slot_hist[slot].clearRetainingCapacity();
        t.slot_pos[slot] = 0;
    }
    fn resumedFn(p: *anyopaque, slot: u32) u64 {
        return self_(p).slot_resumed[slot];
    }
};

const Rig = struct {
    tgt: SessionTarget,
    pass: NoDraft = .{},
    prices: costs_mod.Costs,
    x: *ln.Lanes,

    fn init(r: *Rig, gpa: std.mem.Allocator) !void {
        try r.tgt.init(gpa);
        errdefer r.tgt.deinit();
        r.pass = .{};
        r.prices = try costs_mod.defaults(gpa, 64);
        errdefer r.prices.deinit(gpa);
        r.x = try ln.Lanes.init(gpa, r.tgt.target(), r.pass.pass(), r.prices, .{ .shape = .{}, .slots = 2 });
    }
    fn deinit(r: *Rig, gpa: std.mem.Allocator) void {
        r.x.deinit();
        r.prices.deinit(gpa);
        r.tgt.deinit();
    }
};

fn readFlag(p: *anyopaque) bool {
    return @as(*const bool, @ptrCast(@alignCast(p))).*;
}

fn makeTokens(gpa: std.mem.Allocator, len: usize, base: u32) ![]u32 {
    const ids = try gpa.alloc(u32, len);
    for (ids, 0..) |*d, i| d.* = base + @as(u32, @intCast(i));
    return ids;
}

const SinkState = struct {
    mutex: std.Io.Mutex = .init,
    cond: std.Io.Condition = .init,
    done: u32 = 0,
    reasons: [4]?api.Reason = @splat(null),
    cached: [4]u32 = @splat(0),
    tokens: [4]u32 = @splat(0),

    fn onEvent(ctx: *anyopaque, id: api.Id, ev: *const api.Event) void {
        const s: *@This() = @ptrCast(@alignCast(ctx));
        s.mutex.lockUncancelable(testing.io);
        defer s.mutex.unlock(testing.io);
        const idx: usize = @intCast(id - 1);
        switch (ev.*) {
            .prefilled => |c| s.cached[idx] = c,
            .tokens => |toks| s.tokens[idx] += @intCast(toks.len),
            .finished => |f| {
                s.reasons[idx] = f.reason;
                s.done += 1;
                s.cond.broadcast(testing.io);
            },
            else => {},
        }
    }

    fn waitFor(s: *SinkState, want: u32) void {
        s.mutex.lockUncancelable(testing.io);
        while (s.done < want) s.cond.waitUncancelable(testing.io, &s.mutex);
        s.mutex.unlock(testing.io);
    }
};

test "dsv41 warm_turns: grid and savePoint match ced contract" {
    comptime {
        std.debug.assert(warm.grid == ced.grid);
        std.debug.assert(warm.session_min == ced.session_min);
    }
    for ([_]u64{ 0, 1, 63, 64, 65, 128, 129, 449, 2048 }) |n| {
        try testing.expectEqual(ced.snapshotPoint(n), warm.snapshotPoint(n));
        for ([_]u64{ 0, 64, 128, 448 }) |cached| {
            try testing.expectEqual(ced.savePoint(n, cached), warm.savePoint(n, cached));
        }
    }
    try testing.expect(warm.chunkRows(0) == 256 and warm.chunkRows(4096) == 256 and warm.chunkRows(70) == 64);
}

test "dsv41 warm_turns: hostInfo requires sessions, own_prefill, verify tail, and no pieces_rounds" {
    const open = serve_engine.hostInfo(.{ .lanes = 4, .context_window = 65536, .sessions = true, .own_prefill = true, .prompt_tail_verify = true }).ofLanes();
    try testing.expect(open.prompt_cache and open.warm_turns and open.capability(.warm_turns));
    try testing.expectEqual(150 * std.time.ns_per_ms, warm.quietFor(open.warm_turns));

    const no_own = serve_engine.hostInfo(.{ .sessions = true, .own_prefill = false, .prompt_tail_verify = true }).ofLanes();
    try testing.expect(no_own.prompt_cache and !no_own.warm_turns);
    try testing.expectEqual(@as(u64, 0), warm.quietFor(no_own.warm_turns));

    const no_verify = serve_engine.hostInfo(.{ .sessions = true, .own_prefill = true, .prompt_tail_verify = false }).ofLanes();
    try testing.expect(no_verify.prompt_cache and !no_verify.warm_turns);

    const rounds = serve_engine.hostInfo(.{ .sessions = true, .own_prefill = true, .prompt_tail_verify = true, .pieces_rounds = true }).ofLanes();
    try testing.expect(rounds.prompt_cache and !rounds.warm_turns);

    const closed = serve_engine.hostInfo(.{ .sessions = false, .own_prefill = true, .prompt_tail_verify = true }).ofLanes();
    try testing.expect(!closed.prompt_cache and !closed.warm_turns);
}

test "dsv41 warm_turns: NoPieces and pieces-less targets abort immediately with zero whole-prompt prefill" {
    var tgt: SessionTarget = undefined;
    try tgt.init(testing.allocator);
    defer tgt.deinit();

    var pass: NoDraft = .{};
    var prices = try costs_mod.defaults(testing.allocator, 64);
    defer prices.deinit(testing.allocator);
    const prompt = try makeTokens(testing.allocator, 257, 500);
    defer testing.allocator.free(prompt);
    var yielding = false;

    // Case 1: target lacks begin/piece/finish vtable entries altogether.
    const x_no_vt = try ln.Lanes.init(testing.allocator, tgt.noPiecesTarget(), pass.pass(), prices, .{ .shape = .{}, .slots = 1 });
    defer x_no_vt.deinit();
    var s1 = try lanes.Stream.init(testing.allocator, .{ .id = "no-vt", .prompt = prompt, .max_new = 0, .yield_check = .{ .ptr = &yielding, .check = readFlag } });
    defer s1.deinit(testing.allocator);
    try testing.expectError(error.Yielded, x_no_vt.backend().vtable.prefill(x_no_vt.backend().ptr, &s1));
    x_no_vt.backend().vtable.release(x_no_vt.backend().ptr, &s1);
    try testing.expect(tgt.prefill_calls == 0 and tgt.begin_calls == 0);
    try testing.expectEqual(warm.Outcome.unsupported_no_pieces, x_no_vt.warm_stats.last.outcome);

    // Case 2: target.begin returns error.NoPieces (e.g. own_prefill=false or non-verify tail).
    tgt.return_no_pieces = true;
    const x_np = try ln.Lanes.init(testing.allocator, tgt.target(), pass.pass(), prices, .{ .shape = .{}, .slots = 1 });
    defer x_np.deinit();
    var s2 = try lanes.Stream.init(testing.allocator, .{ .id = "err-np", .prompt = prompt, .max_new = 0, .yield_check = .{ .ptr = &yielding, .check = readFlag } });
    defer s2.deinit(testing.allocator);
    try testing.expectError(error.Yielded, x_np.backend().vtable.prefill(x_np.backend().ptr, &s2));
    x_np.backend().vtable.release(x_np.backend().ptr, &s2);
    try testing.expect(tgt.prefill_calls == 0 and tgt.begin_calls == 1);
    try testing.expectEqual(warm.Outcome.unsupported_no_pieces, x_np.warm_stats.last.outcome);
    try testing.expect(x_np.warm_stats.last.begin_ops == 1 and x_np.warm_stats.last.retire_ops == 1 and x_np.free.items.len == 1);
}

test "dsv41 warm_turns: immediate yield steals zero GPU work when foreground waits or is active" {
    var rig: Rig = undefined;
    try rig.init(testing.allocator);
    defer rig.deinit(testing.allocator);
    const be = rig.x.backend();

    const prompt = try makeTokens(testing.allocator, 193, 100);
    defer testing.allocator.free(prompt);

    var yielding = true;
    rig.tgt.yield_flag = &yielding;
    var s1 = try lanes.Stream.init(testing.allocator, .{ .id = "warm-busy", .prompt = prompt, .max_new = 0, .yield_check = .{ .ptr = &yielding, .check = readFlag } });
    defer s1.deinit(testing.allocator);
    try testing.expectError(error.Yielded, be.vtable.prefill(be.ptr, &s1));
    be.vtable.release(be.ptr, &s1);
    try testing.expect(rig.tgt.ops_after_yield == 0 and rig.x.warm_stats.last.totalGpuOps() == 0 and rig.x.warm_stats.yielded_before_gpu == 1);

    var fg = try lanes.Stream.init(testing.allocator, .{ .id = "fg-live", .prompt = prompt[0..129], .max_new = 4 });
    defer fg.deinit(testing.allocator);
    yielding = false;
    try be.vtable.prefill(be.ptr, &fg);
    defer be.vtable.release(be.ptr, &fg);

    var s2 = try lanes.Stream.init(testing.allocator, .{ .id = "warm-fg-active", .prompt = prompt, .max_new = 0, .yield_check = .{ .ptr = &yielding, .check = readFlag } });
    defer s2.deinit(testing.allocator);
    try testing.expectError(error.Yielded, be.vtable.prefill(be.ptr, &s2));
    be.vtable.release(be.ptr, &s2);
    try testing.expectEqual(@as(u32, 0), rig.tgt.begin_calls);
    try testing.expectEqual(@as(u64, 2), rig.x.warm_stats.yielded_before_gpu);
}

test "dsv41 warm_turns: proactive idle checkpoint yields with zero post-yield GPU ops and shares pages" {
    var rig: Rig = undefined;
    try rig.init(testing.allocator);
    defer rig.deinit(testing.allocator);
    const be = rig.x.backend();

    const prompt = try makeTokens(testing.allocator, 449, 2000);
    defer testing.allocator.free(prompt);

    // Seed Turn-1 128-token pre-<think> savePrompt() snapshot (2 shared physical pages).
    var t1 = try lanes.Stream.init(testing.allocator, .{ .id = "seed", .prompt = prompt[0..129], .max_new = 2 });
    defer t1.deinit(testing.allocator);
    try be.vtable.prefill(be.ptr, &t1);
    be.vtable.release(be.ptr, &t1);
    const t1_pages = try testing.allocator.dupe(u32, rig.tgt.store.entry(rig.tgt.saved_ids.items[0]).extra.pages);
    defer testing.allocator.free(t1_pages);

    // Flip yield_flag right after idle chunk 1 ([128..384) with proactive save=true) finishes.
    var yielding = false;
    rig.tgt.yield_flag = &yielding;
    rig.tgt.flip_yield_after_pieces = 1;

    const releases_before = rig.tgt.release_calls;
    var warm_partial = try lanes.Stream.init(testing.allocator, .{ .id = "warm-partial", .prompt = prompt, .max_new = 0, .yield_check = .{ .ptr = &yielding, .check = readFlag } });
    defer warm_partial.deinit(testing.allocator);
    try testing.expectError(error.Yielded, be.vtable.prefill(be.ptr, &warm_partial));
    be.vtable.release(be.ptr, &warm_partial);

    // Zero GPU ops (including releaseFn/table sync) may execute after yield_flag flipped true.
    try testing.expectEqual(@as(u32, 0), rig.tgt.ops_after_yield);
    try testing.expectEqual(releases_before, rig.tgt.release_calls);
    try testing.expectEqual(@as(usize, 1), rig.tgt.spans.items.len);
    try testing.expectEqual(PieceSpan{ .start = 128, .end = 384, .save = true }, rig.tgt.spans.items[0]);
    try testing.expectEqual(warm.Outcome.yielded_partial, rig.x.warm_stats.last.outcome);
    try testing.expect(rig.x.warm_stats.last.partial_saved and rig.x.warm_stats.last.retire_deferred);
    try testing.expect(rig.x.warm_stats.deferred_retires == 1 and rig.x.warm_stats.last.retire_ops == 0 and rig.x.warm_stats.last.totalGpuOps() == 3);

    const partial_pages = rig.tgt.store.entry(rig.tgt.saved_ids.items[1]).extra.pages;
    try testing.expectEqualSlices(u32, t1_pages, partial_pages[0..2]);

    // Next idle pass recovers the deferred slot, updates retire_ops, and finishes [384..448).
    rig.tgt.flip_yield_after_pieces = null;
    yielding = false;
    rig.tgt.spans.clearRetainingCapacity();
    var warm_finish = try lanes.Stream.init(testing.allocator, .{ .id = "warm-finish", .prompt = prompt, .max_new = 0, .yield_check = .{ .ptr = &yielding, .check = readFlag } });
    defer warm_finish.deinit(testing.allocator);
    try be.vtable.prefill(be.ptr, &warm_finish);
    be.vtable.release(be.ptr, &warm_finish);
    try testing.expect(rig.tgt.release_calls == releases_before + 2 and rig.x.warm_stats.retire_ops == 2);
    try testing.expect(rig.x.warm_stats.last.reused_rows == 384 and rig.x.warm_stats.last.prefilled_rows == 64 and rig.x.warm_stats.last.committed_at == 448);
    try testing.expectEqual(@as(usize, 1), rig.tgt.spans.items.len);
    try testing.expectEqual(PieceSpan{ .start = 384, .end = 448, .save = true }, rig.tgt.spans.items[0]);

    // Turn-2 resumes at 448 with exact host-pool row bytes and zero wasted finish/window during warm.
    try testing.expect(rig.tgt.finish_calls == 0 and rig.tgt.window_calls == 0);
    const turn2_prompt = try makeTokens(testing.allocator, 465, 2000);
    defer testing.allocator.free(turn2_prompt);
    var t2 = try lanes.Stream.init(testing.allocator, .{ .id = "t2-fg", .prompt = turn2_prompt, .max_new = 2 });
    defer t2.deinit(testing.allocator);
    try be.vtable.prefill(be.ptr, &t2);
    defer be.vtable.release(be.ptr, &t2);
    try testing.expectEqual(@as(u32, 448), t2.cached);
    const active_slot = rig.x.streams.get(&t2).?.slot;
    var row_buf: [row_bytes]u8 = undefined;
    for (0..turn2_prompt.len) |pos| {
        readRow(&rig.tgt.host, rig.tgt.slots[active_slot], pos, &row_buf);
        for (0..row_bytes) |j| try testing.expectEqual(rowByte(pos, turn2_prompt[pos], @intCast(j)), row_buf[j]);
    }
}

test "dsv41 warm_turns: LaneHost quiet window yields to foreground and idle warm feeds Turn-2 resume" {
    var rig: Rig = undefined;
    try rig.init(testing.allocator);
    defer rig.deinit(testing.allocator);
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    var cfg = try lanes.Config.init(testing.allocator, try rig.x.model(arena.allocator(), 64), 16, 15);
    defer cfg.deinit(testing.allocator);
    var clock: lanes.backend.WallClock = .{ .io = testing.io };
    var core = lanes.Engine.init(testing.allocator, &cfg, rig.x.backend(), clock.clock());
    defer core.deinit();
    rig.x.attach(&core);
    const info = serve_engine.hostInfo(.{ .lanes = 2, .context_window = 4096, .prefill_step = 256, .sessions = true, .own_prefill = true, .prompt_tail_verify = true });
    var host = api.LaneHost.init(testing.allocator, testing.io, &core, info);
    host.warm_quiet = 30 * std.time.ns_per_s;
    try host.start();
    defer host.stop();
    var sink_state: SinkState = .{};
    const sink: api.Sink = .{ .ctx = &sink_state, .event = SinkState.onEvent };
    const prompt = try makeTokens(testing.allocator, 465, 3000);
    defer testing.allocator.free(prompt);

    // Wait until the engine thread takes warm into quiet() before submitting foreground.
    const warm_req: api.Request = .{ .prompt = prompt[0..449], .max_tokens = 0, .background = true };
    const fg_req1: api.Request = .{ .prompt = prompt[0..129], .max_tokens = 2 };
    try host.engine().submit(1, &warm_req, sink);
    while (blk: {
        host.lock();
        defer host.unlock();
        break :blk host.queued.items.len != 0;
    }) std.Io.sleep(testing.io, .fromMilliseconds(1), .awake) catch {};
    try host.engine().submit(2, &fg_req1, sink);
    sink_state.waitFor(2);
    try testing.expect(sink_state.reasons[0] == .cancelled and sink_state.reasons[1] == .length);
    try testing.expect(rig.tgt.begin_calls == 0 and rig.tgt.piece_calls == 0);

    // Idle host completes warm pass and Turn-2 resumes at 448.
    host.warm_quiet = 1 * std.time.ns_per_ms;
    try host.engine().submit(3, &warm_req, sink);
    sink_state.waitFor(3);
    try testing.expectEqual(@as(?api.Reason, .length), sink_state.reasons[2]);
    try testing.expectEqual(@as(u64, 1), rig.x.warm_stats.completed);

    const fg_req2: api.Request = .{ .prompt = prompt, .max_tokens = 2 };
    try host.engine().submit(4, &fg_req2, sink);
    sink_state.waitFor(4);
    try testing.expectEqual(@as(?api.Reason, .length), sink_state.reasons[3]);
    try testing.expect(sink_state.cached[3] == 448 and sink_state.tokens[3] == 2);
}

test "dsv41 warm_turns: already-warm, too-short, and cancelled paths preserve zero post-yield GPU ops" {
    var rig: Rig = undefined;
    try rig.init(testing.allocator);
    defer rig.deinit(testing.allocator);
    const be = rig.x.backend();

    const prompt = try makeTokens(testing.allocator, 193, 4000);
    defer testing.allocator.free(prompt);
    var yielding = false;
    var cancelled = false;

    // Prompt below session_min skips before slot allocation or begin.
    var s_short = try lanes.Stream.init(testing.allocator, .{ .id = "short", .prompt = prompt[0..40], .max_new = 0, .yield_check = .{ .ptr = &yielding, .check = readFlag } });
    defer s_short.deinit(testing.allocator);
    try be.vtable.prefill(be.ptr, &s_short);
    be.vtable.release(be.ptr, &s_short);
    try testing.expectEqual(warm.Outcome.too_short, rig.x.warm_stats.last.outcome);
    try testing.expectEqual(@as(u32, 0), rig.tgt.begin_calls);

    // First warm commits 192; repeating on the same prompt is already_warm with zero pieces.
    var s_warm = try lanes.Stream.init(testing.allocator, .{ .id = "w1", .prompt = prompt, .max_new = 0, .yield_check = .{ .ptr = &yielding, .check = readFlag } });
    defer s_warm.deinit(testing.allocator);
    try be.vtable.prefill(be.ptr, &s_warm);
    be.vtable.release(be.ptr, &s_warm);
    try testing.expectEqual(warm.Outcome.completed, rig.x.warm_stats.last.outcome);

    var s_again = try lanes.Stream.init(testing.allocator, .{ .id = "w2", .prompt = prompt, .max_new = 0, .yield_check = .{ .ptr = &yielding, .check = readFlag } });
    defer s_again.deinit(testing.allocator);
    try be.vtable.prefill(be.ptr, &s_again);
    be.vtable.release(be.ptr, &s_again);
    try testing.expectEqual(warm.Outcome.already_warm, rig.x.warm_stats.last.outcome);
    try testing.expectEqual(@as(u32, 0), rig.x.warm_stats.last.piece_ops);

    // Pre-cancelled warm request returns error.Cancelled with zero GPU ops.
    cancelled = true;
    var s_cancel = try lanes.Stream.init(testing.allocator, .{ .id = "w3", .prompt = prompt, .max_new = 0, .yield_check = .{ .ptr = &yielding, .check = readFlag }, .cancel_check = .{ .ptr = &cancelled, .check = readFlag } });
    defer s_cancel.deinit(testing.allocator);
    try testing.expectError(error.Cancelled, be.vtable.prefill(be.ptr, &s_cancel));
    be.vtable.release(be.ptr, &s_cancel);
    try testing.expectEqual(warm.Outcome.cancelled, rig.x.warm_stats.last.outcome);
    try testing.expectEqual(@as(u32, 0), rig.x.warm_stats.last.totalGpuOps());

    // Piece failure still counts attempted piece/save ops honestly.
    cancelled = false;
    rig.tgt.fail_piece_err = error.PoolExhausted;
    const p2 = try makeTokens(testing.allocator, 257, 9000);
    defer testing.allocator.free(p2);
    var s_oom = try lanes.Stream.init(testing.allocator, .{ .id = "w4", .prompt = p2, .max_new = 0, .yield_check = .{ .ptr = &yielding, .check = readFlag } });
    defer s_oom.deinit(testing.allocator);
    try testing.expectError(error.Yielded, be.vtable.prefill(be.ptr, &s_oom));
    try testing.expect(rig.x.warm_stats.last.piece_ops == 1 and rig.x.warm_stats.last.save_ops == 1);
}
