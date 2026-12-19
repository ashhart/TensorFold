//! Host tests for peer shadow-prefill: PeerShadowOwner, peer-scheduler arbitration, drain barrier, OOM safety.
const std = @import("std");
const testing = std.testing;
const lane_remote = @import("lane_remote.zig");
const shadow = @import("peer_shadow_prefill.zig");
const worker = @import("peer_shadow_worker.zig");

const RecordedSlice = struct { start_pos: u32, end_pos: u32, chunk_index: u32, is_eos_tail: bool };
const MockSaved = struct { pos: u32, digest: u64, dropped: bool = false };

fn foldChunk(prev_digest: u64, start_pos: u32, tokens: []const u32) u64 {
    var h: u64 = prev_digest ^ (@as(u64, start_pos) *% 0x9e3779b97f4a7c15) ^ (@as(u64, @intCast(tokens.len)) *% 0xbf58476d1ce4e5b9);
    for (tokens, 0..) |tok, i| {
        h = std.math.rotl(u64, h, 7) ^ (@as(u64, tok) *% 0x94d049bb133111eb) ^ (@as(u64, @intCast(start_pos + i)) *% 31);
    }
    return h;
}

fn coldChunkDigest(history: []const u32, answer: []const u32, chunk_grid: u32, mode: shadow.GridMode) u64 {
    var h = foldChunk(0x123456789abcdef0, 0, history);
    var pos: u32 = @intCast(history.len);
    const total: u32 = pos + @as(u32, @intCast(answer.len));
    while (pos < total) {
        const next: u32 = switch (mode) {
            .relative_to_base => @min(total, pos + chunk_grid),
            .global_grid => @min(total, ((pos / chunk_grid) + 1) * chunk_grid),
        };
        const r0 = pos - @as(u32, @intCast(history.len));
        const r1 = next - @as(u32, @intCast(history.len));
        h = foldChunk(h, pos, answer[r0..r1]);
        pos = next;
    }
    return h;
}

const MockPeer = struct {
    gpa: std.mem.Allocator,
    io: std.Io,
    mutex: std.Io.Mutex = .init,
    peer_status: shadow.PeerStatus = .{ .peer_rank = 1, .available = true, .active_streams = 0, .queued_foreground = 0 },
    slice_calls: std.atomic.Value(u32) = .init(0),
    live_handles: std.atomic.Value(i32) = .init(0),
    yield_on_slice: ?u32 = null,
    block_on_slice: ?u32 = null,
    entered_blocked_slice: std.atomic.Value(bool) = .init(false),
    release_blocked_slice: std.atomic.Value(bool) = .init(false),
    blocked_saw_cancel: std.atomic.Value(bool) = .init(false),
    block_drop: std.atomic.Value(bool) = .init(false),
    entered_drop: std.atomic.Value(bool) = .init(false),
    release_drop: std.atomic.Value(bool) = .init(false),
    recorded: std.ArrayList(RecordedSlice) = .empty,

    fn deinit(p: *MockPeer) void {
        p.recorded.deinit(p.gpa);
    }
    fn transport(p: *MockPeer) shadow.PeerTransport {
        return .{ .ptr = p, .vtable = &vtable };
    }
    const vtable: shadow.PeerTransport.VTable = .{
        .status = statusFn,
        .pin_history = pinHistoryFn,
        .prefill_slice = prefillSliceFn,
        .drop = dropFn,
    };
    fn self_(ptr: *anyopaque) *MockPeer {
        return @ptrCast(@alignCast(ptr));
    }
    fn statusFn(ptr: *anyopaque) shadow.PeerStatus {
        const p = self_(ptr);
        p.mutex.lockUncancelable(p.io);
        defer p.mutex.unlock(p.io);
        return p.peer_status;
    }
    fn pinHistoryFn(ptr: *anyopaque, history_tokens: []const u32, history_len: u32, cancel: *const std.atomic.Value(bool)) shadow.PeerError!?shadow.Saved {
        const p = self_(ptr);
        if (cancel.load(.acquire) or !statusFn(ptr).isIdle()) return error.Yielded;
        if (history_tokens.len != history_len) return error.PinFailed;
        const h = p.gpa.create(MockSaved) catch return error.OutOfMemory;
        h.* = .{ .pos = history_len, .digest = foldChunk(0x123456789abcdef0, 0, history_tokens) };
        _ = p.live_handles.fetchAdd(1, .acq_rel);
        return @ptrCast(h);
    }
    fn prefillSliceFn(ptr: *anyopaque, slice: shadow.Slice, cancel: *const std.atomic.Value(bool)) shadow.PeerError!shadow.Saved {
        const p = self_(ptr);
        if (cancel.load(.acquire) or !statusFn(ptr).isIdle()) return error.Yielded;
        if (p.block_on_slice) |target| if (slice.chunk_index == target) {
            p.entered_blocked_slice.store(true, .release);
            while (!p.release_blocked_slice.load(.acquire)) {
                if (cancel.load(.acquire)) {
                    p.blocked_saw_cancel.store(true, .release);
                    return error.Yielded;
                }
                std.Thread.yield() catch {};
            }
        };
        if (p.yield_on_slice) |target| if (slice.chunk_index == target) return error.Yielded;
        const prev: *const MockSaved = @ptrCast(@alignCast(slice.base_saved));
        if (prev.pos != slice.start_pos or slice.tokens.len != slice.end_pos - slice.start_pos) return error.PrefillFailed;
        _ = p.slice_calls.fetchAdd(1, .acq_rel);
        p.mutex.lockUncancelable(p.io);
        p.recorded.append(p.gpa, .{ .start_pos = slice.start_pos, .end_pos = slice.end_pos, .chunk_index = slice.chunk_index, .is_eos_tail = slice.is_eos_tail }) catch {
            p.mutex.unlock(p.io);
            return error.OutOfMemory;
        };
        p.mutex.unlock(p.io);
        const next = p.gpa.create(MockSaved) catch return error.OutOfMemory;
        next.* = .{ .pos = slice.end_pos, .digest = foldChunk(prev.digest, slice.start_pos, slice.tokens) };
        _ = p.live_handles.fetchAdd(1, .acq_rel);
        return @ptrCast(next);
    }
    fn dropFn(ptr: *anyopaque, saved: shadow.Saved) void {
        const p = self_(ptr);
        if (p.block_drop.load(.acquire)) {
            p.entered_drop.store(true, .release);
            while (!p.release_drop.load(.acquire)) std.Thread.yield() catch {};
        }
        const h: *MockSaved = @ptrCast(@alignCast(saved));
        std.debug.assert(!h.dropped);
        h.dropped = true;
        _ = p.live_handles.fetchSub(1, .acq_rel);
        p.gpa.destroy(h);
    }
};

fn makeSeq(gpa: std.mem.Allocator, len: usize, base: u32) ![]u32 {
    const out = try gpa.alloc(u32, len);
    for (out, 0..) |*slot, i| slot.* = base + @as(u32, @intCast(i));
    return out;
}

test "peer shadow prefill: single-GPU bypass spawns no worker thread and allocates nothing" {
    const rt = try worker.Runtime.init(testing.allocator, testing.io, .{ .chunk_grid = 256 }, null, 4);
    defer rt.deinit();
    try testing.expect(rt.worker == null);
    const hist = try makeSeq(testing.allocator, 64, 10);
    defer testing.allocator.free(hist);
    try testing.expectEqual(@as(?*worker.Turn, null), rt.beginTurn(hist, .{ .think_end = 99 }));
    var cancel: std.atomic.Value(bool) = .init(false);
    var coord = try shadow.Coordinator.init(testing.allocator, .{ .chunk_grid = 256 }, null);
    defer coord.deinit();
    coord.beginTurn(hist, .{ .think_end = 99 });
    try testing.expectEqual(shadow.State.bypassed, coord.state);
    try testing.expectEqual(shadow.DispatchOutcome.ignored, try coord.onToken(99, &cancel));
    try testing.expectEqual(@as(usize, 0), coord.prefix_buf.capacity);
}

test "peer shadow prefill: distinct coordinator arena and registry allocator own prefix memory safely" {
    var peer: MockPeer = .{ .gpa = testing.allocator, .io = testing.io };
    defer peer.deinit();
    var reg = shadow.Registry.init(testing.allocator, testing.io, 2);
    defer reg.deinit();
    var cancel: std.atomic.Value(bool) = .init(false);

    const hist = try makeSeq(testing.allocator, 32, 100);
    defer testing.allocator.free(hist);
    const ans = try makeSeq(testing.allocator, 64, 500);
    defer testing.allocator.free(ans);

    for (0..3) |turn| {
        var turn_arena = std.heap.ArenaAllocator.init(testing.allocator);
        var coord = try shadow.Coordinator.init(turn_arena.allocator(), .{ .chunk_grid = 32 }, peer.transport());
        const turn_hist = try turn_arena.allocator().dupe(u32, hist);
        turn_hist[0] = @intCast(100 + turn);
        coord.beginTurn(turn_hist, .{ .think_end = 999 });
        _ = try coord.onToken(999, &cancel);
        _ = try coord.onTokens(ans, &cancel);
        try testing.expectEqual(@as(u32, 96), (try coord.finishEos(&reg, &cancel)).?.at);
        turn_arena.deinit();
    }
    try testing.expectEqual(@as(usize, 2), reg.len());

    var zero_reg = shadow.Registry.init(testing.allocator, testing.io, 0);
    defer zero_reg.deinit();
    {
        var z_arena = std.heap.ArenaAllocator.init(testing.allocator);
        var coord = try shadow.Coordinator.init(z_arena.allocator(), .{ .chunk_grid = 32 }, peer.transport());
        coord.beginTurn(hist, .{ .think_end = 999 });
        _ = try coord.onToken(999, &cancel);
        _ = try coord.onTokens(ans, &cancel);
        _ = (try coord.finishEos(&zero_reg, &cancel)).?;
        z_arena.deinit();
    }

    const prompt = try testing.allocator.alloc(u32, 104);
    defer testing.allocator.free(prompt);
    @memcpy(prompt[0..32], hist);
    prompt[0] = 102;
    @memcpy(prompt[32..96], ans);
    @memset(prompt[96..], 7);
    const claimed = reg.claim(prompt, 32).?;
    try testing.expectEqual(@as(u32, 96), claimed.at);
    reg.dropSaved(claimed.saved);
    reg.deinit();
    reg = shadow.Registry.init(testing.allocator, testing.io, 2);
    try testing.expectEqual(@as(i32, 0), peer.live_handles.load(.acquire));
}

test "peer shadow prefill: async preemption, blocking-drop drain barrier, and beginTurn OOM safety" {
    var peer: MockPeer = .{ .gpa = testing.allocator, .io = testing.io, .block_on_slice = 1 };
    defer peer.deinit();
    const rt = try worker.Runtime.init(testing.allocator, testing.io, .{ .chunk_grid = 64 }, peer.transport(), 4);
    defer rt.deinit();

    const hist = try makeSeq(testing.allocator, 32, 200);
    defer testing.allocator.free(hist);
    const ans = try makeSeq(testing.allocator, 256, 4000);
    defer testing.allocator.free(ans);

    const turn = rt.beginTurn(hist, .{ .think_end = 777 }).?;
    turn.enqueueTokens(&.{ 1, 2, 777 });
    turn.enqueueTokens(ans[0..128]);
    while (!peer.entered_blocked_slice.load(.acquire)) std.Thread.yield() catch {};

    // Decode thread enqueues while peer slice 1 is blocked; returns immediately without stalling.
    turn.enqueueTokens(ans[128..256]);
    try testing.expectEqual(@as(u32, 1), peer.slice_calls.load(.acquire));
    rt.notifyPeerForeground(true);
    const res = turn.finishAndWait(true);
    try testing.expect(peer.blocked_saw_cancel.load(.acquire));
    try testing.expectEqual(@as(?anyerror, error.Yielded), res.err);
    try testing.expect(res.receipt.?.partial and res.receipt.?.at == 96);

    // B2a barrier test: drain() MUST NOT return while destroyTurn is blocked inside dropFn.
    defer {
        peer.release_drop.store(true, .release);
        peer.block_drop.store(false, .release);
    }
    rt.notifyPeerForeground(false);
    peer.block_on_slice = null;
    const t_drop = rt.beginTurn(hist, .{ .think_end = 777 }).?;
    t_drop.enqueueTokens(&.{777});
    t_drop.enqueueTokens(ans[0..64]);
    while (true) {
        rt.mutex.lockUncancelable(testing.io);
        const settled = peer.slice_calls.load(.acquire) >= 2 and t_drop.count == 0 and !t_drop.in_worker;
        rt.mutex.unlock(testing.io);
        if (settled) break;
        std.Thread.yield() catch {};
    }
    peer.entered_drop.store(false, .release);
    peer.release_drop.store(false, .release);
    peer.block_drop.store(true, .release);
    t_drop.finishAsync(false);

    const DrainCtx = struct {
        r: *worker.Runtime,
        done: std.atomic.Value(bool) = .init(false),
        fn run(ctx: *@This()) void {
            ctx.r.drain();
            ctx.done.store(true, .release);
        }
    };
    var dctx: DrainCtx = .{ .r = rt };
    const drain_thread = try std.Thread.spawn(.{}, DrainCtx.run, .{&dctx});
    var drain_joined = false;
    defer {
        peer.release_drop.store(true, .release);
        if (!drain_joined) drain_thread.join();
    }
    while (!peer.entered_drop.load(.acquire)) std.Thread.yield() catch {};
    rt.mutex.lockUncancelable(testing.io);
    const turns_mid_drop = rt.turns.items.len;
    const destroying_mid_drop = rt.destroying;
    rt.mutex.unlock(testing.io);
    try testing.expectEqual(@as(usize, 0), turns_mid_drop);
    try testing.expectEqual(@as(usize, 1), destroying_mid_drop);
    for (0..64) |_| std.Thread.yield() catch {};
    try testing.expect(!dctx.done.load(.acquire));
    peer.release_drop.store(true, .release);
    drain_thread.join();
    drain_joined = true;
    try testing.expect(dctx.done.load(.acquire));
    peer.block_drop.store(false, .release);

    // Claim the earlier partial handoff from rt.registry so live_handles settles to 0.
    const t2 = try testing.allocator.alloc(u32, 112);
    defer testing.allocator.free(t2);
    @memcpy(t2[0..32], hist);
    @memcpy(t2[32..96], ans[0..64]);
    @memset(t2[96..], 5);
    const c = rt.registry.claim(t2, 32).?;
    rt.registry.dropSaved(c.saved);
    try testing.expectEqual(@as(i32, 0), peer.live_handles.load(.acquire));

    // B2b OOM safety: every allocation failure inside createTurn/beginTurn leaves zero leaks.
    const AllocCase = struct {
        fn run(gpa: std.mem.Allocator, p_tr: shadow.PeerTransport) !void {
            const oom_rt = try worker.Runtime.init(gpa, testing.io, .{ .chunk_grid = 32 }, p_tr, 2);
            defer oom_rt.deinit();
            const h = [_]u32{ 1, 2, 3, 4 };
            const close_seq = [_]u32{ 91, 92 };
            const t = try oom_rt.createTurn(&h, .{ .think_end = -1, .think_close = &close_seq });
            t.finishAsync(false);
            oom_rt.drain();
        }
    };
    try testing.checkAllAllocationFailures(testing.allocator, AllocCase.run, .{peer.transport()});
}

test "peer shadow prefill: chunk-grid alignment, overlapping think_close, and direct Yielded error" {
    try testing.expectError(error.InvalidChunkGrid, shadow.Coordinator.init(testing.allocator, .{ .chunk_grid = 0 }, null));
    var peer: MockPeer = .{ .gpa = testing.allocator, .io = testing.io };
    defer peer.deinit();
    var reg = shadow.Registry.init(testing.allocator, testing.io, 4);
    defer reg.deinit();
    var cancel: std.atomic.Value(bool) = .init(false);

    var coord = try shadow.Coordinator.init(testing.allocator, .{ .chunk_grid = 256, .grid_mode = .global_grid }, peer.transport());
    defer coord.deinit();
    const hist = try makeSeq(testing.allocator, 100, 1000);
    defer testing.allocator.free(hist);
    const ans = try makeSeq(testing.allocator, 450, 5000);
    defer testing.allocator.free(ans);

    coord.beginTurn(hist, .{ .think_end = -1, .think_close = &.{ 91, 91, 92 } });
    try testing.expectEqual(shadow.DispatchOutcome.thinking, try coord.onToken(91, &cancel));
    try testing.expectEqual(shadow.DispatchOutcome.thinking, try coord.onToken(91, &cancel));
    try testing.expectEqual(shadow.DispatchOutcome.thinking, try coord.onToken(91, &cancel));
    try testing.expectEqual(shadow.DispatchOutcome.activated, try coord.onToken(92, &cancel));
    _ = try coord.onTokens(ans, &cancel);
    for (peer.recorded.items) |rec| try testing.expectEqual(@as(u32, 0), rec.end_pos % 256);

    const receipt = (try coord.finishEos(&reg, &cancel)).?;
    try testing.expectEqual(@as(u32, 512), receipt.at);
    const full = try testing.allocator.alloc(u32, 520);
    defer testing.allocator.free(full);
    @memcpy(full[0..100], hist);
    @memcpy(full[100..512], ans[0..412]);
    @memset(full[512..], 9);
    const claimed = reg.claim(full, 100).?;
    defer reg.dropSaved(claimed.saved);
    const saved: *const MockSaved = @ptrCast(@alignCast(claimed.saved));
    try testing.expectEqual(coldChunkDigest(hist, ans[0..412], 256, .global_grid), saved.digest);

    peer.yield_on_slice = 1;
    var c2 = try shadow.Coordinator.init(testing.allocator, .{ .chunk_grid = 128 }, peer.transport());
    defer c2.deinit();
    c2.beginTurn(hist, .{ .think_end = 42 });
    try testing.expectEqual(shadow.DispatchOutcome.activated, try c2.onToken(42, &cancel));
    try testing.expectEqual(shadow.DispatchOutcome.dispatched, try c2.onTokens(ans[0..128], &cancel));
    try testing.expectError(error.Yielded, c2.onTokens(ans[128..256], &cancel));
    try testing.expectEqual(shadow.State.preempted, c2.state);
    const partial = (try c2.finishEos(&reg, &cancel)).?;
    try testing.expect(partial.partial and partial.at == 228);

    // Direct Registry salt isolation: salt 42 entry cannot be claimed by null or salt 99.
    const s_toks = [_]u32{ 1, 2, 3, 4 };
    const s_prompt = [_]u32{ 1, 2, 3, 4, 5 };
    const mk = try testing.allocator.create(MockSaved);
    mk.* = .{ .digest = 99, .pos = 4 };
    _ = peer.live_handles.fetchAdd(1, .acq_rel);
    try reg.publish(.{ .saved = @ptrCast(mk), .at = 4, .base_pos = 0, .prefix_tokens = &s_toks, .peer_rank = 1, .partial = false, .cache_salt = 42, .drop_ctx = &peer, .drop_fn = MockPeer.dropFn });
    try testing.expect(reg.claimSalted(&s_prompt, 0, null) == null);
    try testing.expect(reg.claimSalted(&s_prompt, 0, 99) == null);
    const hit = reg.claimSalted(&s_prompt, 0, 42).?;
    reg.dropSaved(hit.saved);
}

test "peer shadow prefill: multi-part portable seams, sub-part chunking, and layout mismatch" {
    const pc = @import("prompt_cache.zig");
    const portable = @import("peer_shadow_portable.zig");
    const MultiPartMock = struct {
        gpa: std.mem.Allocator,
        part_sizes: [3]u64,
        magic: u32 = 0x5446_3350,
        blank_calls: usize = 0,
        gather_part_hits: [3]usize = .{ 0, 0, 0 },
        scatter_part_hits: [3]usize = .{ 0, 0, 0 },

        const SavedBuf = struct {
            data: []u8,
            at: u32,
        };

        fn self_(ptr: *anyopaque) *@This() {
            return @ptrCast(@alignCast(ptr));
        }

        fn checkHeader(buf: []const u8) anyerror!void {
            if (buf.len < 16 or std.mem.readInt(u32, buf[0..4], .little) != 0x5446_3350) return error.BadHeader;
        }

        fn partsFn(ptr: *anyopaque, _: u32, out: *std.ArrayList(pc.rows.image.Part), a: std.mem.Allocator) anyerror!void {
            const m = self_(ptr);
            try out.append(a, .{ .bytes = m.part_sizes[0], .row = 0 });
            try out.append(a, .{ .bytes = m.part_sizes[1], .row = 4 });
            try out.append(a, .{ .bytes = m.part_sizes[2], .row = 0 });
        }

        fn partIndex(m: *const @This(), r: pc.rows.image.Range) !usize {
            var base: u64 = 0;
            for (m.part_sizes, 0..) |sz, idx| {
                if (r.off >= base and r.off < base + sz) {
                    if (r.len == 0 or r.off + r.len > base + sz) return error.CrossPartRangeViolation;
                    return idx;
                }
                base += sz;
            }
            return error.CrossPartRangeViolation;
        }

        fn gatherFn(ptr: *anyopaque, saved: pc.Saved, ranges: []const pc.rows.image.Range, out: []u8) anyerror!void {
            const m = self_(ptr);
            const sb: *const SavedBuf = @ptrCast(@alignCast(saved));
            var o: usize = 0;
            for (ranges) |r| {
                const idx = try m.partIndex(r);
                m.gather_part_hits[idx] += 1;
                const len: usize = @intCast(r.len);
                @memcpy(out[o..][0..len], sb.data[@intCast(r.off)..][0..len]);
                o += len;
            }
        }

        fn blankFn(ptr: *anyopaque, at: u32) anyerror!pc.Saved {
            const m = self_(ptr);
            m.blank_calls += 1;
            const total: usize = @intCast(m.part_sizes[0] + m.part_sizes[1] + m.part_sizes[2]);
            const sb = try m.gpa.create(SavedBuf);
            errdefer m.gpa.destroy(sb);
            const data = try m.gpa.alloc(u8, total);
            @memset(data, 0);
            sb.* = .{ .data = data, .at = at };
            return @ptrCast(sb);
        }

        fn scatterFn(ptr: *anyopaque, saved: pc.Saved, ranges: []const pc.rows.image.Range, in: []const u8) anyerror!void {
            const m = self_(ptr);
            const sb: *SavedBuf = @ptrCast(@alignCast(saved));
            var o: usize = 0;
            for (ranges) |r| {
                const idx = try m.partIndex(r);
                m.scatter_part_hits[idx] += 1;
                const len: usize = @intCast(r.len);
                @memcpy(sb.data[@intCast(r.off)..][0..len], in[o..][0..len]);
                o += len;
            }
        }

        fn dropFn(ptr: *anyopaque, saved: pc.Saved) void {
            const m = self_(ptr);
            const sb: *SavedBuf = @ptrCast(@alignCast(saved));
            m.gpa.free(sb.data);
            m.gpa.destroy(sb);
        }

        fn saveStub(_: *anyopaque, _: ?*anyopaque, _: u32) anyerror!pc.Saved {
            return error.Unsupported;
        }
        fn restoreStub(_: *anyopaque, _: ?*anyopaque, _: pc.Saved) anyerror!void {}
        fn bytesStub(_: *anyopaque, _: u32) u64 {
            return 128;
        }

        const row_img: pc.rows.Image = .{
            .header = .{ .bytes = 16, .check = checkHeader },
            .parts = partsFn,
            .gather = gatherFn,
            .blank = blankFn,
            .scatter = scatterFn,
        };
        const vt: pc.Snapshots.VTable = .{
            .bytes = bytesStub,
            .save = saveStub,
            .restore = restoreStub,
            .drop = dropFn,
            .rows = &row_img,
        };

        fn snapshots(m: *@This()) pc.Snapshots {
            return .{ .ptr = m, .vtable = &vt };
        }
    };

    var src: MultiPartMock = .{ .gpa = testing.allocator, .part_sizes = .{ 16, 64, 48 } };
    var dst_ok: MultiPartMock = .{ .gpa = testing.allocator, .part_sizes = .{ 16, 64, 48 } };
    var dst_bad: MultiPartMock = .{ .gpa = testing.allocator, .part_sizes = .{ 16, 48, 64 } };

    const src_saved = try MultiPartMock.blankFn(&src, 28);
    defer MultiPartMock.dropFn(&src, src_saved);
    const src_buf: *MultiPartMock.SavedBuf = @ptrCast(@alignCast(src_saved));
    std.mem.writeInt(u32, src_buf.data[0..4], 0x5446_3350, .little);
    std.mem.writeInt(u32, src_buf.data[4..8], 28, .little);
    for (src_buf.data[8..], 8..) |*b, idx| b.* = @truncate((idx * 37) ^ 0xa5);

    try testing.expectError(error.SnapshotLayoutMismatch, portable.exportSavedChunked(testing.allocator, src.snapshots(), src_saved, 28, 0));
    const img = try portable.exportSavedChunked(testing.allocator, src.snapshots(), src_saved, 28, 24);
    defer img.deinit();
    try testing.expectEqualSlices(u64, &.{ 16, 64, 48 }, img.part_sizes);
    try testing.expect(src.gather_part_hits[0] == 1 and src.gather_part_hits[1] >= 3 and src.gather_part_hits[2] >= 2);

    try testing.expectError(error.SnapshotLayoutMismatch, portable.importImageChunked(testing.allocator, dst_ok.snapshots(), img, 0));
    try testing.expectError(error.SnapshotLayoutMismatch, portable.importImageChunked(testing.allocator, dst_bad.snapshots(), img, 24));
    try testing.expectEqual(@as(usize, 0), dst_bad.blank_calls);

    const imported = try portable.importImageChunked(testing.allocator, dst_ok.snapshots(), img, 24);
    defer MultiPartMock.dropFn(&dst_ok, imported);
    const dst_buf: *const MultiPartMock.SavedBuf = @ptrCast(@alignCast(imported));
    try testing.expectEqualSlices(u8, src_buf.data, dst_buf.data);
    try testing.expect(dst_ok.scatter_part_hits[0] == 1 and dst_ok.scatter_part_hits[1] >= 3 and dst_ok.scatter_part_hits[2] >= 2);
}

test {
    _ = @import("peer_shadow_live_test.zig");
    _ = @import("peer_shadow_drop_restore_test.zig");
}
