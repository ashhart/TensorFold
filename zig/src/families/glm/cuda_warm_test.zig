//! GLM CUDA warm-turn host tests: pre-open yield/cancel, mid-pass yield mapping, Turn-2 resume and invalidation.
const std = @import("std");
const lanes = @import("lanes");
const api = @import("engine_api");
const cuda_lanes = @import("cuda_lanes.zig");
const engine = @import("cuda_engine.zig");
const fw = @import("cuda_forward.zig");
const prompt_lp = @import("cuda_prompt_logprobs.zig");
const share_mod = @import("cuda_share.zig");
const prompt_cuts = @import("cuda_prompt_cuts.zig");
const drafter_snap = @import("cuda_drafter_snap.zig");
const dflash = @import("dflash.zig");
const a = std.testing.allocator;

const Flag = struct {
    on: bool = false,
    fn check(p: *anyopaque) bool {
        return @as(*@This(), @ptrCast(@alignCast(p))).on;
    }
};

const FakeEngine = struct {
    gpa: std.mem.Allocator = a,
    prompt_logprobs: ?prompt_lp.Want = null,
    stream: struct {
        pub fn synchronize(_: @This()) !void {}
    } = .{},
    waiter: struct {
        pub fn synchronize(_: *@This(), s: anytype) !void {
            return s.synchronize();
        }
    } = .{},
};

const FakeLeader = struct {
    e: *FakeEngine,
    prefills: usize = 0,
    chunks: usize = 0,
    binds: usize = 0,
    gate_error: ?anyerror = null,
    check_cancel: bool = false,

    pub fn bind(x: *@This(), _: u32) !void {
        x.binds += 1;
    }
    pub fn prefill(x: *@This(), _: []const u32, _: ?engine.Resume, cancel: ?engine.Cancel, _: ?engine.Marks) !u32 {
        x.prefills += 1;
        if (x.gate_error) |err| return err;
        if (x.check_cancel) if (cancel) |c| if (c.check(c.ptr)) return error.Cancelled;
        return 42;
    }
    pub fn chunkCapped(x: *@This(), ids: []const u32, at: usize, _: bool, _: ?engine.Resume, cancel: ?engine.Cancel, _: ?engine.Marks, _: u32) !struct { first: ?u32, rows: usize } {
        x.chunks += 1;
        if (x.gate_error) |err| return err;
        if (x.check_cancel) if (cancel) |c| if (c.check(c.ptr)) return error.Cancelled;
        return .{ .first = 42, .rows = ids.len - at };
    }
};

const RecordingAdapter = struct {
    x: FakeLeader,
    lanes: std.AutoHashMapUnmanaged(*const lanes.Stream, cuda_lanes.Lane) = .empty,
    opens: usize = 0,
    image_calls: usize = 0,
    processor_calls: usize = 0,
    next_handle: u64 = 0,

    fn deinit(self: *@This()) void {
        self.lanes.deinit(a);
    }
    pub fn opening(self: *@This(), s: *lanes.Stream) !?engine.Resume {
        self.opens += 1;
        try self.lanes.put(a, s, .{ .slot = 0 });
        return null;
    }
    pub fn images(self: *@This(), _: *lanes.Stream, _: ?engine.Resume) !void {
        self.image_calls += 1;
    }
    pub fn promptProcessor(self: *@This(), _: *lanes.Stream) !void {
        self.processor_calls += 1;
    }
    pub fn marksOf(_: *@This(), _: *lanes.Stream, _: *share_mod.Keeps) ?engine.Marks {
        return null;
    }
    pub fn take(self: *@This(), _: u32) u64 {
        const h = self.next_handle;
        self.next_handle += 1;
        return h;
    }
};

test "GLM warm turns: pre-open yield and cancel stop before opening, rank steps or snapshot restore" {
    var fe: FakeEngine = .{};
    var ad: RecordingAdapter = .{ .x = .{ .e = &fe } };
    defer ad.deinit();
    var yield_flag: Flag = .{ .on = true };
    var cancel_flag: Flag = .{ .on = false };
    var kept: engine.Kept = .{ .id = 7, .at = fw.prefill_rows };
    const ids = [_]u32{ 1, 2, 3, 4, 5, 6 };
    var s = try lanes.Stream.init(a, .{
        .id = "warm-preopen",
        .prompt = &ids,
        .max_new = 0,
        .yield_check = .{ .ptr = &yield_flag, .check = Flag.check },
        .cancel_check = .{ .ptr = &cancel_flag, .check = Flag.check },
        .reuse = .{ .saved = &kept, .at = fw.prefill_rows },
    });
    defer s.deinit(a);

    try std.testing.expectError(error.Yielded, cuda_lanes.Lanes.prefill(&ad, &s));
    try std.testing.expectError(error.Yielded, cuda_lanes.Lanes.prefillStep(&ad, &s, 0));
    try std.testing.expectEqual(@as(usize, 0), ad.opens);
    try std.testing.expectEqual(@as(usize, 0), ad.image_calls);
    try std.testing.expectEqual(@as(usize, 0), ad.processor_calls);
    try std.testing.expectEqual(@as(usize, 0), ad.x.prefills);
    try std.testing.expectEqual(@as(usize, 0), ad.x.chunks);
    try std.testing.expectEqual(@as(usize, 0), ad.lanes.count());

    cancel_flag.on = true;
    try std.testing.expectError(error.Cancelled, cuda_lanes.Lanes.prefill(&ad, &s));
    try std.testing.expectError(error.Cancelled, cuda_lanes.Lanes.prefillStep(&ad, &s, 0));
    try std.testing.expectEqual(@as(usize, 0), ad.opens);

    cancel_flag.on = false;
    yield_flag.on = false;
    try cuda_lanes.Lanes.prefill(&ad, &s);
    try std.testing.expectEqual(@as(usize, 1), ad.opens);
    try std.testing.expectEqual(@as(usize, 1), ad.x.prefills);
    try std.testing.expect(ad.lanes.get(&s).?.first != null);
}

test "GLM warm turns: mid-pass yield maps chunk-gate cancel to Yielded while cancel stays Cancelled" {
    var fe: FakeEngine = .{};
    var ad: RecordingAdapter = .{ .x = .{ .e = &fe, .check_cancel = true } };
    defer ad.deinit();
    const ids = [_]u32{ 1, 2, 3, 4 };
    // Flip yield_check true only after opening() completes, mimicking a foreground arrival mid-pass.
    const MidYield = struct {
        opens: *const usize,
        fn check(p: *anyopaque) bool {
            return @as(*const @This(), @ptrCast(@alignCast(p))).opens.* > 0;
        }
    };
    var mid: MidYield = .{ .opens = &ad.opens };
    var cancel_flag: Flag = .{ .on = false };
    var s = try lanes.Stream.init(a, .{
        .id = "warm-mid",
        .prompt = &ids,
        .max_new = 0,
        .yield_check = .{ .ptr = &mid, .check = MidYield.check },
        .cancel_check = .{ .ptr = &cancel_flag, .check = Flag.check },
    });
    defer s.deinit(a);
    try std.testing.expectError(error.Yielded, cuda_lanes.Lanes.prefill(&ad, &s));
    try std.testing.expectEqual(@as(usize, 1), ad.opens);
    try std.testing.expectEqual(@as(usize, 1), ad.x.prefills);

    ad.opens = 0;
    _ = ad.lanes.remove(&s);
    try std.testing.expectError(error.Yielded, cuda_lanes.Lanes.prefillStep(&ad, &s, 0));
    try std.testing.expectEqual(@as(usize, 1), ad.opens);
    try std.testing.expectEqual(@as(usize, 1), ad.x.chunks);

    ad.opens = 0;
    _ = ad.lanes.remove(&s);
    ad.x.gate_error = error.GpuFailed;
    try std.testing.expectError(error.GpuFailed, cuda_lanes.Lanes.prefill(&ad, &s));
    try std.testing.expectEqual(@as(usize, 1), ad.opens);
}

test "GLM warm turns: DFlash2 ring policy enables single-rank warm turns and spans home slot on copy-out" {
    try std.testing.expect(drafter_snap.enabled(0, 1, false));
    try std.testing.expect(drafter_snap.enabled(0, 1, true));
    try std.testing.expect(!drafter_snap.enabled(0, 2, false));
    try std.testing.expect(drafter_snap.enabled(0, 2, true));
    try std.testing.expect(!drafter_snap.enabled(1, 2, true));
    try std.testing.expect(!drafter_snap.enabled(1, 2, false));

    const Slot = struct { ring: ?struct { ptr: u64 }, from: i64 = 0, v_rows: usize = 0 };
    const Drafter = struct {
        slots: [2]Slot = .{ .{ .ring = .{ .ptr = 0xAA00 }, .from = 128 }, .{ .ring = .{ .ptr = 0xBB00 }, .from = 999 } },
        queried: [2]usize = .{ 0, 0 },
        pub fn snapshotSlot(d: *@This(), slot: u32) !*Slot {
            d.queried[slot] += 1;
            return &d.slots[slot];
        }
    };
    const Part = struct { live: u64, len: usize };
    const Plan = struct { parts: [2]Part = undefined, count: usize = 0, len: usize = 0 };
    const Fake = struct { drafter: ?*Drafter, slot: u32 = 1 };
    var dr: Drafter = .{};
    var e: Fake = .{ .drafter = &dr, .slot = 1 };
    var plan: Plan = .{};
    const from = try drafter_snap.spanAt(&e, 0, &plan);
    try std.testing.expectEqual(@as(i64, 128), from);
    try std.testing.expectEqual(@as(usize, 1), dr.queried[0]);
    try std.testing.expectEqual(@as(usize, 0), dr.queried[1]);
    try std.testing.expectEqual(@as(u64, 0xAA00), plan.parts[0].live);
    try std.testing.expectEqual(@as(usize, dflash.ring_bytes), plan.len);
}

const CudaSnap = struct {
    id: u64,
    at: u32,
    below: u64,
    tokens: []u32,
    valid: bool = true,
};

const CudaHostFake = struct {
    target: lanes.fake.Fake = .{ .gpa = a },
    table: lanes.backend.Backend.VTable = undefined,
    snaps: std.AutoHashMapUnmanaged(u64, *CudaSnap) = .empty,
    next_id: u64 = 1,
    lanes: std.AutoHashMapUnmanaged(*const lanes.Stream, cuda_lanes.Lane) = .empty,
    x: CudaHostLeader = undefined,
    e: FakeEngine = .{},
    opens: usize = 0,
    restores: usize = 0,
    on_chunk: ?*const fn (*anyopaque, *lanes.Stream) void = null,
    on_chunk_ctx: ?*anyopaque = null,

    const CudaHostLeader = struct {
        parent: *CudaHostFake,
        e: *FakeEngine,
        pub fn prefill(x: *@This(), ids: []const u32, from: ?engine.Resume, cancel: ?engine.Cancel, marks: ?engine.Marks) !u32 {
            const self = x.parent;
            const s: *lanes.Stream = @ptrCast(@alignCast(cancel.?.ptr.?));
            const lane = self.target.lanes.getPtr(s).?;
            var at: usize = if (from) |r| r.at else 0;
            while (at < ids.len) {
                if (marks) |m| if (at > 0 and std.mem.indexOfScalar(u32, m.at, @intCast(at)) != null) m.call(m.ctx, @intCast(at));
                if (cancel.?.check(cancel.?.ptr)) {
                    if (marks) |m| if (m.interrupted) |save_prefix| if (at > 0 and prompt_cuts.coldCut(ids.len, s.chunks, at)) save_prefix(m.ctx, @intCast(at));
                    return error.Cancelled;
                }
                const end = prompt_cuts.nextCut(ids.len, s.chunks, at);
                try lane.history.appendSlice(a, ids[at..end]);
                at = end;
                s.fill_at.store(@intCast(at), .monotonic);
                if (self.on_chunk) |cb| cb(self.on_chunk_ctx.?, s);
            }
            return lanes.fake.next(lane.history.items, s.sampling, lane.history.items.len);
        }
    };

    fn init(self: *@This()) void {
        self.x = .{ .parent = self, .e = &self.e };
    }
    fn deinit(self: *@This()) void {
        var it = self.snaps.valueIterator();
        while (it.next()) |sp| {
            a.free(sp.*.tokens);
            a.destroy(sp.*);
        }
        self.snaps.deinit(a);
        self.lanes.deinit(a);
        self.target.deinit();
    }
    fn fromPtr(ptr: *anyopaque) *@This() {
        const target: *lanes.fake.Fake = @ptrCast(@alignCast(ptr));
        return @fieldParentPtr("target", target);
    }
    fn backend(self: *@This()) lanes.backend.Backend {
        const b = self.target.backend();
        self.table = b.vtable.*;
        self.table.prefill = prefillVtable;
        self.table.release = releaseVtable;
        return .{ .ptr = &self.target, .vtable = &self.table };
    }
    fn prefillVtable(ptr: *anyopaque, s: *lanes.Stream) anyerror!void {
        return cuda_lanes.Lanes.prefill(fromPtr(ptr), s);
    }
    fn releaseVtable(ptr: *anyopaque, s: *lanes.Stream) void {
        const self = fromPtr(ptr);
        _ = self.lanes.remove(s);
        self.target.backend().release(s);
    }
    pub fn opening(self: *@This(), s: *lanes.Stream) !?engine.Resume {
        self.opens += 1;
        self.target.backend().release(s);
        const got = try self.target.lanes.getOrPut(a, s);
        got.value_ptr.* = .{};
        try self.lanes.put(a, s, .{ .slot = 0 });
        s.cached = 0;
        if (s.reuse.saved) |saved| {
            const snap: *CudaSnap = @ptrCast(@alignCast(saved));
            if (snap.valid and self.snaps.get(snap.id) == snap and prompt_cuts.resumes(s.prompt_len, s.chunks, snap.at, snap.below)) {
                self.restores += 1;
                try got.value_ptr.history.appendSlice(a, snap.tokens);
                s.cached = snap.at;
                s.fill_at.store(snap.at, .monotonic);
                return .{ .id = snap.id, .at = snap.at };
            }
            s.reuse_failed = true;
            s.reuse_error = if (!snap.valid) error.SnapshotStale else error.SnapshotOutOfStep;
        }
        return null;
    }
    pub fn images(_: *@This(), _: *lanes.Stream, _: ?engine.Resume) !void {}
    pub fn promptProcessor(_: *@This(), _: *lanes.Stream) !void {}
    pub fn marksOf(_: *@This(), s: *lanes.Stream, _: *share_mod.Keeps) ?engine.Marks {
        const hook = s.reuse.hook orelse return null;
        const Bridge = struct {
            fn call(ctx: *anyopaque, at: u32) void {
                const st: *lanes.Stream = @ptrCast(@alignCast(ctx));
                if (st.reuse.hook) |h| h.at(h.ptr, st, at);
            }
            fn interrupted(ctx: *anyopaque, at: u32) void {
                const st: *lanes.Stream = @ptrCast(@alignCast(ctx));
                st.keepInterruptedPrefill(at);
            }
        };
        _ = hook;
        return .{ .at = s.reuse.marks, .ctx = s, .call = Bridge.call, .interrupted = Bridge.interrupted };
    }
    pub fn take(_: *@This(), tok: u32) u64 {
        return tok;
    }
    fn snapBytes(_: *anyopaque, at: u32) u64 {
        return 64 + 4 * @as(u64, at);
    }
    fn snapSave(ptr: *anyopaque, owner: ?*anyopaque, at: u32) anyerror!api.prompt_cache.Saved {
        const self: *@This() = @ptrCast(@alignCast(ptr));
        const s: *lanes.Stream = @ptrCast(@alignCast(owner.?));
        const lane = self.target.lanes.get(s) orelse return error.UnknownStream;
        if (lane.history.items.len != at) return error.NotAtMark;
        const snap = try a.create(CudaSnap);
        errdefer a.destroy(snap);
        const toks = try a.dupe(u32, lane.history.items[0..at]);
        errdefer a.free(toks);
        snap.* = .{ .id = self.next_id, .at = at, .below = prompt_cuts.below(s.chunks, at), .tokens = toks };
        try self.snaps.put(a, snap.id, snap);
        self.next_id += 1;
        return snap;
    }
    fn snapRestore(_: *anyopaque, _: ?*anyopaque, _: api.prompt_cache.Saved) anyerror!void {
        return error.BackendRestores;
    }
    fn snapDrop(ptr: *anyopaque, saved: api.prompt_cache.Saved) void {
        const self: *@This() = @ptrCast(@alignCast(ptr));
        const snap: *CudaSnap = @ptrCast(@alignCast(saved));
        _ = self.snaps.remove(snap.id);
        a.free(snap.tokens);
        a.destroy(snap);
    }
};

const SinkBox = struct {
    mutex: std.Io.Mutex = .init,
    done: ?api.Reason = null,
    cached: u32 = 0,
    tokens: std.ArrayList(u32) = .empty,
    bad: bool = false,
    fn deinit(b: *@This()) void {
        b.tokens.deinit(a);
    }
    fn event(ctx: *anyopaque, _: api.Id, e: *const api.Event) void {
        const b: *@This() = @ptrCast(@alignCast(ctx));
        b.mutex.lockUncancelable(std.testing.io);
        defer b.mutex.unlock(std.testing.io);
        switch (e.*) {
            .prefilled => |c| b.cached = c,
            .tokens => |ts| b.tokens.appendSlice(a, ts) catch {
                b.bad = true;
            },
            .finished => |f| b.done = f.reason,
            else => {},
        }
    }
    fn wait(b: *@This()) api.Reason {
        while (true) {
            b.mutex.lockUncancelable(std.testing.io);
            const d = b.done;
            b.mutex.unlock(std.testing.io);
            if (d) |r| return r;
            std.Io.sleep(std.testing.io, .fromMilliseconds(1), .awake) catch {};
        }
    }
};

fn cudaCold(prompt: []const u32, sampling: ?lanes.Sampling, max_new: u32) ![]u32 {
    var fake: CudaHostFake = .{};
    fake.init();
    defer fake.deinit();
    var cfg = try lanes.Config.init(a, .{ .exact_width = 8, .hidden_rows = true, .streams_exact = true }, 8, 7);
    defer cfg.deinit(a);
    var clock: lanes.fake.FixedClock = .{};
    var core = lanes.Engine.init(a, &cfg, fake.backend(), clock.clock());
    defer core.deinit();
    var host = api.LaneHost.init(a, std.testing.io, &core, .{ .lanes = 2 });
    try host.start();
    defer host.stop();
    var box: SinkBox = .{};
    defer box.deinit();
    const req: api.Request = .{ .prompt = prompt, .max_tokens = max_new, .sampling = sampling };
    try host.engine().submit(1, &req, .{ .ctx = &box, .event = SinkBox.event });
    try std.testing.expectEqual(api.Reason.length, box.wait());
    try std.testing.expect(!box.bad and box.cached == 0);
    return a.dupe(u32, box.tokens.items);
}

test "GLM warm turns: CUDA host adapter captures grid warm cut, resumes bit-exact, yields and invalidates" {
    const m = fw.prefill_rows;
    const samplings = [_]?lanes.Sampling{ null, .{ .seed = 77, .temperature = 1.0 } };
    for (samplings) |sampling| {
        var fake: CudaHostFake = .{};
        fake.init();
        defer fake.deinit();
        var cfg = try lanes.Config.init(a, .{ .exact_width = 8, .hidden_rows = true, .streams_exact = true }, 8, 7);
        defer cfg.deinit(a);
        var clock: lanes.fake.FixedClock = .{};
        var core = lanes.Engine.init(a, &cfg, fake.backend(), clock.clock());
        defer core.deinit();
        const rules: api.prompt_cache.Rules = .{ .lookahead = 1, .planned = true, .grid = m, .min_prompt = 0, .warm = .waits, .warm_usable = true };
        var store = api.prompt_cache.Store.init(a, .{ .ptr = &fake, .vtable = &.{ .bytes = CudaHostFake.snapBytes, .save = CudaHostFake.snapSave, .restore = CudaHostFake.snapRestore, .drop = CudaHostFake.snapDrop } }, rules, 1 << 24);
        defer store.deinit();
        var host = api.LaneHost.init(a, std.testing.io, &core, .{ .lanes = 2, .prompt_cache = true, .warm_turns = true });
        host.cache = &store;
        host.warm_quiet = 10 * std.time.ns_per_ms;
        try host.start();
        defer host.stop();

        const p1 = try a.alloc(u32, m + 300);
        defer a.free(p1);
        for (p1, 0..) |*t, i| t.* = @intCast((i * 17 + 5) % 97);
        var b1: SinkBox = .{};
        defer b1.deinit();
        const req1: api.Request = .{ .prompt = p1, .max_tokens = 12, .sampling = sampling, .history_len = @intCast(p1.len - 16) };
        try host.engine().submit(1, &req1, .{ .ctx = &b1, .event = SinkBox.event });
        try std.testing.expectEqual(api.Reason.length, b1.wait());
        try std.testing.expect(!b1.bad and b1.cached == 0 and b1.tokens.items.len == 12);

        const warm_ids = try a.alloc(u32, 2 * m + 64);
        defer a.free(warm_ids);
        @memcpy(warm_ids[0..p1.len], p1);
        @memcpy(warm_ids[p1.len..][0..b1.tokens.items.len], b1.tokens.items);
        for (warm_ids[p1.len + b1.tokens.items.len ..], 0..) |*t, i| t.* = @intCast((i * 7 + 13) % 97);
        var bw: SinkBox = .{};
        defer bw.deinit();
        const warm_req: api.Request = .{ .prompt = warm_ids, .max_tokens = 0, .background = true, .born = @intCast(p1.len), .history_len = @intCast(warm_ids.len) };
        try host.engine().submit(2, &warm_req, .{ .ctx = &bw, .event = SinkBox.event });
        try std.testing.expectEqual(api.Reason.length, bw.wait());
        try std.testing.expect(!bw.bad);

        const p2 = try a.alloc(u32, warm_ids.len + 128);
        defer a.free(p2);
        @memcpy(p2[0..warm_ids.len], warm_ids);
        for (p2[warm_ids.len..], 0..) |*t, i| t.* = @intCast((i * 23 + 9) % 97);
        const cold = try cudaCold(p2, sampling, 12);
        defer a.free(cold);

        var b2: SinkBox = .{};
        defer b2.deinit();
        const req2: api.Request = .{ .prompt = p2, .max_tokens = 12, .sampling = sampling, .history_len = @intCast(warm_ids.len) };
        try host.engine().submit(3, &req2, .{ .ctx = &b2, .event = SinkBox.event });
        try std.testing.expectEqual(api.Reason.length, b2.wait());
        try std.testing.expect(!b2.bad);
        try std.testing.expectEqual(@as(u32, 2 * m), b2.cached);
        try std.testing.expect(b2.cached > p1.len);
        try std.testing.expectEqualSlices(u32, cold, b2.tokens.items);

        // Invalidate the kept snapshots on the backend: next Turn-2 falls back to cold prefill with exact tokens.
        var sit = fake.snaps.valueIterator();
        while (sit.next()) |sp| sp.*.valid = false;
        var b3: SinkBox = .{};
        defer b3.deinit();
        try host.engine().submit(4, &req2, .{ .ctx = &b3, .event = SinkBox.event });
        try std.testing.expectEqual(api.Reason.length, b3.wait());
        try std.testing.expect(!b3.bad and b3.cached == 0);
        try std.testing.expectEqualSlices(u32, cold, b3.tokens.items);
    }
}

test "GLM warm turns: CUDA host adapter yields mid-pass to foreground arrival and records yield" {
    const m = fw.prefill_rows;
    var fake: CudaHostFake = .{};
    fake.init();
    defer fake.deinit();
    var cfg = try lanes.Config.init(a, .{ .exact_width = 8, .hidden_rows = true, .streams_exact = true }, 8, 7);
    defer cfg.deinit(a);
    var clock: lanes.fake.FixedClock = .{};
    var core = lanes.Engine.init(a, &cfg, fake.backend(), clock.clock());
    defer core.deinit();
    const rules: api.prompt_cache.Rules = .{ .lookahead = 1, .planned = true, .grid = m, .min_prompt = 0, .warm = .waits, .warm_usable = true };
    var store = api.prompt_cache.Store.init(a, .{ .ptr = &fake, .vtable = &.{ .bytes = CudaHostFake.snapBytes, .save = CudaHostFake.snapSave, .restore = CudaHostFake.snapRestore, .drop = CudaHostFake.snapDrop } }, rules, 1 << 24);
    defer store.deinit();
    var host = api.LaneHost.init(a, std.testing.io, &core, .{ .lanes = 2, .prompt_cache = true, .warm_turns = true });
    host.cache = &store;
    host.warm_quiet = 1 * std.time.ns_per_ms;

    const warm_ids = try a.alloc(u32, 3 * m + 16);
    defer a.free(warm_ids);
    for (warm_ids, 0..) |*t, i| t.* = @intCast((i * 13 + 1) % 97);
    var bw: SinkBox = .{};
    defer bw.deinit();
    var bf: SinkBox = .{};
    defer bf.deinit();
    const fg_req: api.Request = .{ .prompt = warm_ids[0 .. m + 32], .max_tokens = 8 };
    const Arrival = struct {
        engine: api.Engine,
        req: *const api.Request,
        box: *SinkBox,
        sent: bool = false,
        fn hook(ctx: *anyopaque, s: *lanes.Stream) void {
            const p: *@This() = @ptrCast(@alignCast(ctx));
            if (p.sent or s.max_new != 0) return;
            p.sent = true;
            p.engine.submit(2, p.req, .{ .ctx = p.box, .event = SinkBox.event }) catch {};
        }
    };
    var arrival: Arrival = .{ .engine = host.engine(), .req = &fg_req, .box = &bf };
    fake.on_chunk = Arrival.hook;
    fake.on_chunk_ctx = &arrival;
    try host.start();
    defer host.stop();

    const warm_req: api.Request = .{ .prompt = warm_ids, .max_tokens = 0, .background = true, .history_len = @intCast(warm_ids.len) };
    try host.engine().submit(1, &warm_req, .{ .ctx = &bw, .event = SinkBox.event });
    try std.testing.expectEqual(api.Reason.cancelled, bw.wait());
    try std.testing.expectEqual(api.Reason.length, bf.wait());
    try std.testing.expect(!bf.bad and bf.tokens.items.len == 8);
    try std.testing.expectEqual(@as(u32, m), bf.cached);
    try std.testing.expect(host.load.yields >= 1);
}
