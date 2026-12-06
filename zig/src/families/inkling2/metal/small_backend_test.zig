//! End-to-end Metal serving tests for Inkling 2 Small EXL3: lane engine, prompt cache restore and 4-stream concurrency.
const std = @import("std");
const mtl = @import("metal");
const lanes = @import("lanes");
const api = @import("engine_api");
const st = @import("small_state.zig");
const fwd = @import("small_forward.zig");
const draws = @import("draw.zig");
const backend = @import("small_backend.zig");
const synth = @import("small_forward_test.zig");

const t = std.testing;
const gpa = t.allocator;
const io = t.io;

const Reply = struct {
    mutex: std.Io.Mutex = .init,
    tokens: std.ArrayList(u32) = .empty,
    rows: std.ArrayList(lanes.LogprobRow) = .empty,
    cached: ?u32 = null,
    done: ?api.Reason = null,

    fn event(ptr: *anyopaque, _: api.Id, item: *const api.Event) void {
        const self: *Reply = @ptrCast(@alignCast(ptr));
        self.mutex.lockUncancelable(io);
        defer self.mutex.unlock(io);
        switch (item.*) {
            .tokens => |ids| self.tokens.appendSlice(gpa, ids) catch {},
            .logprobs => |rows| self.rows.appendSlice(gpa, rows) catch {},
            .prefilled => |n| self.cached = n,
            .finished => |f| self.done = f.reason,
            else => {},
        }
    }

    fn wait(self: *Reply) !api.Reason {
        for (0..60_000) |_| {
            self.mutex.lockUncancelable(io);
            const done = self.done;
            self.mutex.unlock(io);
            if (done) |reason| return reason;
            std.Io.sleep(io, .fromMilliseconds(1), .awake) catch {};
        }
        return error.Timeout;
    }

    fn deinit(self: *Reply) void {
        self.tokens.deinit(gpa);
        self.rows.deinit(gpa);
    }
};

fn serialDecode(b: lanes.backend.Backend, ids: []const u32, max_new: usize, out: []u32) !lanes.LogprobRow {
    var s = try lanes.Stream.init(gpa, .{ .id = "serial", .prompt = ids, .max_new = @intCast(max_new), .drafts = false, .logprobs = 2 });
    defer s.deinit(gpa);
    try b.prefill(&s);
    defer b.release(&s);
    var next = try b.read(try b.first(&s, ids.len));
    const first = try b.firstRow(&s);
    out[0] = next;
    for (1..max_new) |i| {
        next = try b.read(try b.queue(&s, .{ .value = next }, ids.len + i));
        out[i] = next;
    }
    return first;
}

test "inkling2 small: LaneHost serving (solo, prompt-cache resume, and 4 concurrent streams) is bit-exact" {
    const device = mtl.Device.init() catch return error.SkipZigTest;
    const queue = device.queue() catch {
        device.deinit();
        return error.SkipZigTest;
    };
    const m = try synth.buildSyntheticModel(gpa, device, queue);
    defer m.deinit();

    const max_new = 6;
    const capacity = 64;
    const batch_rows = 16;
    const prompt_rows = 8;
    const budget: u64 = 1 << 30;

    const metal = try backend.Metal.initFor(gpa, m, .{ .capacity = capacity, .streams = 4, .budget = budget }, batch_rows, prompt_rows);
    defer metal.deinit();

    // 1. Serial baseline for 4 distinct prompts (lengths 4, 5, 6, 7).
    const p0 = [_]u32{ 3, 17, 42, 7 };
    const p1 = [_]u32{ 3, 17, 42, 7, 55 };
    const p2 = [_]u32{ 3, 17, 42, 7, 55, 12 };
    const p3 = [_]u32{ 9, 21, 33, 44, 51, 2, 18 };
    const prompts = [_][]const u32{ &p0, &p1, &p2, &p3 };

    var want_toks: [4][max_new]u32 = undefined;
    var want_first: [4]lanes.LogprobRow = undefined;
    for (prompts, 0..) |pr, i| {
        want_first[i] = try serialDecode(metal.backend(), pr, max_new, &want_toks[i]);
    }

    // 2. Spin up LaneHost + prompt cache store (grid = 4 so p0 caches at 4 and p1/p2 resume from it).
    var cfg = try lanes.Config.init(gpa, metal.facts(), st.window_rows, st.window_rows - 1);
    defer cfg.deinit(gpa);
    var clock: lanes.backend.WallClock = .{ .io = io };
    var core = lanes.Engine.init(gpa, &cfg, metal.backend(), clock.clock());
    defer core.deinit();
    var host = api.LaneHost.init(gpa, io, &core, .{
        .lanes = 4,
        .context_window = capacity,
        .prefill_step = prompt_rows,
        .decode_share = 0.5,
        .structures = true,
        .logprobs = true,
    });
    const M = backend.Metal;
    var store = api.prompt_cache.Store.init(gpa, .{
        .ptr = metal,
        .vtable = &.{ .bytes = M.snapBytes, .save = M.snapSave, .restore = M.snapRestore, .drop = M.snapDrop },
    }, .{ .lookahead = 0, .planned = true, .grid = 4, .min_gap = 4, .min_prompt = 0, .tail = true }, budget);
    defer store.deinit();
    host.cache = &store;
    try host.start();
    defer host.stop();

    // 3. Seed prompt cache on a raw completion (history_len = 0, tail snaps to grid = 4) and resume bit-for-bit.
    {
        var r_fresh: Reply = .{};
        defer r_fresh.deinit();
        const req_fresh: api.Request = .{ .prompt = &p2, .max_tokens = max_new, .drafts = false, .logprobs = 2 };
        try host.engine().submit(1, &req_fresh, .{ .ctx = &r_fresh, .event = Reply.event });
        try t.expectEqual(api.Reason.length, try r_fresh.wait());
        try t.expectEqual(@as(?u32, 0), r_fresh.cached);
        try t.expectEqualSlices(u32, &want_toks[2], r_fresh.tokens.items);
        try t.expectEqual(@as(u32, @bitCast(want_first[2].logprob)), @as(u32, @bitCast(r_fresh.rows.items[0].logprob)));

        var r_resumed: Reply = .{};
        defer r_resumed.deinit();
        const req_resumed: api.Request = .{ .prompt = &p2, .max_tokens = max_new, .drafts = false, .logprobs = 2 };
        try host.engine().submit(2, &req_resumed, .{ .ctx = &r_resumed, .event = Reply.event });
        try t.expectEqual(api.Reason.length, try r_resumed.wait());
        try t.expectEqual(@as(?u32, 4), r_resumed.cached);
        try t.expectEqualSlices(u32, &want_toks[2], r_resumed.tokens.items);
        try t.expectEqual(@as(u32, @bitCast(want_first[2].logprob)), @as(u32, @bitCast(r_resumed.rows.items[0].logprob)));
    }

    // 4. Concurrent 4-stream batch: all 4 prompts served concurrently must match solo bit-for-bit.
    var reqs: [4]api.Request = undefined;
    var replies: [4]Reply = .{ .{}, .{}, .{}, .{} };
    defer for (&replies) |*r| r.deinit();
    for (prompts, 0..) |pr, i| {
        reqs[i] = .{ .prompt = pr, .max_tokens = max_new, .drafts = false, .logprobs = 2 };
        try host.engine().submit(10 + i, &reqs[i], .{ .ctx = &replies[i], .event = Reply.event });
    }
    for (&replies, 0..) |*r, i| {
        try t.expectEqual(api.Reason.length, try r.wait());
        try t.expectEqualSlices(u32, &want_toks[i], r.tokens.items);
        try t.expectEqual(@as(u32, @bitCast(want_first[i].logprob)), @as(u32, @bitCast(r.rows.items[0].logprob)));
    }
}

test "inkling2 small: verify partial commit/rollback and boundary refusals preserve state" {
    const device = mtl.Device.init() catch return error.SkipZigTest;
    const queue = device.queue() catch {
        device.deinit();
        return error.SkipZigTest;
    };
    const m = try synth.buildSyntheticModel(gpa, device, queue);
    defer m.deinit();

    const capacity = 32;
    const batch_rows = 8;
    const prompt_rows = 8;
    const budget: u64 = 1 << 30;
    const metal = try backend.Metal.initFor(gpa, m, .{ .capacity = capacity, .streams = 4, .budget = budget }, batch_rows, prompt_rows);
    defer metal.deinit();
    const b = metal.backend();

    const prompt = [_]u32{ 3, 17, 42, 7 };
    var want: [6]u32 = undefined;
    _ = try serialDecode(b, &prompt, want.len, &want);

    // Partial accept (2 of 4 verified rows) followed by continued decode must match serialDecode bit-for-bit.
    var s = try lanes.Stream.init(gpa, .{ .id = "partial", .prompt = &prompt, .max_new = 6, .drafts = false });
    defer s.deinit(gpa);
    try b.prefill(&s);
    defer b.release(&s);
    const first_tok = try b.read(try b.first(&s, prompt.len));
    try t.expectEqual(want[0], first_tok);

    const bogus_drafts = [_]u32{ want[1], 63, 62 };
    const positions = [_]u64{ prompt.len + 1, prompt.len + 2, prompt.len + 3, prompt.len + 4 };
    var sampled: [4]u32 = undefined;
    var drafts_out: [3]u32 = undefined;
    const win = [_]lanes.backend.Window{.{
        .stream = &s,
        .pending = first_tok,
        .tokens = &bogus_drafts,
        .held = 0,
        .parents = null,
        .positions = &positions,
    }};
    var ver = [_]lanes.backend.Verified{.{ .sampled = &sampled, .drafts = &drafts_out, .rows = &.{} }};
    try b.verify(&win, &ver);
    try t.expectEqual(want[1], sampled[0]);
    try t.expectEqual(want[2], sampled[1]);
    // Commit only the first 2 rows (rolling back the speculative tail) and continue decoding.
    try b.keep(&win, &.{&.{ 0, 1 }});
    var next = sampled[1];
    try t.expectEqual(want[2], next);
    for (3..want.len) |i| {
        next = try b.read(try b.queue(&s, .{ .value = next }, prompt.len + i));
        try t.expectEqual(want[i], next);
    }

    // Defensive boundary refusals: out-of-vocab prompt token and duplicate stream in verify/keep leave state clean.
    const bad_prompt = [_]u32{ 3, 999 };
    var s_bad = try lanes.Stream.init(gpa, .{ .id = "bad_tok", .prompt = &bad_prompt, .max_new = 2, .drafts = false });
    defer s_bad.deinit(gpa);
    const held_before = metal.held;
    try t.expectError(error.InvalidInklingToken, b.prefill(&s_bad));
    try t.expectEqual(held_before, metal.held);

    // Duplicate stream in verifyFn must fail before calling begin on either entry.
    var s2 = try lanes.Stream.init(gpa, .{ .id = "dup", .prompt = &prompt, .max_new = 4, .drafts = false });
    defer s2.deinit(gpa);
    try b.prefill(&s2);
    defer b.release(&s2);
    const p1 = [_]u64{prompt.len + 1};
    var out_s1: [1]u32 = undefined;
    var out_s2: [1]u32 = undefined;
    const dup_wins = [_]lanes.backend.Window{
        .{ .stream = &s2, .pending = 1, .tokens = &.{}, .held = 0, .parents = null, .positions = &p1 },
        .{ .stream = &s2, .pending = 1, .tokens = &.{}, .held = 0, .parents = null, .positions = &p1 },
    };
    var dup_ver = [_]lanes.backend.Verified{
        .{ .sampled = &out_s1, .drafts = &.{}, .rows = &.{} },
        .{ .sampled = &out_s2, .drafts = &.{}, .rows = &.{} },
    };
    try t.expectError(error.DuplicateInklingStream, b.verify(&dup_wins, &dup_ver));
    // Verify stream s2 was not left with an open transaction.
    try t.expectEqual(@as(?usize, null), metal.caches.get(&s2).?.pending);

    // Out-of-bounds token in verifyFn must also fail before begin.
    const oob_wins = [_]lanes.backend.Window{.{ .stream = &s2, .pending = 999, .tokens = &.{}, .held = 0, .parents = null, .positions = &p1 }};
    var oob_ver = [_]lanes.backend.Verified{.{ .sampled = &out_s1, .drafts = &.{}, .rows = &.{} }};
    try t.expectError(error.InvalidInklingToken, b.verify(&oob_wins, &oob_ver));
    try t.expectEqual(@as(?usize, null), metal.caches.get(&s2).?.pending);

    // Context-full queueFn must return Inkling2ContextFull.
    var s_full = try lanes.Stream.init(gpa, .{ .id = "full", .prompt = &prompt, .max_new = 0, .drafts = false });
    defer s_full.deinit(gpa);
    try b.prefill(&s_full);
    defer b.release(&s_full);
    try t.expectError(error.Inkling2ContextFull, b.queue(&s_full, .{ .value = 1 }, prompt.len + 1));

    // keepFn must validate all windows atomically before committing any stream.
    var s3 = try lanes.Stream.init(gpa, .{ .id = "atom", .prompt = &prompt, .max_new = 4, .drafts = false });
    defer s3.deinit(gpa);
    try b.prefill(&s3);
    defer b.release(&s3);
    const pair_wins = [_]lanes.backend.Window{
        .{ .stream = &s2, .pending = 1, .tokens = &.{}, .held = 0, .parents = null, .positions = &p1 },
        .{ .stream = &s3, .pending = 2, .tokens = &.{}, .held = 0, .parents = null, .positions = &p1 },
    };
    var pair_ver = [_]lanes.backend.Verified{
        .{ .sampled = &out_s1, .drafts = &.{}, .rows = &.{} },
        .{ .sampled = &out_s2, .drafts = &.{}, .rows = &.{} },
    };
    try b.verify(&pair_wins, &pair_ver);
    // Second path is empty -> UnsupportedInklingWindow; neither s2 nor s3 should be committed.
    try t.expectError(error.UnsupportedInklingWindow, b.keep(&pair_wins, &.{ &.{0}, &.{} }));
    try t.expectEqual(@as(?usize, 1), metal.caches.get(&s2).?.pending);
    try t.expectEqual(@as(?usize, 1), metal.caches.get(&s3).?.pending);
    try t.expectEqual(prompt.len, metal.caches.get(&s2).?.len);
    try t.expectEqual(prompt.len, metal.caches.get(&s3).?.len);
    // Valid keep succeeds cleanly on both streams.
    try b.keep(&pair_wins, &.{ &.{0}, &.{0} });
    try t.expectEqual(prompt.len + 1, metal.caches.get(&s2).?.len);
    try t.expectEqual(prompt.len + 1, metal.caches.get(&s3).?.len);
}

test "inkling2 small: failed snapshot restore zeroes conv state before fresh prefill" {
    const device = mtl.Device.init() catch return error.SkipZigTest;
    const queue = device.queue() catch {
        device.deinit();
        return error.SkipZigTest;
    };
    const m = try synth.buildSyntheticModel(gpa, device, queue);
    defer m.deinit();

    const metal = try backend.Metal.initFor(gpa, m, .{ .capacity = 32, .streams = 2, .budget = 1 << 30 }, 8, 8);
    defer metal.deinit();

    const prompt = [_]u32{ 3, 17, 42, 7 };
    var want: [4]u32 = undefined;
    _ = try serialDecode(metal.backend(), &prompt, want.len, &want);

    var s = try lanes.Stream.init(gpa, .{ .id = "restore_fail", .prompt = &prompt, .max_new = 4, .drafts = false });
    defer s.deinit(gpa);
    const cache = try metal.createCache(prompt.len + 4);
    defer {
        cache.deinit();
        gpa.destroy(cache);
    }

    // Dirty cache.conv with non-zero bytes to simulate a partial GPU restore before failure.
    {
        const pool = mtl.objc.Pool.push();
        defer pool.pop();
        const cb = queue.commandBuffer();
        const e = cb.blit();
        e.fill(cache.conv, 0, cache.conv_total_bytes, 0x3f);
        e.end();
        cb.commit();
        cb.wait();
    }

    var bad_snap: backend.SavedSnap = .{ .target = .{ .buf = undefined, .at = 2, .bytes = 0, .freed = true } };
    try metal.restoreOrReset(cache, &s, &bad_snap);
    try t.expect(s.reuse_failed);
    try t.expectEqual(@as(usize, 0), cache.len);

    // Every byte of cache.conv must be zeroed so the fallback prefill matches a fresh stream.
    const readback = try device.buffer(cache.conv_total_bytes, mtl.ResourceOptions.shared);
    defer readback.deinit();
    {
        const pool = mtl.objc.Pool.push();
        defer pool.pop();
        const cb = queue.commandBuffer();
        const e = cb.blit();
        e.copy(cache.conv, 0, readback, 0, cache.conv_total_bytes);
        e.end();
        cb.commit();
        cb.wait();
    }
    for (readback.slice(u8, cache.conv_total_bytes)) |byte| try t.expectEqual(@as(u8, 0), byte);
    try fwd.run(m, &metal.scratch, cache, &prompt, .{});
    try t.expectEqual(want[0], draws.greedyArgmax(cache.logits.slice(f32, m.config.text.unpadded_vocab)));
}
