//! Non-grid warm endpoint preservation and dual-branch (keep_reply + warm.reply) retention on planned stores.
const std = @import("std");
const t = std.testing;
const lanes = @import("lanes");
const api = @import("engine_api.zig");
const pc = @import("prompt_cache.zig");
const LaneHost = @import("lane_host.zig").LaneHost;

const Snap = struct { rows: []u64 };

fn stepHash(prev: u64, tok: u32) u64 {
    const x = (prev ^ (@as(u64, tok) *% 0x9E3779B97F4A7C15)) *% 0xBF58476D1CE4E5B9;
    return x ^ (x >> 27);
}

fn nextToken(st: u64, pos: u64) u32 {
    return @intCast((((st ^ (pos *% 0x94D049BB133111EB)) *% 0xBF58476D1CE4E5B9) >> 32) % 97 + 1);
}

const ExactTarget = struct {
    gpa: std.mem.Allocator,
    slot_s: ?*lanes.Stream = null,
    kv: std.ArrayList(u64) = .empty,
    base: usize = 0,
    first_tok: u32 = 0,

    fn deinit(self: *ExactTarget) void {
        self.kv.deinit(self.gpa);
    }

    fn of(p: *anyopaque) *ExactTarget {
        return @ptrCast(@alignCast(p));
    }

    fn bind(self: *ExactTarget, s: *lanes.Stream) void {
        if (self.slot_s == s) return;
        self.slot_s = s;
        self.kv.clearRetainingCapacity();
    }

    fn backend(self: *ExactTarget) lanes.backend.Backend {
        return .{ .ptr = self, .vtable = &.{ .prefill = prefill, .first = first, .queue = queue, .read = read, .verify = verify, .keep = keep, .draft = draft, .release = release } };
    }

    fn snapshots(self: *ExactTarget) pc.Snapshots {
        return .{ .ptr = self, .vtable = &.{ .bytes = snapBytes, .save = snapSave, .restore = snapRestore, .drop = snapDrop } };
    }

    fn prefill(p: *anyopaque, s: *lanes.Stream) !void {
        const self = of(p);
        self.bind(s);
        var from: usize = 0;
        if (s.reuse.saved) |sv| {
            const snap: *Snap = @ptrCast(@alignCast(sv));
            try self.kv.appendSlice(self.gpa, snap.rows);
            from = snap.rows.len;
            s.cached = @intCast(snap.rows.len);
        }
        for (from..s.prompt_len) |i| {
            const prev: u64 = if (self.kv.items.len > 0) self.kv.items[self.kv.items.len - 1] else 0x1234_5678_9ABC_DEF0;
            try self.kv.append(self.gpa, stepHash(prev, s.prompt()[i]));
            for (s.reuse.marks) |mk| if (mk == i + 1) if (s.reuse.hook) |hk| hk.at(hk.ptr, s, mk);
        }
    }

    fn first(p: *anyopaque, s: *lanes.Stream, pos: u64) !u64 {
        const self = of(p);
        self.bind(s);
        self.first_tok = nextToken(self.kv.items[self.kv.items.len - 1], pos);
        return 1;
    }

    fn queue(_: *anyopaque, _: *lanes.Stream, _: lanes.backend.Feed, _: u64) !u64 {
        return error.Unsupported;
    }

    fn read(p: *anyopaque, _: u64) !u32 {
        return of(p).first_tok;
    }

    fn verify(p: *anyopaque, wins: []const lanes.backend.Window, out: []lanes.backend.Verified) !void {
        const self = of(p);
        for (wins, out) |w, res| {
            self.bind(w.stream);
            self.base = self.kv.items.len;
            for (0..w.rows()) |r| {
                const tok = if (r == 0) w.pending else w.tokens[r - 1];
                const st = stepHash(self.kv.items[self.kv.items.len - 1], tok);
                try self.kv.append(self.gpa, st);
                res.sampled[r] = nextToken(st, w.positions[r]);
            }
        }
    }

    fn keep(p: *anyopaque, wins: []const lanes.backend.Window, paths: []const []const u32) !void {
        for (wins, paths) |w, path| {
            const self = of(p);
            _ = w;
            self.kv.shrinkRetainingCapacity(self.base + path.len);
        }
    }

    fn draft(_: *anyopaque, _: []const lanes.backend.DraftRequest) !void {}

    fn release(p: *anyopaque, s: *lanes.Stream) void {
        const self = of(p);
        if (self.slot_s == s) {
            self.slot_s = null;
            self.kv.clearRetainingCapacity();
        }
    }

    fn snapBytes(_: *anyopaque, at: u32) u64 {
        return 64 + 8 * @as(u64, at);
    }

    fn snapSave(p: *anyopaque, _: ?*anyopaque, at: u32) !pc.Saved {
        const self = of(p);
        if (self.kv.items.len < at) return error.ShortState;
        const snap = try self.gpa.create(Snap);
        errdefer self.gpa.destroy(snap);
        snap.* = .{ .rows = try self.gpa.dupe(u64, self.kv.items[0..at]) };
        return @ptrCast(snap);
    }

    fn snapRestore(_: *anyopaque, _: ?*anyopaque, _: pc.Saved) !void {
        return error.RestoredInPrefill;
    }

    fn snapDrop(p: *anyopaque, sv: pc.Saved) void {
        const self = of(p);
        const snap: *Snap = @ptrCast(@alignCast(sv));
        self.gpa.free(snap.rows);
        self.gpa.destroy(snap);
    }
};

const Reply = struct {
    mutex: std.Io.Mutex = .init,
    done: ?api.Reason = null,
    cached: u32 = 0,
    tokens: std.ArrayList(u32) = .empty,

    fn deinit(r: *Reply) void {
        r.tokens.deinit(t.allocator);
    }

    fn event(ctx: *anyopaque, _: api.Id, e: *const api.Event) void {
        const r: *Reply = @ptrCast(@alignCast(ctx));
        r.mutex.lockUncancelable(t.io);
        defer r.mutex.unlock(t.io);
        switch (e.*) {
            .prefilled => |c| r.cached = c,
            .tokens => |toks| r.tokens.appendSlice(t.allocator, toks) catch {},
            .finished => |f| r.done = f.reason,
            else => {},
        }
    }

    fn wait(r: *Reply) api.Reason {
        while (true) {
            r.mutex.lockUncancelable(t.io);
            const d = r.done;
            r.mutex.unlock(t.io);
            if (d) |reason| return reason;
            std.Io.sleep(t.io, .fromMilliseconds(1), .awake) catch {};
        }
    }
};

const Rig = struct {
    cfg: lanes.Config,
    target: ExactTarget,
    store: pc.Store,
    clk: lanes.fake.FixedClock = .{},
    core: lanes.Engine = undefined,
    host: LaneHost = undefined,

    fn open(a: std.mem.Allocator, rules: pc.Rules, keep_reply: bool, cached: bool) !*Rig {
        const r = try a.create(Rig);
        r.* = .{
            .cfg = try lanes.Config.init(a, .{ .exact_width = 4, .gpu_tokens = false }, 4, 0),
            .target = .{ .gpa = a },
            .store = undefined,
        };
        r.store = pc.Store.init(a, r.target.snapshots(), rules, 1 << 20);
        r.core = lanes.Engine.init(a, &r.cfg, r.target.backend(), r.clk.clock());
        r.host = LaneHost.init(a, t.io, &r.core, .{ .lanes = 2, .prompt_cache = cached, .warm_turns = cached });
        r.host.cache = if (cached) &r.store else null;
        r.host.keep_reply = keep_reply and cached;
        return r;
    }

    fn close(r: *Rig, a: std.mem.Allocator) void {
        r.host.stop();
        r.core.deinit();
        r.store.deinit();
        r.target.deinit();
        r.cfg.deinit(a);
        a.destroy(r);
    }

    fn run(r: *Rig, id: api.Id, req: *const api.Request) !Reply {
        var rep: Reply = .{};
        errdefer rep.deinit();
        try r.host.engine().submit(id, req, .{ .ctx = &rep, .event = Reply.event });
        _ = rep.wait();
        return rep;
    }
};

fn coldTokens(prompt: []const u32, max_tokens: u32) ![]u32 {
    const cold = try Rig.open(t.allocator, .{}, false, false);
    try cold.host.start();
    defer cold.close(t.allocator);
    var rep = try cold.run(90, &.{ .prompt = prompt, .max_tokens = max_tokens });
    defer rep.deinit();
    return t.allocator.dupe(u32, rep.tokens.items);
}

test "dual branch: planned store with any_endpoint preserves and resumes non-grid warm endpoints" {
    const rules: pc.Rules = .{ .planned = true, .grid = 16, .chunk = 16, .warm = .waits, .warm_usable = false, .any_endpoint = true };
    const rig = try Rig.open(t.allocator, rules, false, true);
    try rig.host.start();
    defer rig.close(t.allocator);

    // Both sub-grid (11 < 16) and off-grid (21 % 16 != 0) warm endpoints must survive and resume bit-exact.
    for ([_]usize{ 11, 21 }, 0..) |warm_len, idx| {
        const warm_p = try t.allocator.alloc(u32, warm_len);
        defer t.allocator.free(warm_p);
        for (warm_p, 0..) |*tok, i| tok.* = @intCast(100 * (idx + 1) + i);

        var w = try rig.run(@intCast(10 + idx), &.{ .prompt = warm_p, .max_tokens = 0, .background = true, .history_len = @intCast(warm_len), .born = 4 });
        defer w.deinit();
        try t.expectEqual(api.Reason.length, w.done.?);

        const next_p = try t.allocator.alloc(u32, warm_len + 5);
        defer t.allocator.free(next_p);
        @memcpy(next_p[0..warm_len], warm_p);
        for (next_p[warm_len..], 0..) |*tok, i| tok.* = @intCast(900 + i);

        var f = try rig.run(@intCast(20 + idx), &.{ .prompt = next_p, .max_tokens = 6 });
        defer f.deinit();
        try t.expectEqual(@as(u32, @intCast(warm_len)), f.cached);
        const want = try coldTokens(next_p, 6);
        defer t.allocator.free(want);
        try t.expectEqualSlices(u32, want, f.tokens.items);
    }
}

test "dual branch: keep_reply and warm.reply coexist so keep-thinking and strip-thinking follow-ups both hit" {
    const rules: pc.Rules = .{ .planned = true, .grid = 16, .chunk = 16, .warm = .waits, .warm_usable = false, .any_endpoint = true };
    const rig = try Rig.open(t.allocator, rules, true, true);
    try rig.host.start();
    defer rig.close(t.allocator);

    // Turn 1 prompt (12 tokens, pre-think prefix = 10 tokens, <think> suffix = 2 tokens).
    const p1 = [_]u32{ 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 80, 81 };
    var r1 = try rig.run(1, &.{ .prompt = &p1, .max_tokens = 7, .history_len = 10 });
    defer r1.deinit();
    try t.expectEqual(api.Reason.length, r1.done.?);
    try t.expectEqual(@as(usize, 7), r1.tokens.items.len);
    const stands: usize = p1.len + r1.tokens.items.len - 1; // 18 (off the 16-token grid)

    // Warm pass (Branch 2): stripped-thinking reply + next-turn opener (15 tokens, off-grid).
    const warm_b2 = [_]u32{ 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 301, 302, 303, 304, 305 };
    var w = try rig.run(2, &.{ .prompt = &warm_b2, .max_tokens = 0, .background = true, .history_len = warm_b2.len, .born = p1.len });
    defer w.deinit();
    try t.expectEqual(api.Reason.length, w.done.?);

    // Verify both Branch 1 (keep_reply at `stands`) and Branch 2 (warm at `warm_b2.len`) reside simultaneously.
    var saw_b1 = false;
    var saw_b2 = false;
    for (rig.store.entries.items) |e| {
        if (e.at == stands) saw_b1 = true;
        if (e.at == warm_b2.len) saw_b2 = true;
    }
    try t.expect(saw_b1);
    try t.expect(saw_b2);

    // Follow-up A (client echoes thinking): hits Branch 1 (`keep_reply` at `stands`) bit-for-bit.
    const follow_keep = try t.allocator.alloc(u32, p1.len + r1.tokens.items.len + 3);
    defer t.allocator.free(follow_keep);
    @memcpy(follow_keep[0..p1.len], &p1);
    @memcpy(follow_keep[p1.len..][0..r1.tokens.items.len], r1.tokens.items);
    @memcpy(follow_keep[p1.len + r1.tokens.items.len ..], &[_]u32{ 501, 502, 503 });
    var fa = try rig.run(3, &.{ .prompt = follow_keep, .max_tokens = 5 });
    defer fa.deinit();
    try t.expectEqual(@as(u32, @intCast(stands)), fa.cached);
    const want_a = try coldTokens(follow_keep, 5);
    defer t.allocator.free(want_a);
    try t.expectEqualSlices(u32, want_a, fa.tokens.items);

    // Follow-up B (client strips thinking): hits Branch 2 (`warm.reply` at `warm_b2.len`) bit-for-bit.
    const follow_strip = try t.allocator.alloc(u32, warm_b2.len + 3);
    defer t.allocator.free(follow_strip);
    @memcpy(follow_strip[0..warm_b2.len], &warm_b2);
    @memcpy(follow_strip[warm_b2.len..], &[_]u32{ 601, 602, 603 });
    var fb = try rig.run(4, &.{ .prompt = follow_strip, .max_tokens = 5 });
    defer fb.deinit();
    try t.expectEqual(@as(u32, warm_b2.len), fb.cached);
    const want_b = try coldTokens(follow_strip, 5);
    defer t.allocator.free(want_b);
    try t.expectEqualSlices(u32, want_b, fb.tokens.items);
}

test "dual branch: planned store without any_endpoint keeps cold-cut restriction for off-grid endpoints" {
    const rules: pc.Rules = .{ .planned = true, .grid = 16, .chunk = 16, .warm = .waits, .warm_usable = false, .any_endpoint = false };
    const rig = try Rig.open(t.allocator, rules, false, true);
    try rig.host.start();
    defer rig.close(t.allocator);
    const warm_p = try t.allocator.alloc(u32, 21);
    defer t.allocator.free(warm_p);
    for (warm_p, 0..) |*tok, i| tok.* = @intCast(700 + i);
    var w = try rig.run(40, &.{ .prompt = warm_p, .max_tokens = 0, .background = true, .history_len = 21, .born = 4 });
    defer w.deinit();
    try t.expectEqual(api.Reason.length, w.done.?);
    const next_p = try t.allocator.alloc(u32, 26);
    defer t.allocator.free(next_p);
    @memcpy(next_p[0..21], warm_p);
    for (next_p[21..], 0..) |*tok, i| tok.* = @intCast(900 + i);
    var f = try rig.run(41, &.{ .prompt = next_p, .max_tokens = 4 });
    defer f.deinit();
    try t.expectEqual(@as(u32, 16), f.cached);
}
