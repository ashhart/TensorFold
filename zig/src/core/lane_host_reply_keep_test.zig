//! End-of-reply snapshot tests for LaneHost: plain/drafted rollback, salt/image, dual-fit, cancel/error, SSD spill.
const std = @import("std");
const t = std.testing;
const platform = @import("sys");
const lanes = @import("lanes");
const api = @import("engine_api.zig");
const pc = @import("prompt_cache.zig");
const modes = @import("cache_modes.zig");
const rows = @import("rows_store.zig");
const rmTree = @import("prompt_imprint_test.zig").rmTree;
const LaneHost = @import("lane_host.zig").LaneHost;
const Snap = struct { rows: []u64 };
fn stepHash(prev: u64, tok: u32, dec: bool) u64 {
    const x = (prev ^ (@as(u64, tok) *% 0x9E3779B97F4A7C15) ^ (if (dec) @as(u64, 0xD1B54A32D192ED03) else 0)) *% 0xBF58476D1CE4E5B9;
    return x ^ (x >> 27);
}
fn nextToken(st: u64, pos: u64) u32 {
    return @intCast((((st ^ (pos *% 0x94D049BB133111EB)) *% 0xBF58476D1CE4E5B9) >> 32) % 97 + 1);
}
const ExactTarget = struct {
    gpa: std.mem.Allocator,
    dec: bool = false,
    fail_on: ?u32 = null,
    stall: bool = false,
    rounds: u32 = 0,
    rollbacks: u32 = 0,
    slot_s: ?*lanes.Stream = null,
    kv: std.ArrayList(u64) = .empty,
    base: usize = 0,
    drafts: [4]u32 = @splat(0),
    held: u32 = 0,
    first_tok: u32 = 0,
    fn deinit(self: *ExactTarget) void {
        self.kv.deinit(self.gpa);
    }
    fn of(p: *anyopaque) *ExactTarget {
        return @ptrCast(@alignCast(p));
    }
    fn bind(self: *ExactTarget, s: *lanes.Stream) void {
        if (self.slot_s == s) return;
        self.slot_s, self.held = .{ s, 0 };
        self.kv.clearRetainingCapacity();
    }
    fn backend(self: *ExactTarget) lanes.backend.Backend {
        return .{ .ptr = self, .vtable = &.{ .prefill = prefill, .first = first, .queue = queue, .read = read, .verify = verify, .keep = keep, .draft = draft, .release = release } };
    }
    fn snapshots(self: *ExactTarget) pc.Snapshots {
        return .{ .ptr = self, .vtable = &.{ .bytes = snapBytes, .save = snapSave, .restore = snapRestore, .drop = snapDrop, .rows = &rows_img } };
    }
    fn prefill(p: *anyopaque, s: *lanes.Stream) !void {
        const self = of(p);
        self.bind(s);
        var from: usize = 0;
        if (s.reuse.saved) |sv| {
            const snap: *Snap = @ptrCast(@alignCast(sv));
            try self.kv.appendSlice(self.gpa, snap.rows);
            from, s.cached = .{ snap.rows.len, @intCast(snap.rows.len) };
        }
        for (from..s.prompt_len) |i| {
            const prev: u64 = if (self.kv.items.len > 0) self.kv.items[self.kv.items.len - 1] else 0x1234_5678_9ABC_DEF0;
            var in_span = false;
            if (self.dec) for (s.decode_spans) |sp| if (i >= sp[0] and i < sp[1]) {
                in_span = true;
            };
            try self.kv.append(self.gpa, stepHash(prev, s.prompt()[i], in_span));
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
        self.rounds += 1;
        if (self.fail_on) |n| if (self.rounds >= n) return error.DeviceLost;
        if (self.stall) std.Io.sleep(std.testing.io, .fromMilliseconds(4), .awake) catch {};
        for (wins, out) |w, res| {
            self.bind(w.stream);
            self.base = self.kv.items.len;
            for (0..w.rows()) |r| {
                const tok = if (r == 0) w.pending else if (w.held > 0) self.drafts[r - 1] else w.tokens[r - 1];
                if (r > 0 and w.held > 0) res.drafts[r - 1] = tok;
                const st = stepHash(self.kv.items[self.kv.items.len - 1], tok, self.dec);
                try self.kv.append(self.gpa, st);
                res.sampled[r] = nextToken(st, w.positions[r]);
            }
        }
    }
    fn keep(p: *anyopaque, wins: []const lanes.backend.Window, paths: []const []const u32) !void {
        for (wins, paths) |w, path| {
            const self = of(p);
            if (path.len < w.rows()) self.rollbacks += 1;
            self.kv.shrinkRetainingCapacity(self.base + path.len);
        }
    }
    fn draft(p: *anyopaque, reqs: []const lanes.backend.DraftRequest) !void {
        const self = of(p);
        for (reqs) |req| {
            self.bind(req.stream);
            self.held = @min(req.depth, 3);
            const t0 = if (req.first) |fd| (if (fd == .value) fd.value else self.first_tok) else req.follow[req.follow.len - 1];
            var st = stepHash(self.kv.items[self.kv.items.len - 1], t0, self.dec);
            for (0..self.held) |j| {
                const ex = nextToken(st, req.position + j);
                self.drafts[j] = if (j == 1) (ex % 97) + 1 else ex;
                st = stepHash(st, self.drafts[j], self.dec);
            }
        }
    }
    fn release(p: *anyopaque, _: *lanes.Stream) void {
        const self = of(p);
        self.slot_s, self.held = .{ null, 0 };
        self.kv.clearRetainingCapacity();
    }
    fn snapBytes(_: *anyopaque, at: u32) u64 {
        return @as(u64, at) * 8 + 64;
    }
    fn snapSave(p: *anyopaque, owner: ?*anyopaque, at: u32) !pc.Saved {
        const self = of(p);
        if (self.slot_s != @as(*lanes.Stream, @ptrCast(@alignCast(owner.?)))) return error.WrongOwner;
        if (self.kv.items.len != at) return error.SnapshotLengthMismatch;
        const snap = try self.gpa.create(Snap);
        snap.* = .{ .rows = try self.gpa.dupe(u64, self.kv.items[0..at]) };
        return snap;
    }
    fn snapRestore(_: *anyopaque, _: ?*anyopaque, _: pc.Saved) !void {}
    fn snapDrop(p: *anyopaque, sv: pc.Saved) void {
        const snap: *Snap = @ptrCast(@alignCast(sv));
        of(p).gpa.free(snap.rows);
        of(p).gpa.destroy(snap);
    }
    const rows_img: rows.Image = .{ .parts = imgParts, .gather = imgGather, .blank = imgBlank, .scatter = imgScatter };
    fn imgParts(_: *anyopaque, at: u32, out: *std.ArrayList(rows.image.Part), a: std.mem.Allocator) !void {
        try out.append(a, .{ .bytes = @as(u64, at) * 8, .row = 8 });
    }
    fn imgCopy(sv: pc.Saved, rgs: []const rows.image.Range, buf: []u8, to_buf: bool) void {
        const b = std.mem.sliceAsBytes(@as(*Snap, @ptrCast(@alignCast(sv))).rows);
        var pos: usize = 0;
        for (rgs) |rg| {
            const n: usize = @intCast(rg.len);
            if (to_buf) @memcpy(buf[pos..][0..n], b[@intCast(rg.off)..][0..n]) else @memcpy(b[@intCast(rg.off)..][0..n], buf[pos..][0..n]);
            pos += n;
        }
    }
    fn imgGather(_: *anyopaque, sv: pc.Saved, rgs: []const rows.image.Range, out: []u8) !void {
        imgCopy(sv, rgs, out, true);
    }
    fn imgScatter(_: *anyopaque, sv: pc.Saved, rgs: []const rows.image.Range, in: []const u8) !void {
        imgCopy(sv, rgs, @constCast(in), false);
    }
    fn imgBlank(p: *anyopaque, at: u32) !pc.Saved {
        const snap = try of(p).gpa.create(Snap);
        snap.* = .{ .rows = try of(p).gpa.alloc(u64, at) };
        return snap;
    }
};
const Reply = struct {
    mutex: std.Io.Mutex = .init,
    cached: u32 = 0,
    tokens: std.ArrayList(u32) = .empty,
    done: ?api.Reason = null,
    ticket: ?api.CacheTicket = null,
    fn deinit(r: *Reply) void {
        r.tokens.deinit(t.allocator);
    }
    fn event(ctx: *anyopaque, _: api.Id, e: *const api.Event) void {
        const r: *Reply = @ptrCast(@alignCast(ctx));
        r.mutex.lockUncancelable(std.testing.io);
        defer r.mutex.unlock(std.testing.io);
        switch (e.*) {
            .prefilled => |c| r.cached = c,
            .tokens => |toks| r.tokens.appendSlice(t.allocator, toks) catch {},
            .finished => |f| {
                r.done = f.reason;
                r.ticket = f.cache_ticket;
            },
            else => {},
        }
    }
    fn wait(r: *Reply) api.Reason {
        while (true) {
            r.mutex.lockUncancelable(std.testing.io);
            const d = r.done;
            r.mutex.unlock(std.testing.io);
            if (d) |reason| return reason;
            std.Io.sleep(std.testing.io, .fromMilliseconds(1), .awake) catch {};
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
    fn open(a: std.mem.Allocator, drafted: bool, dec: bool, cached: bool) !*Rig {
        const r = try a.create(Rig);
        r.* = .{
            .cfg = try lanes.Config.init(a, .{ .exact_width = 4, .gpu_tokens = false, .mtp = drafted, .speculate = drafted, .speculate_early = false, .drafts = if (drafted) 3 else 0 }, 4, if (drafted) 3 else 0),
            .target = .{ .gpa = a, .dec = dec },
            .store = undefined,
        };
        r.store = pc.Store.init(a, r.target.snapshots(), .{ .min_prompt = 0, .min_gap = 1, .chunk = 1 }, 1 << 20);
        r.core = lanes.Engine.init(a, &r.cfg, r.target.backend(), r.clk.clock());
        r.host = LaneHost.init(a, std.testing.io, &r.core, .{ .lanes = 1, .prompt_cache = cached });
        r.host.cache, r.host.decoded_rows, r.host.keep_reply = .{ if (cached) &r.store else null, dec, cached };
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
    fn turn(r: *Rig, id: api.Id, req: *const api.Request) !Reply {
        var rep: Reply = .{};
        errdefer rep.deinit();
        try r.host.engine().submit(id, req, .{ .ctx = &rep, .event = Reply.event });
        _ = rep.wait();
        return rep;
    }
};
fn join3(a: std.mem.Allocator, x: []const u32, y: []const u32, z: []const u32) ![]u32 {
    const out = try a.alloc(u32, x.len + y.len + z.len);
    @memcpy(out[0..x.len], x);
    @memcpy(out[x.len..][0..y.len], y);
    @memcpy(out[x.len + y.len ..], z);
    return out;
}
fn checkCold(p2: []const u32, max_tokens: u32, dec: bool, spans2: []const modes.Span, want: []const u32) !void {
    const cold = try Rig.open(t.allocator, false, dec, false);
    try cold.host.start();
    defer cold.close(t.allocator);
    var rep = try cold.turn(99, &.{ .prompt = p2, .max_tokens = max_tokens, .decode_spans = spans2 });
    defer rep.deinit();
    try t.expectEqualSlices(u32, rep.tokens.items, want);
}

test "prompt_cache reply keep: multi-turn plain and drafted with rollback match cold bit-for-bit" {
    for ([_]bool{ false, true }) |dec| for ([_]bool{ false, true }) |drafted| {
        const warm = try Rig.open(t.allocator, drafted, dec, true);
        try warm.host.start();
        defer warm.close(t.allocator);
        const p1 = [_]u32{ 11, 22, 33, 44, 55, 66 };
        var r1 = try warm.turn(1, &.{ .prompt = &p1, .max_tokens = 7, .drafts = drafted });
        defer r1.deinit();
        try t.expect(r1.done.? == .length and (!drafted or warm.target.rollbacks > 0));
        const p2 = try join3(t.allocator, &p1, r1.tokens.items, &.{ 77, 88, 99 });
        defer t.allocator.free(p2);
        const spans2 = [_]modes.Span{.{ @intCast(p1.len), @intCast(p1.len + r1.tokens.items.len) }};
        const use_spans: []const modes.Span = if (dec) &spans2 else &.{};
        var r2 = try warm.turn(2, &.{ .prompt = p2, .max_tokens = 6, .drafts = drafted, .decode_spans = use_spans });
        defer r2.deinit();
        try t.expectEqual(@as(u32, @intCast(p1.len + r1.tokens.items.len - 1)), r2.cached);
        try checkCold(p2, 6, dec, use_spans, r2.tokens.items);
    };
}

test "prompt_cache reply keep: keep the prompt with a pending first token but skip incompatible decoded rows" {
    var prompt: [174]u32 = undefined;
    for (&prompt, 0..) |*token, i| token.* = @intCast(100 + i);
    const tail: [20]u32 = @splat(7);
    for ([_]bool{ false, true }) |drafted| for ([_]u32{ 1, 32 }) |limit| {
        const r = try Rig.open(t.allocator, drafted, true, true);
        // Decode uses different arithmetic and a fresh prompt has no decoded intervals.
        r.host.decoded_rows = false;
        r.store.rules.allow_decoded_reply = false;
        try r.host.start();
        defer r.close(t.allocator);
        const history: u32 = if (limit == 1) 0 else 128;
        var first = try r.turn(1, &.{ .prompt = &prompt, .history_len = history, .max_tokens = limit, .drafts = drafted });
        defer first.deinit();
        try t.expectEqual(limit, first.tokens.items.len);
        const next = try join3(t.allocator, &prompt, first.tokens.items, &tail);
        defer t.allocator.free(next);
        var reply = try r.turn(2, &.{ .prompt = next, .max_tokens = 6, .drafts = drafted });
        defer reply.deinit();
        try t.expectEqual(@as(usize, 6), reply.tokens.items.len);
        try t.expectEqual(if (limit == 1) @as(u32, prompt.len) else history, reply.cached);
        try checkCold(next, 6, true, &.{}, reply.tokens.items);
    };
}

test "prompt_cache reply keep: salt, image/frame isolation, and dual-fit reasoning-strip fallback" {
    const rig = try Rig.open(t.allocator, false, false, true);
    rig.store.most = 2;
    rig.host.frame_key = struct {
        fn key(imgs: []const api.Image) u32 {
            return if (imgs.len > 0) @truncate(imgs[0].hash) else 0;
        }
    }.key;
    try rig.host.start();
    defer rig.close(t.allocator);
    const p1 = [_]u32{ 5, 6, 7, 8, 9, 10 };
    const img_a = [_]api.Image{.{ .pixels = &.{}, .gh = 2, .gw = 2, .at = 1, .tokens = 1, .hash = 0xAA }};
    const img_b = [_]api.Image{.{ .pixels = &.{}, .gh = 2, .gw = 2, .at = 1, .tokens = 1, .hash = 0xBB }};
    var r1 = try rig.turn(1, &.{ .prompt = &p1, .history_len = 4, .max_tokens = 4, .salted = true, .cache_salt = 0x11, .images = &img_a });
    defer r1.deinit();
    try t.expectEqual(@as(usize, 2), rig.store.entries.items.len);
    rig.store.most = 8;
    const p2 = try join3(t.allocator, &p1, r1.tokens.items, &.{ 12, 13 });
    defer t.allocator.free(p2);
    var ms = try rig.turn(2, &.{ .prompt = p2, .max_tokens = 3, .salted = true, .cache_salt = 0x22, .images = &img_a });
    defer ms.deinit();
    var mi = try rig.turn(3, &.{ .prompt = p2, .max_tokens = 3, .salted = true, .cache_salt = 0x11, .images = &img_b });
    defer mi.deinit();
    var strip = try rig.turn(4, &.{ .prompt = &.{ 5, 6, 7, 8, 91, 92 }, .max_tokens = 3, .salted = true, .cache_salt = 0x11, .images = &img_a });
    defer strip.deinit();
    var hit = try rig.turn(5, &.{ .prompt = p2, .max_tokens = 3, .salted = true, .cache_salt = 0x11, .images = &img_a });
    defer hit.deinit();
    try t.expect(ms.cached == 0 and mi.cached == 0 and strip.cached == 4 and hit.cached == p1.len + r1.tokens.items.len - 1);
    try t.expectEqualSlices(u32, ms.tokens.items, hit.tokens.items);
}

test "prompt_cache reply keep: cancelled and errored replies are never snapshotted" {
    const rig = try Rig.open(t.allocator, false, false, true);
    rig.target.fail_on = 2;
    try rig.host.start();
    defer rig.close(t.allocator);
    const p1 = [_]u32{ 3, 4, 5, 6 };
    var failed = try rig.turn(1, &.{ .prompt = &p1, .max_tokens = 6 });
    defer failed.deinit();
    try t.expect(failed.done.? == .failed and failed.ticket == null and rig.store.entries.items.len == 0);
    rig.target.fail_on, rig.target.stall = .{ null, true };
    var cancelled: Reply = .{};
    defer cancelled.deinit();
    try rig.host.engine().submit(2, &.{ .prompt = &p1, .max_tokens = 40 }, .{ .ctx = &cancelled, .event = Reply.event });
    std.Io.sleep(std.testing.io, .fromMilliseconds(8), .awake) catch {};
    rig.host.engine().cancel(2);
    try t.expect(cancelled.wait() == .cancelled and cancelled.ticket == null and rig.store.entries.items.len == 0);
}

test "prompt_cache reply keep: end-to-end SSD spill round-trip via rows_store and rows_pin" {
    const tmp = if (platform.c.getenv("TMPDIR")) |p| std.mem.span(p) else ".";
    const root = try std.fmt.allocPrint(t.allocator, "{s}/tf-reply-spill-{d}", .{ tmp, platform.c.getpid() });
    defer {
        rmTree(root);
        t.allocator.free(root);
    }
    const rig = try Rig.open(t.allocator, false, false, true);
    const disk = try rows.attach(t.allocator, &rig.store, .{ .root = root, .identity = 19, .cap = 1 << 24, .floor = 0, .daily = 1 << 24, .spill = .finish, .slots = 1, .staging_bytes = 2048, .longest = 400 });
    defer disk.deinit();
    try rig.host.start();
    defer rig.close(t.allocator);
    var p1: [300]u32 = undefined;
    var px: [280]u32 = undefined;
    for (&p1, 0..) |*tok, i| tok.* = @intCast((i * 13) % 89 + 1);
    for (&px, 0..) |*tok, i| tok.* = @intCast((i * 17 + 7) % 89 + 1);
    var r1 = try rig.turn(1, &.{ .prompt = &p1, .max_tokens = 6 });
    defer r1.deinit();
    var rx = try rig.turn(2, &.{ .prompt = &px, .max_tokens = 4 });
    defer rx.deinit();
    var spins: usize = 0;
    while (spins < 500 and disk.states.items.len == 0) : (spins += 1) std.Io.sleep(std.testing.io, .fromMilliseconds(2), .awake) catch {};
    try t.expect(disk.states.items.len >= 1 and disk.sliced.abandoned == 0);
    const p2 = try join3(t.allocator, &p1, r1.tokens.items, &.{ 51, 52, 53 });
    defer t.allocator.free(p2);
    var r2 = try rig.turn(3, &.{ .prompt = p2, .max_tokens = 6 });
    defer r2.deinit();
    try t.expectEqual(@as(u32, @intCast(p1.len + r1.tokens.items.len - 1)), r2.cached);
    try checkCold(p2, 6, false, &.{}, r2.tokens.items);
}

test "prompt_cache reply keep: same-turn pre-reply anchor survives eviction ahead of idle entry even when history_len is 0" {
    const rig = try Rig.open(t.allocator, false, false, true);
    rig.store.rules.chunk = 0;
    rig.store.most = 2;
    try rig.host.start();
    defer rig.close(t.allocator);
    // Idle conversation fills slot 1 of 2 with its prompt mark at=4.
    const idle = [_]u32{ 90, 91, 92, 93 };
    var r_idle = try rig.turn(1, &.{ .prompt = &idle, .history_len = 4, .max_tokens = 0 });
    defer r_idle.deinit();
    try t.expectEqual(@as(usize, 1), rig.store.entries.items.len);
    // Active turn (history_len=0, tail=true) saves pre-reply anchor B (at=5), then keepReply saves reply end C.
    rig.store.rules.tail = true;
    const active = [_]u32{ 1, 2, 3, 4, 5, 6 };
    var r_active = try rig.turn(2, &.{ .prompt = &active, .max_tokens = 4 });
    defer r_active.deinit();
    try t.expectEqual(@as(usize, 2), rig.store.entries.items.len);
    // Idle entry was evicted; both pre-reply anchor B (at=5) and reply end C survive.
    try t.expect(rig.store.find(&idle, &.{}, &.{}) == null);
    // Follow-up with chat-template drift past B resumes at B instead of cold-rebuilding from 0.
    const drifted = [_]u32{ 1, 2, 3, 4, 5, 6, 99, 100 };
    var r_drift = try rig.turn(3, &.{ .prompt = &drifted, .max_tokens = 3 });
    defer r_drift.deinit();
    try t.expectEqual(@as(u32, 5), r_drift.cached);
}

test "prompt_cache durable point: finished ticket touches only after publish and without inference" {
    const tmp = if (platform.c.getenv("TMPDIR")) |p| std.mem.span(p) else ".";
    const root = try std.fmt.allocPrint(t.allocator, "{s}/tf-reply-point-{d}", .{ tmp, platform.c.getpid() });
    defer {
        rmTree(root);
        t.allocator.free(root);
    }
    const rig = try Rig.open(t.allocator, false, false, true);
    const disk = try rows.attach(t.allocator, &rig.store, .{ .root = root, .identity = 23, .cap = 1 << 24, .floor = 0, .daily = 1 << 24, .spill = .off, .slots = 2, .staging_bytes = 2048, .longest = 400 });
    defer disk.deinit();
    try rig.host.start();
    defer rig.close(t.allocator);
    var prompt: [300]u32 = undefined;
    for (&prompt, 0..) |*tok, i| tok.* = @intCast((i * 11 + 3) % 89 + 1);
    var reply = try rig.turn(1, &.{ .prompt = &prompt, .max_tokens = 4 });
    defer reply.deinit();
    try t.expect(reply.done.? == .length and reply.ticket != null);
    const ticket = reply.ticket.?;
    const rounds_before = rig.target.rounds;
    const kv_before = rig.target.kv.items.len;
    var ask: api.ImprintAsk = .{ .op = .touch, .ticket = ticket };
    try t.expect(rig.host.engine().imprintAsk(&ask));
    try t.expect(ask.wait(std.testing.io, 5000));
    try t.expect(ask.found and ask.failed == null);
    try t.expectEqual(rounds_before, rig.target.rounds);
    try t.expectEqual(kv_before, rig.target.kv.items.len);
    var again: api.ImprintAsk = .{ .op = .touch, .ticket = ticket };
    try t.expect(rig.host.engine().imprintAsk(&again));
    try t.expect(again.wait(std.testing.io, 5000) and again.found);
}

test "prompt_cache durable point: a refused reply keep has no ticket" {
    const rig = try Rig.open(t.allocator, false, false, true);
    rig.store.budget = 1;
    try rig.host.start();
    defer rig.close(t.allocator);
    const prompt = [_]u32{ 4, 5, 6, 7, 8 };
    var reply = try rig.turn(1, &.{ .prompt = &prompt, .max_tokens = 3 });
    defer reply.deinit();
    try t.expect(reply.done.? == .length and reply.ticket == null);
}

test "prompt_cache reply keep: external_splice skips shared prompt-cache keeps and refuses bad capture range" {
    const rig = try Rig.open(t.allocator, false, false, true);
    try rig.host.start();
    defer rig.close(t.allocator);
    const p = [_]u32{ 11, 12, 13, 14, 15, 16, 17, 18 };
    // Spliced request runs and replies without populating any mark or reply-end cache entry.
    var rs = try rig.turn(1, &.{
        .prompt = &p,
        .history_len = 4,
        .max_tokens = 4,
        .external_splice = .{ .dir = "/tmp", .splice_name = "sample.pckv" },
    });
    defer rs.deinit();
    try t.expectEqual(@as(?api.Reason, .length), rs.done);
    try t.expectEqual(@as(usize, 0), rig.store.entries.items.len);
    // Valid capture request also skips shared prompt-cache keeps.
    var rc = try rig.turn(2, &.{
        .prompt = &p,
        .history_len = 4,
        .max_tokens = 4,
        .external_splice = .{ .dir = "/tmp", .capture_name = "cap.pckv", .capture_begin = 1, .capture_cnt = 4 },
    });
    defer rc.deinit();
    try t.expectEqual(@as(?api.Reason, .length), rc.done);
    try t.expectEqual(@as(usize, 0), rig.store.entries.items.len);
    // Out-of-range capture fails consistently with PrecogCaptureRange instead of silently succeeding.
    var rbad = try rig.turn(3, &.{
        .prompt = &p,
        .max_tokens = 4,
        .external_splice = .{ .dir = "/tmp", .capture_name = "cap.pckv", .capture_begin = 4, .capture_cnt = 4 },
    });
    defer rbad.deinit();
    try t.expectEqual(@as(?api.Reason, .failed), rbad.done);
}
