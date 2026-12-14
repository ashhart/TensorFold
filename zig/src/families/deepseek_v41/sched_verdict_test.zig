//! DeepSeek-V4.1's planner verdicts through sched_verdict.zig and a real lane host round into the load ledger.
const std = @import("std");
const api = @import("engine_api");
const lanes = @import("lanes");
const sched = @import("kv").sched;
const held = @import("sched_verdict.zig").held;
const Ledger = api.load_ledger.Ledger;
const Snapshot = api.load_ledger.Snapshot;
const Request = api.Request;
const t = std.testing;
const gpa = t.allocator;

/// The planner's side of `admit`, as kv/sched.zig answers: each verdict moves the counter the real planner moves.
const Planner = struct {
    counts: sched.Counts = .{},
    /// What a request whose prompt starts with 2 waits for: the pool's pages or the memory floor.
    floor: bool = false,
    /// this pass's refusal words (sched_host's arena: reset when a pass begins)
    said: std.heap.ArenaAllocator = undefined,

    fn self(ctx: *anyopaque) *Planner {
        return @ptrCast(@alignCast(ctx));
    }
    /// 1: a long prompt past the concurrent bound; 2: a hold; 3: more pages than the pool has; 4, 5: past the floor.
    fn verdict(p: *Planner, first: u32) sched.Verdict {
        switch (first) {
            1 => {
                p.counts.long_waits += 1;
                return .skip;
            },
            2 => {
                if (p.floor) p.counts.mem_waits += 1 else p.counts.pool_waits += 1;
                return .wait;
            },
            4, 5 => return .{ .refuse = .{ .memory = short(first) } },
            else => return .{ .refuse = .too_large },
        }
    }
    fn admit(ctx: *anyopaque, ask: api.Rounds.Ask, words: *[]const u8) api.Rounds.Verdict {
        const p = self(ctx);
        const before = p.counts;
        const v = p.verdict(ask.prompt[0]);
        return held(v, before, p.counts, p.said.allocator(), words);
    }
    fn begin(ctx: *anyopaque) void {
        _ = self(ctx).said.reset(.retain_capacity);
    }
    fn admitted(_: *anyopaque) anyerror!void {}
    fn key(_: *anyopaque, _: usize) void {}
    fn began(_: *anyopaque, _: usize, _: bool) void {}
    fn plan(_: *anyopaque, pieces: *std.ArrayList(api.Rounds.Piece), finals: *std.ArrayList(usize)) anyerror!void {
        pieces.clearRetainingCapacity();
        finals.clearRetainingCapacity();
    }
    fn after(_: *anyopaque, _: f64, _: f64) void {}
    fn rounds(p: *Planner) api.Rounds {
        return .{ .ctx = p, .vtable = &.{ .begin_admit = begin, .admit = admit, .admitted = admitted, .arm = key, .began = began, .plan = plan, .left = key, .after = after } };
    }
};

/// One request's end, as its sink heard it.
const Box = struct {
    reason: ?api.Reason = null,
    message: [160]u8 = undefined,
    len: usize = 0,

    fn event(ctx: *anyopaque, _: api.Id, e: *const api.Event) void {
        const b: *Box = @ptrCast(@alignCast(ctx));
        switch (e.*) {
            .finished => |f| {
                b.reason = f.reason;
                b.len = @min(f.message.len, b.message.len);
                @memcpy(b.message[0..b.len], f.message[0..b.len]);
            },
            else => {},
        }
    }
};

/// A lane host on the fake target whose rounds the test steps itself, with the ledger attached.
const Rig = struct {
    cfg: lanes.Config,
    target: lanes.fake.Fake,
    clock: lanes.fake.FixedClock = .{},
    core: lanes.Engine,
    host: api.LaneHost,
    planner: Planner = .{},
    ledger: Ledger,

    fn init(r: *Rig) !void {
        r.cfg = try lanes.Config.init(gpa, .{ .exact_width = 8, .gpu_tokens = true, .hidden_rows = true }, 8, 7);
        r.target = .{ .gpa = gpa };
        r.clock = .{};
        r.core = lanes.Engine.init(gpa, &r.cfg, r.target.pieceBackend(), r.clock.clock());
        r.host = api.LaneHost.init(gpa, t.io, &r.core, .{ .lanes = 2 });
        r.planner = .{ .said = .init(gpa) };
        r.host.rounds = r.planner.rounds();
        r.ledger = .init(t.io);
        r.ledger.attach(r.host.engine());
    }

    fn deinit(r: *Rig) void {
        api.Rounds.Test.close(&r.host);
        r.ledger.detach(false);
        r.host.stop();
        r.core.deinit();
        r.target.deinit();
        r.cfg.deinit(gpa);
        r.planner.said.deinit();
    }

    fn submit(r: *Rig, id: api.Id, request: *const Request, box: *Box) !void {
        try r.host.engine().submit(id, request, .{ .ctx = box, .event = Box.event });
    }

    fn read(r: *Rig) Snapshot {
        return r.ledger.read();
    }
};

fn waiting(s: Snapshot, w: api.Rounds.Wait) u32 {
    return s.requests.?.waiting_by_reason[@backingInt(w)];
}

const gib: i64 = 1 << 30;

/// The mock's memory refusals: 3 GiB priced against a 6 GiB floor; usable 8.25 GiB (4) or 6.5 GiB (5).
fn short(first: u32) sched.Short {
    return .{ .usable = if (first == 4) 8 * gib + gib / 4 else 6 * gib + gib / 2, .need = 3 * gib, .floor_gib = 6.0 };
}

const long = [_]u32{ 1, 5, 9, 2 };
const pages = [_]u32{ 2, 6, 5, 3 };
const huge = [_]u32{ 3, 5, 8, 9 };

test "wait reason ledger: DeepSeek's long-prompt skip, KV pool wait and memory floor wait reach the ledger as theirs" {
    var r: Rig = undefined;
    try r.init();
    defer r.deinit();
    var boxes: [2]Box = .{ .{}, .{} };
    const a: Request = .{ .prompt = &long, .max_tokens = 4 };
    const b: Request = .{ .prompt = &pages, .max_tokens = 4 };
    try r.submit(1, &a, &boxes[0]);
    try r.submit(2, &b, &boxes[1]);
    _ = api.Rounds.Test.step(&r.host);
    var s = r.read();
    try t.expectEqual(@as(u32, 2), s.requests.?.waiting);
    try t.expectEqual(@as(u32, 1), waiting(s, .prefill_concurrent));
    try t.expectEqual(@as(u32, 1), waiting(s, .kv_pool));
    try t.expectEqual(@as(u32, 0), waiting(s, .memory_floor));
    try t.expectEqual(@as(u32, 0), waiting(s, .engine_busy));
    r.planner.floor = true; // the same request now waits for the memory floor, not the pool
    _ = api.Rounds.Test.step(&r.host);
    s = r.read();
    try t.expectEqual(@as(u32, 1), waiting(s, .memory_floor));
    try t.expectEqual(@as(u32, 0), waiting(s, .memory_pressure)); // the floor is never pressure
    try t.expectEqual(@as(u32, 0), waiting(s, .kv_pool));
    try t.expectEqual(@as(u32, 1), waiting(s, .prefill_concurrent));
    try t.expectEqual(@as(u64, 0), s.failed(.planner_refused));
}

test "wait reason ledger: DeepSeek's refusal ends the request with its words and counts as planner_refused" {
    var r: Rig = undefined;
    try r.init();
    defer r.deinit();
    var box: Box = .{};
    const c: Request = .{ .prompt = &huge, .max_tokens = 4 };
    try r.submit(1, &c, &box);
    try t.expectEqual(@as(u64, 0), r.read().failed(.planner_refused));
    _ = api.Rounds.Test.step(&r.host);
    try t.expectEqual(@as(?api.Reason, .failed), box.reason);
    try t.expectEqualStrings("the request needs more KV pool pages than the pool has", box.message[0..box.len]);
    const s = r.read();
    try t.expectEqual(@as(u64, 1), s.failed(.planner_refused));
    try t.expectEqual(@as(u32, 0), s.requests.?.waiting);
}

const floor_a = [_]u32{ 4, 5, 8, 9 };
const floor_b = [_]u32{ 5, 5, 8, 9 };

test "wait reason ledger: DeepSeek's memory refusals in one pass each keep their own GiB words" {
    var r: Rig = undefined;
    try r.init();
    defer r.deinit();
    var boxes: [2]Box = .{ .{}, .{} };
    const a: Request = .{ .prompt = &floor_a, .max_tokens = 4 };
    const b: Request = .{ .prompt = &floor_b, .max_tokens = 4 };
    try r.submit(1, &a, &boxes[0]);
    try r.submit(2, &b, &boxes[1]);
    _ = api.Rounds.Test.step(&r.host);
    try t.expectEqual(@as(?api.Reason, .failed), boxes[0].reason);
    try t.expectEqualStrings("the prompt's prefill needs 3.00 GiB but 2.25 GiB is usable above the 6.00 GiB floor (TF_DSV41_FLOOR_HARD_GIB)", boxes[0].message[0..boxes[0].len]);
    try t.expectEqualStrings("the prompt's prefill needs 3.00 GiB but 0.50 GiB is usable above the 6.00 GiB floor (TF_DSV41_FLOOR_HARD_GIB)", boxes[1].message[0..boxes[1].len]);
    try t.expectEqual(@as(u64, 2), r.read().failed(.planner_refused));
}

test "memory refusal words: the real planner's refusal reports priced need, usable above the floor and the floor" {
    var s: sched.Settings = .{ .floor = .{ .hard_gib = 6.0, .refuse_s = 30.0 } };
    s.price = .{ .chunk_gib = 1.0, .host_gib = 0.0, .index_gib = 2.0, .budget_mib = 256, .index_positions = 32768 };
    var p = sched.Planner.init(gpa, s);
    defer p.deinit();
    var said: std.heap.ArenaAllocator = .init(gpa);
    defer said.deinit();
    // usable = MemFree 8.75 GiB (no page cache credit); 32768 prompt rows priced 1 GiB once + 2 GiB index = 3 GiB
    const mi: sched.Meminfo = .{ .free = 8 * gib + 3 * gib / 4, .available = 8 * gib + 3 * gib / 4 };
    const job: sched.Job = .{ .key = 7, .n = 32769, .max_new = 4, .submitted = 0 };
    for ([_]f64{ 0, 31 }, 0..) |now, i| {
        var round = p.beginAdmit();
        defer round.deinit(gpa);
        const before = p.counts;
        const v = try p.admit(&round, job, null, now, mi);
        var words: []const u8 = "";
        const out = held(v, before, p.counts, said.allocator(), &words);
        if (i == 0) {
            try t.expectEqual(api.Rounds.Verdict{ .wait = .memory_floor }, out); // nothing refused before refuse_s
            continue;
        }
        try t.expectEqual(api.Rounds.Verdict.refuse, out);
        try t.expectEqualStrings("the prompt's prefill needs 3.00 GiB but 2.75 GiB is usable above the 6.00 GiB floor (TF_DSV41_FLOOR_HARD_GIB)", words);
    }
    try t.expectEqual(@as(u64, 1), p.counts.mem_refused);
}
