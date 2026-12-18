//! Prompt-row scoring on the tiny Metal model: capabilities, exact rows and ranks, reply rows, cache bypass.
const std = @import("std");
const pkg = @import("dsv41_metal");
const host = @import("dsv41");
const fs = @import("fixture_serve.zig");
const ff = @import("fixture_fwd.zig");

const api = host.api;
const lanes = host.lanes;
const Served = host.serve_lanes.Served;
const testing = std.testing;
const gpa = testing.allocator;
const io = testing.io;
const seed = 71;

var next_id: api.Id = 1;

const Box = struct {
    mutex: std.Io.Mutex = .init,
    tokens: std.ArrayList(u32) = .empty,
    rows: std.ArrayList(api.LogprobRow) = .empty,
    reply_rows: std.ArrayList(api.LogprobRow) = .empty,
    prompt_events: usize = 0,
    done: bool = false,
    reason: ?api.Reason = null,
    cached: u32 = 0,

    fn event(ctx: *anyopaque, _: api.Id, e: *const api.Event) void {
        const b: *Box = @ptrCast(@alignCast(ctx));
        b.mutex.lockUncancelable(io);
        defer b.mutex.unlock(io);
        switch (e.*) {
            .tokens => |ts| b.tokens.appendSlice(gpa, ts) catch {},
            .prompt_logprobs => |rs| {
                b.prompt_events += 1;
                b.rows.appendSlice(gpa, rs) catch {};
            },
            .logprobs => |rs| b.reply_rows.appendSlice(gpa, rs) catch {},
            .prefilled => |n| b.cached = n,
            .finished => |fin| {
                b.done = true;
                b.reason = fin.reason;
            },
            else => {},
        }
    }
    fn wait(b: *Box) !void {
        for (0..600_000) |_| {
            b.mutex.lockUncancelable(io);
            const done = b.done;
            b.mutex.unlock(io);
            if (done) return;
            std.Io.sleep(io, .fromMilliseconds(1), .awake) catch {};
        }
        return error.Timeout;
    }
    fn deinit(b: *Box) void {
        b.tokens.deinit(gpa);
        b.rows.deinit(gpa);
        b.reply_rows.deinit(gpa);
    }
};

fn ask(e: api.Engine, prompt: []const u32, max: u32, k: ?u8, drafts: bool) !Box {
    return askScored(e, prompt, max, k, null, drafts);
}

fn askScored(e: api.Engine, prompt: []const u32, max: u32, k: ?u8, reply_k: ?u8, drafts: bool) !Box {
    var b: Box = .{};
    errdefer b.deinit();
    const r: api.Request = .{ .prompt = prompt, .max_tokens = max, .drafts = drafts, .prompt_logprobs = k, .logprobs = reply_k };
    next_id += 1;
    try e.submit(next_id, &r, .{ .ctx = &b, .event = Box.event });
    try b.wait();
    try testing.expectEqual(api.Reason.length, b.reason.?);
    return b;
}

fn referenceRow(m: *pkg.serve.Metal, ids: []const u32, at: usize, k: u8) !lanes.logprob.Row {
    const tg = m.t.target();
    _ = try tg.prefill(0, ids[0 .. at + 1], null, @intCast(at + 1));
    defer tg.release(0);
    const c = m.t.env.c;
    const lg = m.t.pr.?.logits(c)[0..@as(usize, c.vocab)];
    var r = lanes.logprob.f32Row(lg, ids[at + 1], k);
    for (lg) |x| r.rank += @intFromBool(x >= lg[ids[at + 1]]);
    return r;
}

fn firstToken(m: *pkg.serve.Metal, ids: []const u32) !u32 {
    const tg = m.t.target();
    const tok = try tg.prefill(0, ids, null, @intCast(ids.len));
    tg.release(0);
    return tok;
}

test "dsv41 metal prompt rows: capability, exact rows across chunks, single-token prompt" {
    const p = try ff.ids(gpa, &fs.config(), 132, 901);
    defer gpa.free(p);
    const m = try fs.open(gpa, io, seed, .{ .slots = 1, .drafts = false });
    const s = try Served.open(gpa, io, m.model(), ".", null);
    defer Served.close(s);
    try testing.expect(s.host.info_.capability(.logprobs));
    try testing.expect(s.host.info_.capability(.prompt_logprobs));
    const e = s.engine();
    const k: u8 = 20;
    var b = try ask(e, p, 1, k, false);
    defer b.deinit();
    try testing.expectEqual(@as(usize, 1), b.prompt_events);
    try testing.expectEqual(p.len - 1, b.rows.items.len);
    const refm = try fs.open(gpa, io, seed, .{ .slots = 1, .drafts = false });
    defer fs.close(refm);
    for (b.rows.items, 0..) |row, i| {
        const want = try referenceRow(refm, p, i, k);
        try testing.expectEqual(want.token, row.token);
        try testing.expectEqual(want.count, row.count);
        try testing.expectEqual(want.logprob, row.logprob);
        try testing.expectEqual(want.rank, row.rank);
        try testing.expectEqualSlices(u32, want.ids[0..want.count], row.ids[0..row.count]);
        try testing.expectEqualSlices(f32, want.logprobs[0..want.count], row.logprobs[0..row.count]);
    }
    try testing.expectEqual(try firstToken(refm, p), b.tokens.items[0]);
    var one = try ask(e, p[0..1], 1, k, false);
    defer one.deinit();
    try testing.expectEqual(@as(usize, 1), one.prompt_events);
    try testing.expectEqual(@as(usize, 0), one.rows.items.len);
    try testing.expectEqual(@as(usize, 1), one.tokens.items.len);
    try testing.expectEqual(try firstToken(refm, p[0..1]), one.tokens.items[0]);
}

test "dsv41 metal prompt rows: normal prefill/decode and prefix cache stay identical" {
    const p = try ff.ids(gpa, &fs.config(), 48, 902);
    defer gpa.free(p);
    const refm = try fs.open(gpa, io, seed, .{ .slots = 1, .drafts = false });
    defer fs.close(refm);
    const want = try refm.t.serial(0, p, 8, null);
    defer gpa.free(want);
    const m = try fs.open(gpa, io, seed, .{ .slots = 1, .drafts = true, .cache_bytes = 1 << 30 });
    const s = try Served.open(gpa, io, m.model(), ".", null);
    defer Served.close(s);
    const e = s.engine();
    var scored = try ask(e, p, 1, 20, true);
    defer scored.deinit();
    try testing.expectEqual(p.len - 1, scored.rows.items.len);
    try testing.expectEqual(@as(u32, 0), scored.cached);
    try testing.expectEqual(@as(u64, 0), m.t.stats.hits);
    var first = try ask(e, p, 8, null, true);
    defer first.deinit();
    try testing.expectEqualSlices(u32, want, first.tokens.items);
    try testing.expectEqual(@as(u32, 0), first.cached);
    try testing.expectEqual(@as(u64, 0), m.t.stats.hits);
    var repeat = try ask(e, p, 8, null, true);
    defer repeat.deinit();
    try testing.expectEqualSlices(u32, want, repeat.tokens.items);
    try testing.expect(repeat.cached >= p.len);
    const hits = m.t.stats.hits;
    var scored2 = try ask(e, p, 1, 20, true);
    defer scored2.deinit();
    try testing.expectEqual(p.len - 1, scored2.rows.items.len);
    try testing.expectEqual(@as(u32, 0), scored2.cached);
    try testing.expectEqual(hits, m.t.stats.hits);
    var after = try ask(e, p, 8, null, true);
    defer after.deinit();
    try testing.expectEqualSlices(u32, want, after.tokens.items);
    try testing.expect(after.cached >= p.len);
}

test "dsv41 metal prompt rows: a request scoring prompt and reply gets the reply rows of a reply-only request" {
    const p = try ff.ids(gpa, &fs.config(), 40, 903);
    defer gpa.free(p);
    const m = try fs.open(gpa, io, seed, .{ .slots = 1, .drafts = false });
    const s = try Served.open(gpa, io, m.model(), ".", null);
    defer Served.close(s);
    const e = s.engine();
    var want = try askScored(e, p, 4, null, 3, false);
    defer want.deinit();
    var both = try askScored(e, p, 4, 20, 3, false);
    defer both.deinit();
    try testing.expectEqual(p.len - 1, both.rows.items.len);
    try testing.expectEqualSlices(u32, want.tokens.items, both.tokens.items);
    try testing.expectEqual(want.reply_rows.items.len, both.reply_rows.items.len);
    for (want.reply_rows.items, both.reply_rows.items) |w, g| {
        try testing.expectEqual(w.token, g.token);
        try testing.expectEqual(w.count, g.count);
        try testing.expectEqual(@as(u32, @bitCast(w.logprob)), @as(u32, @bitCast(g.logprob)));
        try testing.expectEqualSlices(u32, w.ids[0..w.count], g.ids[0..g.count]);
        try testing.expectEqualSlices(f32, w.logprobs[0..w.count], g.logprobs[0..g.count]);
    }
}
