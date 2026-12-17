//! Flash Next keeps exact message-start states: default-on rules, cut plan, budget and cache-off parity.
const std = @import("std");
const api = @import("engine_api");
const pc = api.prompt_cache;
const flash = @import("flashnext");
const snaps = @import("cuda_snaps.zig");
const t = std.testing;

/// A host-memory state after `at` prompt tokens, as the cache's budget arithmetic sees it.
const Fake = struct {
    gpa: std.mem.Allocator,
    live: u32 = 0,

    const State = struct { at: u32 };

    fn snapshots(f: *Fake) pc.Snapshots {
        return .{ .ptr = f, .vtable = &.{ .bytes = bytes, .save = save, .restore = restore, .drop = drop } };
    }
    fn size(at: u32) u64 {
        return 64 + 8 * @as(u64, at);
    }
    fn bytes(_: *anyopaque, at: u32) u64 {
        return size(at);
    }
    fn save(ptr: *anyopaque, _: ?*anyopaque, at: u32) anyerror!pc.Saved {
        const f: *Fake = @ptrCast(@alignCast(ptr));
        const s = try f.gpa.create(State);
        s.* = .{ .at = at };
        return s;
    }
    fn restore(ptr: *anyopaque, _: ?*anyopaque, saved: pc.Saved) anyerror!void {
        const f: *Fake = @ptrCast(@alignCast(ptr));
        const s: *State = @ptrCast(@alignCast(saved));
        f.live = s.at;
    }
    fn drop(ptr: *anyopaque, saved: pc.Saved) void {
        const f: *Fake = @ptrCast(@alignCast(ptr));
        f.gpa.destroy(@as(*State, @ptrCast(@alignCast(saved))));
    }
};

fn rules() pc.Rules {
    return snaps.passRules(flash.native, 4096);
}

fn tokens(a: std.mem.Allocator, n: usize, salt: u32) ![]u32 {
    const out = try a.alloc(u32, n);
    for (out, 0..) |*v, i| v.* = @intCast((i * 7 + salt) % 65521);
    return out;
}

fn has(marks: []const u32, at: u32) bool {
    return std.mem.indexOfScalar(u32, marks, at) != null;
}

/// The distinct message starts a plan keeps.
fn planned(marks: []const u32, messages: []const u32) usize {
    var n: usize = 0;
    for (messages, 0..) |at, i| n += @intFromBool(has(marks, at) and !has(messages[0..i], at));
    return n;
}

/// Only the plan's message-start marks, in order.
fn startsOf(a: std.mem.Allocator, marks: []const u32, messages: []const u32) ![]u32 {
    var out: std.ArrayList(u32) = .empty;
    defer out.deinit(a);
    for (marks) |m| if (has(messages, m)) try out.append(a, m);
    return out.toOwnedSlice(a);
}

/// Chunk ends from `from`: the next kept mark or the grid step, whichever comes first.
fn walk(out: []usize, from: usize, len: usize, step: usize, marks: []const u32) usize {
    var n: usize = 0;
    var at = from;
    while (at < len) {
        var end = @min(len, at + step);
        for (marks) |m| {
            if (m > at and m < end) end = m;
        }
        std.debug.assert(end > at);
        out[n] = end;
        n += 1;
        at = end;
    }
    return n;
}

test "flashnext message starts: proven starts are default-on and its cold prompt cuts stay main's" {
    const r = rules();
    try t.expectEqual(@as(u8, 4), r.message_starts);
    try t.expectEqual(@as(u32, 1), r.lookahead);
    try t.expectEqual(@as(u32, 256), r.min_gap);
    try t.expectEqual(@as(u32, 0), r.min_prompt);
    try t.expect(!r.planned and !r.chunk_starts);
    // No server chunk plan means a cold prompt still runs the engine's own chunks, not tiny message cuts.
    try t.expectEqual(@as(u32, 0), snaps.requestStep(flash.native));
    try t.expectEqual(@as(u32, 256), snaps.requestMinimum(flash.native));
    try t.expectEqual(@as(u8, 0), snaps.cacheRules(struct {}).message_starts);
}

test "flashnext message starts: zero, duplicates, out-of-range and end-of-prompt starts are ignored" {
    const gpa = t.allocator;
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    const len = 6000;
    const history = 5000;
    const prompt = try tokens(a, len, 3);
    // 0 and 1 are before the first usable start; 6000 is the prompt's end; 7000 lies past it; 512 repeats.
    const starts = [_]u32{ 0, 1, 512, 512, 2048, 6000, 7000 };
    var f: Fake = .{ .gpa = gpa };
    var s = pc.Store.init(gpa, f.snapshots(), rules(), 1 << 30);
    defer s.deinit();
    s.message_starts = &starts;
    const p = try s.beginUser(a, prompt, history, 0, 0, &.{}, &.{}, null, &.{});
    try t.expect(has(p.marks, 512));
    try t.expect(has(p.marks, 2048)); // a role header's start is a valid cut
    try t.expect(!has(p.marks, 0) and !has(p.marks, 1) and !has(p.marks, 6000) and !has(p.marks, 7000));
    try t.expectEqual(@as(usize, 2), planned(p.marks, &starts));
    // The state at the role header's start holds that token and its one-token lookahead.
    try t.expect(s.keepBorn(prompt, len, 2048, null, &.{}, &.{}));
    var found: ?*pc.Entry = null;
    for (s.entries.items) |e| if (e.at == 2048) {
        found = e;
        break;
    };
    const entry = found orelse return error.MissingStart;
    try t.expectEqual(@as(usize, 2049), entry.tokens.len);
    try t.expectEqual(prompt[2048], entry.tokens[2048]);
}

test "flashnext message starts: an edited turn resumes at its start and keeps the same cuts after it" {
    const gpa = t.allocator;
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    const len = 6000;
    const history = 5000;
    const step = 1024;
    const prompt = try tokens(a, len, 5);
    const starts = [_]u32{ 512, 2048, 4096 };
    var f: Fake = .{ .gpa = gpa };
    var s = pc.Store.init(gpa, f.snapshots(), rules(), 1 << 30);
    defer s.deinit();
    s.message_starts = &starts;
    const first = try s.beginUser(a, prompt, history, 0, 0, &.{}, &.{}, null, &.{});
    try t.expectEqual(@as(usize, 3), planned(first.marks, &starts));
    for (first.marks) |at| try t.expect(s.keepBorn(prompt, len, at, null, &.{}, &.{}));
    // The next turn edits the last user turn: the longest kept prefix ends at 2048, not at 0.
    const edited = try a.dupe(u32, prompt);
    edited[3000] +%= 1;
    const second = try s.beginUser(a, edited, history, 0, 0, &.{}, &.{}, null, &.{});
    try t.expectEqual(@as(u32, 2048), second.from);
    try t.expect(has(second.marks, 4096));
    try t.expect(!has(second.marks, 512) and !has(second.marks, 2048));
    const fresh_starts = try startsOf(a, first.marks, &starts);
    const resumed_starts = try startsOf(a, second.marks, &starts);
    var fresh: [16]usize = undefined;
    var resumed: [16]usize = undefined;
    const nf = walk(&fresh, 0, len, step, fresh_starts);
    const nr = walk(&resumed, 2048, len, step, resumed_starts);
    try t.expect(nf > nr);
    try t.expectEqualSlices(usize, fresh[nf - nr .. nf], resumed[0..nr]);
}

test "flashnext message starts: every save fits the budget and the slots it leaves" {
    const gpa = t.allocator;
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    const len = 6000;
    const history = 5000;
    const prompt = try tokens(a, len, 7);
    const starts = [_]u32{ 512, 2048, 4096 };
    const endpoint: u64 = Fake.size(history);
    const cases = [_]struct { budget: u64, most: usize, want: usize }{
        .{ .budget = endpoint, .most = 99, .want = 0 },
        .{ .budget = endpoint + 100, .most = 99, .want = 0 },
        .{ .budget = endpoint + Fake.size(512), .most = 99, .want = 1 },
        .{ .budget = endpoint + Fake.size(2048), .most = 99, .want = 1 },
        .{ .budget = endpoint + Fake.size(4096) + Fake.size(2048), .most = 99, .want = 2 },
        .{ .budget = 1 << 30, .most = 2, .want = 1 },
        .{ .budget = 1 << 30, .most = 99, .want = 3 },
    };
    for (cases) |c| {
        var f: Fake = .{ .gpa = gpa };
        var s = pc.Store.init(gpa, f.snapshots(), rules(), c.budget);
        defer s.deinit();
        s.most = c.most;
        s.message_starts = &starts;
        const p = try s.beginUser(a, prompt, history, 0, 0, &.{}, &.{}, null, &.{});
        try t.expectEqual(c.want, planned(p.marks, &starts));
        for (p.marks) |at| _ = s.keepBorn(prompt, len, at, null, &.{}, &.{});
        try t.expect(s.held + s.spare() <= c.budget);
        try t.expect(s.entries.items.len <= c.most);
    }
}

test "flashnext message starts: malformed starts and cache off plan no state and resume at 0" {
    const gpa = t.allocator;
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    const prompt = try tokens(a, 6000, 11);
    // Unsorted, with a zero, a duplicate, the end and an out-of-range start.
    const weird = [_]u32{ 0, 7000, 6000, 5, 5, 2048 };
    var f: Fake = .{ .gpa = gpa };
    var s = pc.Store.init(gpa, f.snapshots(), rules(), 1 << 30);
    defer s.deinit();
    s.message_starts = &weird;
    const p = try s.beginUser(a, prompt, 5000, 0, 0, &.{}, &.{}, null, &.{});
    for (p.marks) |m| if (has(&weird, m)) try t.expect(m > 0 and m < prompt.len);
    for (p.marks, 0..) |m, i| for (p.marks[i + 1 ..]) |n| try t.expect(m != n);
    // A zero budget is --prompt-cache-gib 0: nothing is kept, so a second turn starts at 0.
    var off = pc.Store.init(gpa, f.snapshots(), rules(), 0);
    defer off.deinit();
    off.message_starts = &[_]u32{ 512, 2048, 4096 };
    const q = try off.beginUser(a, prompt, 5000, 0, 0, &.{}, &.{}, null, &.{});
    for (q.marks) |at| try t.expect(!off.keepBorn(prompt, @intCast(prompt.len), at, null, &.{}, &.{}));
    try t.expectEqual(@as(u64, 0), off.held);
    const again = try off.beginUser(a, prompt, 5000, 0, 0, &.{}, &.{}, null, &.{});
    try t.expectEqual(@as(u32, 0), again.from);
}

test "flashnext message starts: environment counts preserve defaults and stay within their own family" {
    const sys = @import("sys");
    const names = [_][:0]const u8{ "TF_FLASHNEXT_MESSAGE_STARTS", "TF_PROMPT_MESSAGE_STARTS_HEAD" };
    var previous: [names.len]?[:0]u8 = @splat(null);
    for (names, &previous) |name, *old| if (sys.getenv(name)) |v| {
        old.* = try t.allocator.dupeSentinel(u8, v, 0);
    };
    defer for (names, previous) |name, old| if (old) |v| {
        _ = sys.env.setenv(name, v, 1);
        t.allocator.free(v);
    } else {
        _ = sys.env.unsetenv(name);
    };
    for ([_]?[:0]const u8{ null, "", "0", "1", "2", "8", "255", "256", "18446744073709551616", "bad" }) |raw| {
        for (names) |name| try t.expectEqual(@as(c_int, 0), if (raw) |v| sys.env.setenv(name, v, 1) else sys.env.unsetenv(name));
        const n = if (raw) |v| std.fmt.parseInt(u8, v, 10) catch null else null;
        try t.expectEqual(n orelse 4, rules().message_starts);
        try t.expectEqual(n orelse 4, snaps.cacheRules(flash.native).message_starts);
        try t.expectEqual(n orelse 4, @import("snap_rules.zig").cacheRules(flash.native).message_starts);
        const Other = struct {
            pub const model_type = "fixture";
            pub const snap_message_starts: u8 = 7;
        };
        try t.expectEqual(@as(u8, 7), snaps.passRules(Other, 4096).message_starts);
        try t.expectEqual(@as(u8, 7), @import("snap_rules.zig").cacheRules(Other).message_starts);
        var f: Fake = .{ .gpa = t.allocator };
        var s = pc.Store.init(t.allocator, f.snapshots(), rules(), 1 << 30);
        defer s.deinit();
        try t.expectEqual(n orelse 0, s.rules.head_message_starts);
        try t.expectEqual(n orelse 4, s.rules.message_starts);
    }
}

const SharedFake = struct {
    pool: @import("core").kv_pool.Pool,
    prompts: ?@import("core").kv_prompts.Prompts = null,

    pub const model_type = flash.native.model_type;
    pub const snap_message_starts = flash.native.snap_message_starts;
    pub fn share_pool(ptr: *anyopaque) ?*@import("core").kv_pool.Pool {
        return &of(ptr).pool;
    }
    pub fn share_attach(ptr: *anyopaque, prompts: ?@import("core").kv_prompts.Prompts) void {
        of(ptr).prompts = prompts;
    }
    pub fn snap_bytes(_: *anyopaque, _: u32) u64 {
        return 1;
    }
    pub fn snap_save(ptr: *anyopaque, _: ?*anyopaque, _: u32) anyerror!pc.Saved {
        return ptr;
    }
    pub fn snap_restore(_: *anyopaque, _: ?*anyopaque, _: pc.Saved) anyerror!void {}
    pub fn snap_drop(_: *anyopaque, _: pc.Saved) void {}
    fn of(ptr: *anyopaque) *SharedFake {
        return @ptrCast(@alignCast(ptr));
    }
};

test "flashnext message starts: total override reaches copied and shared-page stores" {
    const sys = @import("sys");
    const hooks = @import("core").kv_prompts;
    const names = [_][:0]const u8{ "TF_FLASHNEXT_MESSAGE_STARTS", "TF_PROMPT_MESSAGE_STARTS_HEAD" };
    var previous: [names.len]?[:0]u8 = @splat(null);
    for (names, &previous) |name, *old| if (sys.getenv(name)) |v| {
        old.* = try t.allocator.dupeSentinel(u8, v, 0);
    };
    defer for (names, previous) |name, old| if (old) |v| {
        _ = sys.env.setenv(name, v, 1);
        t.allocator.free(v);
    } else {
        _ = sys.env.unsetenv(name);
    };
    const messages = [_]u32{ 512, 1024, 1536, 2048, 2560, 3072, 3584, 4096 };
    const cases = [_]struct { raw: ?[:0]const u8, total: u8, tail: []const u32, mixed: []const u32 }{
        .{ .raw = null, .total = 4, .tail = &.{ 2560, 3072, 3584, 4096 }, .mixed = &.{ 512, 1024, 3584, 4096 } },
        .{ .raw = "", .total = 4, .tail = &.{ 2560, 3072, 3584, 4096 }, .mixed = &.{ 512, 1024, 3584, 4096 } },
        .{ .raw = "0", .total = 0, .tail = &.{}, .mixed = &.{} },
        .{ .raw = "1", .total = 1, .tail = &.{4096}, .mixed = &.{512} },
        .{ .raw = "2", .total = 2, .tail = &.{ 3584, 4096 }, .mixed = &.{ 512, 1024 } },
        .{ .raw = "8", .total = 8, .tail = &messages, .mixed = &messages },
        .{ .raw = "255", .total = 255, .tail = &messages, .mixed = &messages },
    };
    for (cases) |c| for ([_]?[:0]const u8{ null, "2", "255" }) |head_raw| {
        try t.expectEqual(@as(c_int, 0), if (c.raw) |v| sys.env.setenv(names[0], v, 1) else sys.env.unsetenv(names[0]));
        try t.expectEqual(@as(c_int, 0), if (head_raw) |v| sys.env.setenv(names[1], v, 1) else sys.env.unsetenv(names[1]));
        const head = if (head_raw) |v| try std.fmt.parseInt(u8, v, 10) else 0;
        const want = if (head == 0) c.tail else if (head == 2) c.mixed else messages[0..@min(c.total, messages.len)];
        var arena: std.heap.ArenaAllocator = .init(t.allocator);
        defer arena.deinit();
        const a = arena.allocator();
        const prompt = try tokens(a, 6144, 13);
        var f: Fake = .{ .gpa = t.allocator };
        var copied = pc.Store.init(t.allocator, f.snapshots(), snaps.storeRules(flash.native, 1, 4096), 1 << 30);
        defer copied.deinit();
        copied.message_starts = &messages;
        const cp = try copied.beginUser(a, prompt, 5120, 0, 0, &.{}, &.{}, null, &.{});
        try t.expectEqual(c.total, copied.rules.message_starts);
        try t.expectEqual(head, copied.rules.head_message_starts);
        try t.expectEqualSlices(u32, want, try startsOf(a, cp.marks, &messages));
        var shared: SharedFake = .{ .pool = try @import("core").kv_pool.Pool.init(t.allocator, 64, 1) };
        defer shared.pool.deinit();
        const adapter = (try @import("cuda_prompt_pages.zig").Adapter.open(SharedFake, t.allocator, &shared, 128, 16)).?;
        defer adapter.close();
        try t.expectEqual(c.total, adapter.store.rules.message_starts);
        try t.expectEqual(head, adapter.store.rules.head_message_starts);
        var q: hooks.Query = .of(prompt);
        q.message_starts = &messages;
        var owner: u8 = 0;
        var adopt: std.ArrayList(u32) = .empty;
        defer adopt.deinit(t.allocator);
        const sp = try shared.prompts.?.begin(q, 5120, &.{}, &owner, &adopt);
        defer shared.prompts.?.free(sp.marks);
        try t.expectEqualSlices(u32, want, try startsOf(a, sp.marks, &messages));
        try t.expectEqual(@as(usize, 0), adopt.items.len);
    };
}
