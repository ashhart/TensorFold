//! Opt-in DFlash2 rows in Qwen4 prompt snapshots: a restored stream's target and drafter equal a cold pass's.
const std = @import("std");
const t = std.testing;
const a = t.allocator;
const Api = @import("core").api;
const L = @import("core").lanes;
const n = @import("../../../tests/qwen4/numeric_gpu.zig");
const E = @import("engine.zig").Engine(n.G);
const D = @import("numeric_lanes_test.zig").D;
const A = @import("lanes_adapter.zig").Adapter(E, D, L);
const dw = @import("qwen27_dflash").weights;
const fixtures = @import("qwen27_dflash").fixtures;
const lt = @import("dflash2_lanes_test.zig");
const taps = @import("snapshot_taps.zig");
const Hooks = @import("lane_snapshots.zig").Hooks(A, Api.prompt_cache);
const Store = Api.prompt_cache.Store;
const Reuse = L.stream.Reuse;
const span = 16; // the toy draft's window: rows a drafter reads behind its pending token, plus that token's row

const Rig = struct {
    f: lt.Fx,
    drawer: D = .{},
    adapter: A = undefined,
    draft: fixtures.Store = undefined,
    graph: dw.Graph = undefined,
    platform: lt.Platform = undefined,
    served: *lt.Serve = undefined,
    wrap: L.drafted.Drafted = undefined,
    hooks: Hooks = undefined,
    model: [32]u8 = undefined,
    fn open(on: bool) !*Rig {
        const r = try a.create(Rig);
        r.* = .{ .f = try lt.Fx.openWindow(1, 8) };
        r.adapter = try A.init(a, r.f.e, &r.drawer);
        r.model = r.adapter.key;
        r.draft = try fixtures.Store.initConfig(a, lt.draftConfig());
        r.graph = try r.draft.graph(a);
        lt.seed(&r.draft);
        r.platform = .{ .b = r.f.b };
        r.served = try lt.Serve.open(a, &r.platform, r.f.e, &r.adapter, &r.graph, 7, 0.01);
        r.wrap = try L.drafted.Drafted.init(a, r.adapter.backend(), r.served.drafter.drafter());
        r.hooks = .{ .adapter = &r.adapter };
        if (on) taps.enable(&r.adapter, &r.graph.config, "drafter-a");
        return r;
    }
    fn close(r: *Rig) void {
        r.hooks.reclaimDrained();
        r.wrap.deinit();
        r.served.deinit();
        r.graph.deinit();
        r.draft.deinit();
        r.adapter.deinitDrained();
        r.f.deinit();
        a.destroy(r);
    }
    fn family(r: *Rig) Api.prompt_cache.Snapshots {
        return r.hooks.snapshots();
    }
    fn prefill(r: *Rig, s: *L.Stream) !void {
        try r.wrap.backend().prefill(s);
    }
    fn release(r: *Rig, s: *L.Stream) void {
        r.wrap.backend().release(s);
    }
    /// A leased slot's ring holds whatever its last stream left: a restore must not lean on it.
    fn scrub(r: *Rig) void {
        for (r.f.e.slots) |slot| if (slot.rows) |ring| @memset(ring, 0x5a);
    }
    fn entry(r: *Rig, s: *const L.Stream) !op.Context {
        for (r.served.drafter.entries) |e| if (e.stream == s) return e.context;
        return error.TestUnexpectedResult;
    }
};
const op = @import("qwen27_dflash").operators;

fn stream(id: []const u8, prompt: []const u32, reuse: Reuse) !L.Stream {
    return L.Stream.init(a, .{ .id = id, .prompt = prompt, .max_new = 2, .drafts = true, .reuse = reuse });
}

fn words(comptime len: usize, salt: u32) [len]u32 {
    var out: [len]u32 = undefined;
    for (&out, 0..) |*w, i| w.* = (@as(u32, @intCast(i)) * 7 + salt) % 31 + 1;
    return out;
}

/// The state a prompt pass leaves: target snapshot bytes (KV, GDN, conv, logits), tap rows, draft context and rows.
const Grab = struct {
    target: []u8,
    rows: []u8,
    begin: u64,
    end: u64,
    draft: []u8,
    fn deinit(g: *Grab) void {
        a.free(g.target);
        a.free(g.rows);
        a.free(g.draft);
    }
    fn expectSame(want: Grab, got: Grab) !void {
        try t.expectEqualSlices(u8, want.target, got.target);
        try t.expectEqualSlices(u8, want.rows, got.rows);
        try t.expectEqual(want.begin, got.begin);
        try t.expectEqual(want.end, got.end);
        try t.expectEqualSlices(u8, want.draft, got.draft);
    }
};

fn grab(r: *Rig, s: *L.Stream) !Grab {
    const f = r.family();
    const saved = try f.vtable.save(f.ptr, s, @intCast(s.prompt_len));
    defer f.vtable.drop(f.ptr, saved);
    const snap: *A.Snap = @ptrCast(@alignCast(saved));
    try t.expect(snap.last_valid);
    const context = try r.entry(s);
    const o = r.served.o;
    const x = try o.cacheOf(context.cache);
    try t.expectEqual(context.begin, x.begin);
    try t.expectEqual(context.end, x.end);
    const row = @as(usize, o.c.kvWidth()) * 2;
    var draft: std.ArrayList(u8) = .empty;
    errdefer draft.deinit(a);
    for (0..o.c.layers) |layer| for ([_]@TypeOf(x.keys){ x.keys, x.values }) |ring| {
        for (@as(usize, @intCast(x.begin))..@as(usize, @intCast(x.end))) |pos| {
            try draft.appendSlice(a, ring[layer][(pos % o.cap) * row ..][0..row]);
        }
    };
    const target = try a.dupe(u8, snap.buffer[0..snap.bytes]);
    errdefer a.free(target);
    const rows = try a.dupe(u8, if (snap.taps) |k| k.buffer else &.{});
    errdefer a.free(rows);
    const rings = try draft.toOwnedSlice(a);
    return .{ .target = target, .rows = rows, .begin = context.begin, .end = context.end, .draft = rings };
}

/// A cold pass over `prompt`, its state grabbed before release.
fn cold(r: *Rig, prompt: []const u32) !Grab {
    var s = try stream("cold", prompt, .{});
    defer s.deinit(a);
    try r.prefill(&s);
    defer r.release(&s);
    return grab(r, &s);
}

/// A snapshot of `prompt`'s own whole pass (with its final logits); the caller drops it.
fn kept(r: *Rig, prompt: []const u32) !*anyopaque {
    var s = try stream("kept", prompt, .{});
    defer s.deinit(a);
    try r.prefill(&s);
    defer r.release(&s);
    const f = r.family();
    return f.vtable.save(f.ptr, &s, @intCast(s.prompt_len));
}

const Reply = struct { tokens: []u32, drafted: u64, accepted: u64, digest: u64, cached: u32, failed: bool };
/// The lane core's whole reply, the drafter's lattice digest reset first so equal rounds give equal digests.
fn reply(r: *Rig, prompt: []const u32, reuse: Reuse) !Reply {
    var config = try L.Config.init(a, r.wrap.facts(r.adapter.facts()), 8, 7);
    defer config.deinit(a);
    config.timed = false;
    var clock: L.backend.WallClock = .{ .io = t.io };
    var core = L.Engine.init(a, &config, r.wrap.backend(), clock.clock());
    defer core.deinit();
    var s = try L.Stream.init(a, .{ .id = "reply", .prompt = prompt, .max_new = 12, .drafts = true, .reuse = reuse });
    defer s.deinit(a);
    r.served.o.digest = 0;
    try core.addStream(&s);
    var steps: usize = 0;
    while (core.activeCount() > 0) : (steps += 1) {
        try t.expect(steps < 64);
        try core.step();
    }
    const digest = r.served.o.digest;
    const tokens = try a.dupe(u32, s.emitted());
    return .{
        .tokens = tokens,
        .drafted = s.drafted,
        .accepted = s.accepted,
        .digest = digest,
        .cached = s.cached,
        .failed = s.reuse_failed,
    };
}

/// Keeps the state at each mark of one prompt pass, noting the first position whose taps the pass kept.
const Marks = struct {
    store: *Store,
    adapter: *A,
    taps_from: [4]usize = @splat(0),
    count: usize = 0,
    fn at(p: *anyopaque, s: *L.Stream, end: u32) void {
        const m: *Marks = @ptrCast(@alignCast(p));
        m.taps_from[m.count] = (m.adapter.find(s) catch unreachable).taps_from;
        m.count += 1;
        _ = m.store.keep(s.prompt(), end, s, &.{}, &.{});
    }
    fn pass(m: *Marks, r: *Rig, prompt: []const u32, cuts: []const u32) !void {
        var s = try stream("marks", prompt, .{ .marks = cuts, .hook = .{ .ptr = m, .at = at } });
        defer s.deinit(a);
        try r.prefill(&s);
        r.release(&s);
    }
};

test "Qwen4 DFlash2 snapshot: restored KV, GDN, logits, taps and draft rows equal a cold pass at every boundary" {
    const r = try Rig.open(true);
    defer r.close();
    const prompt = words(20, 3);
    var want = try cold(r, &prompt);
    defer want.deinit();
    try t.expectEqual(@as(u64, 20 - span), want.begin);
    try t.expectEqual(@as(u64, 19), want.end);
    for ([_]u32{ 4, 12, 19, 20 }) |at| {
        const saved = try kept(r, prompt[0..at]);
        defer r.family().vtable.drop(r.family().ptr, saved);
        const snap: *A.Snap = @ptrCast(@alignCast(saved));
        try t.expectEqual(@as(usize, at -| span), snap.taps.?.first);
        try t.expectEqual(@as(usize, @min(at, span)), snap.taps.?.rows);
        r.scrub();
        var s = try stream("warm", &prompt, .{ .saved = saved, .at = at });
        defer s.deinit(a);
        try r.prefill(&s);
        defer r.release(&s);
        try t.expect(!s.reuse_failed);
        try t.expectEqual(at, s.cached);
        try t.expectEqual(@as(?u32, at -| span), s.rebuilt);
        var got = try grab(r, &s);
        defer got.deinit();
        try want.expectSame(got);
    }
}

test "Qwen4 DFlash2 snapshot: replies from a restored prompt equal cold ones token for token, with equal draft rounds" {
    const r = try Rig.open(true);
    defer r.close();
    const prompt = words(20, 5);
    const plain = try reply(r, &prompt, .{});
    defer a.free(plain.tokens);
    try t.expect(plain.drafted > 0 and plain.digest != 0);
    for ([_]u32{ 12, 20 }) |at| {
        const saved = try kept(r, prompt[0..at]);
        defer r.family().vtable.drop(r.family().ptr, saved);
        r.scrub();
        const warm = try reply(r, &prompt, .{ .saved = saved, .at = at });
        defer a.free(warm.tokens);
        try t.expect(!warm.failed);
        try t.expectEqual(at, warm.cached);
        try t.expectEqualSlices(u32, plain.tokens, warm.tokens);
        const want = [3]u64{ plain.drafted, plain.accepted, plain.digest };
        try t.expectEqual(want, [3]u64{ warm.drafted, warm.accepted, warm.digest });
    }
}

test "Qwen4 DFlash2 snapshot: another model, drafter, ring manifest or rows-less state is refused; the pass runs cold" {
    const r = try Rig.open(true);
    defer r.close();
    const prompt = words(20, 7);
    var want = try cold(r, &prompt);
    defer want.deinit();
    const saved = try kept(r, prompt[0..12]);
    defer r.family().vtable.drop(r.family().ptr, saved);
    const own = r.adapter.key;
    const drafter = taps.identity(&r.graph.config, "drafter-a");
    const manifest = A.SnapRows.manifest(r.f.e, span, r.graph.config.tapIds());
    try t.expectEqualSlices(u8, &own, &taps.key(r.model, drafter, manifest));
    var other_model = r.model;
    other_model[0] ^= 1;
    const keys = [_][32]u8{
        taps.key(other_model, drafter, manifest),
        taps.key(r.model, taps.identity(&r.graph.config, "drafter-b"), manifest),
        taps.key(r.model, drafter, A.SnapRows.manifest(r.f.e, span - 1, r.graph.config.tapIds())),
        taps.key(r.model, drafter, A.SnapRows.manifest(r.f.e, span, r.graph.config.tapIds()[0..1])),
        r.model,
    };
    for (keys) |k| {
        try t.expect(!std.mem.eql(u8, &k, &own));
        r.adapter.key = k;
        var s = try stream("other", &prompt, .{ .saved = saved, .at = 12 });
        defer s.deinit(a);
        try r.prefill(&s);
        defer r.release(&s);
        try t.expect(s.reuse_failed);
        try t.expectEqual(@as(?anyerror, error.Qwen4SnapshotIdentity), s.reuse_error);
        try t.expectEqual(@as(u32, 0), s.cached);
        try t.expectEqual(@as(?u32, null), s.rebuilt);
        r.adapter.key = own; // the cold pass's own state, grabbed under the key its snapshot needs
        var got = try grab(r, &s);
        defer got.deinit();
        try want.expectSame(got);
    }
    r.adapter.snap_span = 0; // a state kept without drafter rows under the same key never resumes a drafted pool
    const bare = try kept(r, prompt[0..12]);
    defer r.family().vtable.drop(r.family().ptr, bare);
    r.adapter.snap_span = span;
    try t.expect(@as(*A.Snap, @ptrCast(@alignCast(bare))).taps == null);
    var s = try stream("bare", &prompt, .{ .saved = bare, .at = 12 });
    defer s.deinit(a);
    try r.prefill(&s);
    defer r.release(&s);
    try t.expect(s.reuse_failed);
    try t.expectEqual(@as(?anyerror, error.Qwen4SnapshotTaps), s.reuse_error);
    try t.expect(r.f.e.healthy());
}

test "Qwen4 DFlash2 snapshot: drafter rows are charged to the pool budget, which evicts or refuses and never overruns" {
    const r = try Rig.open(true);
    defer r.close();
    const f = r.family();
    const row = r.f.e.featureRowBytes();
    var state = r.f.e.slots[0].state;
    for ([_]u32{ 4, 16, 24 }) |at| {
        state.pos = at;
        try t.expectEqual(try A.Snap.charge(&state) + @min(at, span) * row + @sizeOf(?A.Snap.Taps), f.vtable.bytes(f.ptr, at));
    }
    const prompt = words(40, 9);
    const on16 = f.vtable.bytes(f.ptr, 16);
    const on24 = f.vtable.bytes(f.ptr, 24);
    for ([_]u64{ on16 - 1, on16, on16 + on24 - 1 }) |budget| {
        var store = Store.init(a, f, .{ .min_prompt = 1, .min_gap = 1, .chunk = 1 }, budget);
        defer store.deinit();
        var marks: Marks = .{ .store = &store, .adapter = &r.adapter };
        try marks.pass(r, &prompt, &.{ 16, 24 });
        try t.expect(store.held <= store.budget);
        try t.expectEqual(@as(usize, if (budget < on16) 0 else 1), store.entries.items.len);
        for (store.entries.items) |e| {
            const snap: *A.Snap = @ptrCast(@alignCast(e.saved));
            try t.expectEqual(f.vtable.bytes(f.ptr, e.at), snap.charged);
            try t.expectEqual(snap.charged, e.bytes);
        }
        try t.expect(r.f.e.healthy());
    }
}

test "Qwen4 DFlash2 snapshot: the longest kept boundary under a changed suffix resumes and equals a cold pass" {
    const r = try Rig.open(true);
    defer r.close();
    const f = r.family();
    var store = Store.init(a, f, .{ .min_prompt = 1, .min_gap = 1, .chunk = 1 }, std.math.maxInt(u64));
    defer store.deinit();
    const prompt = words(40, 11);
    var marks: Marks = .{ .store = &store, .adapter = &r.adapter };
    try marks.pass(r, &prompt, &.{ 16, 24 });
    try t.expectEqual(@as(usize, 2), store.entries.items.len);
    try t.expectEqual([2]usize{ 0, 0 }, marks.taps_from[0..2].*); // chunks before a mark keep their taps
    var long = prompt[0..34].*;
    long[30] = 1 + long[30] % 30;
    var short = prompt[0..24].*;
    short[20] = 1 + short[20] % 30;
    for ([_][]const u32{ &long, &short }, [_]u32{ 24, 16 }) |next, at| {
        const found = try store.lookup(a, next, @intCast(next.len), &.{}, &.{}, &.{});
        defer a.free(found.marks);
        const e = found.entry.?;
        defer store.resumed(e, next, true);
        try t.expectEqual(at, e.at);
        var want = try cold(r, next);
        defer want.deinit();
        r.scrub();
        var s = try stream("next", next, .{ .saved = e.saved, .at = e.at });
        defer s.deinit(a);
        try r.prefill(&s);
        defer r.release(&s);
        try t.expect(!s.reuse_failed);
        try t.expectEqual(at, s.cached);
        try t.expectEqual(@as(?u32, at - span), s.rebuilt);
        var got = try grab(r, &s);
        defer got.deinit();
        try want.expectSame(got);
    }
}

test "Qwen4 DFlash2 snapshot: off by default, states, budget, tap skipping and the drafter's resume are unchanged" {
    const r = try Rig.open(false);
    defer r.close();
    const set = try @import("sys").environment.read(bool, "TF_QWEN4_DFLASH_SNAPSHOT", false);
    try taps.configure(.cuda, &r.adapter, &r.graph.config, "drafter-a");
    try t.expectEqual(@as(usize, 0), r.adapter.snap_span);
    try taps.configure(.metal, &r.adapter, &r.graph.config, "drafter-a");
    try t.expectEqual(@as(usize, if (set) span else 0), r.adapter.snap_span);
    if (set) return error.SkipZigTest; // the switch is on in this process: the rest needs it unset
    try t.expectEqualSlices(u8, &r.model, &r.adapter.key);
    const f = r.family();
    var state = r.f.e.slots[0].state;
    state.pos = 16;
    try t.expectEqual(try A.Snap.charge(&state), f.vtable.bytes(f.ptr, 16));
    var store = Store.init(a, f, .{ .min_prompt = 1, .min_gap = 1, .chunk = 1 }, std.math.maxInt(u64));
    defer store.deinit();
    const prompt = words(40, 13);
    var marks: Marks = .{ .store = &store, .adapter = &r.adapter };
    try marks.pass(r, &prompt, &.{16});
    try t.expectEqual(@as(usize, 16), marks.taps_from[0]); // out-of-reach chunks still skip their taps
    const e = store.entries.items[0];
    const snap: *A.Snap = @ptrCast(@alignCast(e.saved));
    try t.expect(snap.taps == null);
    try t.expectEqual(f.vtable.bytes(f.ptr, 16), snap.charged);
    var next = prompt[0..24].*;
    next[20] = 1 + next[20] % 30;
    var s = try stream("off", &next, .{ .saved = e.saved, .at = 16 });
    defer s.deinit(a);
    try r.prefill(&s);
    defer r.release(&s);
    try t.expect(!s.reuse_failed);
    try t.expectEqual(@as(u32, 16), s.cached);
    try t.expectEqual(@as(?u32, null), s.rebuilt);
    const context = try r.entry(&s);
    try t.expectEqual([2]u64{ 16, 23 }, [2]u64{ context.begin, context.end }); // the drafter starts at the restore
}

/// The fields a Qwen4 snapshot had before drafter rows existed: their size is the header a default-off charge counts.
fn Before(comptime B: type) type {
    return struct {
        a: std.mem.Allocator,
        backend: *B,
        c: *const @import("config.zig").Config,
        key: [32]u8,
        buffer: B.Buffer,
        tokens: []u32,
        at: usize,
        bytes: usize,
        payload_bytes: usize,
        charged: u64,
        ready: bool = false,
        last_valid: bool = false,
        retained_next: ?*@This() = null,
    };
}

test "Qwen4 DFlash2 snapshot: off, every byte charge equals the charge before drafter rows, header included" {
    const r = try Rig.open(false);
    defer r.close();
    const B = std.meta.Child(@FieldType(A.Snap, "backend"));
    try t.expectEqual(@sizeOf(Before(B)), A.Snap.header_bytes);
    const f = r.family();
    var state = r.f.e.slots[0].state;
    var at16: u64 = 0;
    for ([_]u32{ 1, 4, 16, 24, 40 }) |at| {
        state.pos = at;
        const before = try B.allocationBytes(try A.Snap.deviceBytes(&state)) + @sizeOf(Before(B)) + @as(u64, at) * 4;
        try t.expectEqual(before, try A.Snap.charge(&state));
        try t.expectEqual(before, f.vtable.bytes(f.ptr, at));
        if (at == 16) at16 = before;
    }
    var store = Store.init(a, f, .{ .min_prompt = 1, .min_gap = 1, .chunk = 1 }, std.math.maxInt(u64));
    defer store.deinit();
    const prompt = words(40, 17);
    var marks: Marks = .{ .store = &store, .adapter = &r.adapter };
    try marks.pass(r, &prompt, &.{16});
    const snap: *A.Snap = @ptrCast(@alignCast(store.entries.items[0].saved));
    try t.expect(snap.taps == null);
    try t.expectEqual(at16, snap.charged);
    try t.expectEqual(at16, store.entries.items[0].bytes);
}
