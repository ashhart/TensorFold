//! The producer over a synthetic engine state: file hand-offs replay, refusals leave reasons, each state is freed once.
const std = @import("std");
const fabric = @import("fabric");
const plan = @import("handoff/plan.zig");
const metal = @import("handoff/metal.zig");
const im = @import("handoff/import.zig");
const p2 = @import("handoff/p2.zig");
const s = @import("handoff/synth.zig");
const cx = @import("cuda_export.zig");
const cxt = @import("cuda_export_test.zig");
const file = @import("handoff_file.zig");
const serve = @import("cuda_export_serve.zig");

const gpa = std.testing.allocator;
const io = std.testing.io;
pub const model = "dsv41-test";

/// A source whose state is a synthetic world's; counts what it hands out and gets back.
pub const Fake = struct {
    arena: std.heap.ArenaAllocator,
    snap: cxt.Snap,
    pos: u64,
    taken: u32 = 0,
    released: u32 = 0,
    fail: bool = false,
    shard: u32 = 0,
    shards: u32 = 1,

    pub fn init(upto: u64) !*Fake {
        return initShard(upto, 0, 1);
    }

    /// Shard `shard` of `shards` KV_SPLIT producers of one synthetic world.
    pub fn initShard(upto: u64, shard: u32, shards: u32) !*Fake {
        const f = try gpa.create(Fake);
        f.* = .{ .arena = .init(gpa), .snap = undefined, .pos = upto, .shard = shard, .shards = shards };
        errdefer f.arena.deinit();
        const w = try s.make(f.arena.allocator(), .{ .upto = upto, .ds_rows = @intCast(@min(upto, 128)), .seed = upto, .world = shards, .split = shards > 1 });
        f.snap = try cxt.snapshotOf(f.arena.allocator(), w);
        if (shards > 1) for (f.snap.pages, w.cuda.sources) |*pg, src| {
            pg.comp = src.comp.ranks[shard];
            pg.index = src.index.ranks[shard];
        };
        return f;
    }

    pub fn deinit(f: *Fake) void {
        f.arena.deinit();
        gpa.destroy(f);
    }

    pub fn source(f: *Fake) cx.Source {
        return .{ .ptr = f, .take = take, .release = release };
    }

    fn take(ptr: *anyopaque, _: std.mem.Allocator, at: u64) anyerror!cx.Captured {
        const f: *Fake = @ptrCast(@alignCast(ptr));
        if (f.fail) return error.DeviceLost;
        f.taken += 1;
        // the engine hands out a copy: the export zeroes stale drafter rows in place
        const pieces = try f.arena.allocator().alloc(cx.Piece, f.snap.pieces.len);
        for (f.snap.pieces, pieces) |p, *o| o.* = .{ .role = p.role, .bytes = try f.arena.allocator().dupe(u8, p.bytes) };
        return .{ .ctx = f, .state = .{ .pos = at, .ds_rows = @min(at, 128), .pieces = if (f.shard == 0) pieces else &.{}, .pages = f.snap.pages, .shard = f.shard, .shards = f.shards } };
    }

    fn release(ctx: *anyopaque) void {
        const f: *Fake = @ptrCast(@alignCast(ctx));
        f.released += 1;
    }
};

pub fn tokensOf(arena: std.mem.Allocator, n: u64) ![]u32 {
    const t = try arena.alloc(u32, n);
    for (t, 0..) |*x, i| x.* = @intCast(i * 11 + 2);
    return t;
}

pub fn target(arena: std.mem.Allocator) !metal.Packed {
    const probe: metal.Packed = .{ .live = &.{}, .storage = &.{}, .layers = 43, .capacity = 1024 };
    return .{ .live = try arena.alloc(u8, probe.liveBytes()), .storage = try arena.alloc(u8, probe.storageBytesOf()), .layers = 43, .capacity = 1024 };
}

test "a handoff dumped to a directory replays into the importer; the tokens and no partial file sit beside it" {
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    var arena_state: std.heap.ArenaAllocator = .init(gpa);
    defer arena_state.deinit();
    const a = arena_state.allocator();
    const dir = try tmp.dir.realPathFileAlloc(io, ".", a);
    const dump = try std.fs.path.join(a, &.{ dir, "nested", "out" }); // made on open

    const fake = try Fake.init(250);
    defer fake.deinit();
    var problem: []const u8 = "";
    const p = try serve.Produce.open(gpa, io, fake.source(), .{ .dump = dump, .model = model }, &problem);
    defer p.stop();

    const tokens = try tokensOf(a, 250);
    const id: [16]u8 = .{ 0xde, 0xad } ++ @as([14]u8, @splat(7));
    const saved = try p.save(250);
    p.exported(id, tokens, saved);
    try std.testing.expectEqual(@as(u32, 1), fake.taken);
    try std.testing.expectEqual(@as(u32, 1), fake.released);

    var name_buf: [32 + file.extension.len]u8 = undefined;
    const bytes = try std.Io.Dir.cwd().readFileAlloc(io, try std.fs.path.join(a, &.{ dump, file.fileName(&name_buf, id) }), a, .limited(64 << 20));
    const ids_text = try std.Io.Dir.cwd().readFileAlloc(io, try std.fmt.allocPrint(a, "{s}/{x}.tokens.json", .{ dump, &id }), a, .limited(1 << 20));
    const parsed = try std.json.parseFromSlice([]u32, a, ids_text, .{});
    try std.testing.expectEqualSlices(u32, tokens, parsed.value);
    try std.testing.expectError(error.FileNotFound, std.Io.Dir.cwd().access(io, try std.fmt.allocPrint(a, "{s}/{x}.mkvh2.part", .{ dump, &id }), .{}));

    const shape: plan.Shape = .{ .upto = 250, .ds_rows = 128 };
    const via = try target(a);
    var imp = try im.Import.init(a, shape, .{ .@"packed" = via }, .{});
    var sink: p2.ShardSink = .{ .imp = &imp, .shard = 0 };
    var reason: fabric.decoder.Reason = .{};
    const got = try file.pull(a, bytes, .{ .model = model, .tokens = tokens, .protocol = 2 }, sink.sink(), &reason);
    try p2.check(a, shape, got.manifest);
    const done = try imp.complete();
    try std.testing.expectEqual(@as(u64, 250), done.upto);
    try std.testing.expectEqual(@as(u64, 122), done.ds_first);
}

test "an export that fails leaves its reason in the dump directory, and its state is released" {
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    var arena_state: std.heap.ArenaAllocator = .init(gpa);
    defer arena_state.deinit();
    const a = arena_state.allocator();
    const dump = try tmp.dir.realPathFileAlloc(io, ".", a);
    const fake = try Fake.init(100);
    defer fake.deinit();
    var problem: []const u8 = "";
    const p = try serve.Produce.open(gpa, io, fake.source(), .{ .dump = dump, .model = model }, &problem);
    defer p.stop();

    // a prompt whose length is not the state's position is not this state's
    const id: [16]u8 = @splat(3);
    p.exported(id, try tokensOf(a, 99), try p.save(100));
    try std.testing.expectEqual(@as(u32, 1), fake.released);
    const why = try std.Io.Dir.cwd().readFileAlloc(io, try std.fmt.allocPrint(a, "{s}/{x}.error", .{ dump, &id }), a, .limited(4096));
    try std.testing.expectEqualStrings("NotAHandoffPrompt", why);

    // a device read that fails is the lane host's `failed`
    fake.fail = true;
    try std.testing.expectError(error.DeviceLost, p.save(100));
    p.failed(@splat(4), "DeviceLost");
    const why2 = try std.Io.Dir.cwd().readFileAlloc(io, try std.fmt.allocPrint(a, "{s}/{x}.error", .{ dump, &@as([16]u8, @splat(4)) }), a, .limited(4096));
    try std.testing.expectEqualStrings("DeviceLost", why2);
}

test "a link's table holds the export until the decoder closes it, refuses a repeated id and an export past the cap" {
    var arena_state: std.heap.ArenaAllocator = .init(gpa);
    defer arena_state.deinit();
    const a = arena_state.allocator();
    const fake = try Fake.init(120);
    defer fake.deinit();
    // the link's listen mailbox is a device matter: the held-export bookkeeping is the producer's own
    var p: serve.Produce = .{ .gpa = gpa, .io = io, .source = fake.source(), .opts = .{ .link = "tf-test", .model = model, .held_bytes = 8 << 20 }, .table = .{ .gpa = gpa, .ttl_ns = std.time.ns_per_hour, .clock = fabric.words.nowNs, .cap_bytes = 8 << 20 } };
    defer p.table.deinit();
    defer {
        var it = p.held.valueIterator();
        while (it.next()) |h| {
            h.*.built.deinit(gpa);
            gpa.destroy(h.*);
        }
        p.held.deinit(gpa);
    }
    const tokens = try tokensOf(a, 120);
    const id: [16]u8 = @splat(9);
    p.exported(id, tokens, try p.save(120));
    const entry = p.table.get(id).?;
    try std.testing.expectEqual(@as(u16, 2), entry.ready.protocol());
    try std.testing.expectEqualSlices(u32, tokens, entry.ready.tokens);
    try std.testing.expectEqual(@as(u32, 1), fake.released);

    // the same id again: refused, the held export stays
    p.exported(id, tokens, try p.save(120));
    try std.testing.expectEqual(@as(usize, 1), p.held.count());
    try std.testing.expect(p.table.get(id).? == .ready);
    try std.testing.expectEqual(@as(u32, 2), fake.released);

    // an export past TF_PRODUCE_HELD_GIB's worth is refused by name: the decoder hears it
    const big: [16]u8 = @splat(10);
    p.exported(big, tokens, try p.save(120));
    try std.testing.expectEqualStrings("the producer already holds TF_PRODUCE_HELD_GIB of exports; it refuses more until the decoder closes some", p.table.get(big).?.failed);
    try std.testing.expectEqual(@as(usize, 1), p.held.count());

    // the decoder's CLOSE finishes it: the table reports its name and the producer frees it
    try p.table.finish(id);
    var done: std.ArrayList([]const u8) = .empty;
    defer done.deinit(gpa);
    try p.table.takeFinished(&done);
    try std.testing.expectEqual(@as(usize, 1), done.items.len);
    var hex: [32]u8 = undefined;
    _ = std.fmt.bufPrint(&hex, "{x}", .{&id}) catch unreachable;
    try std.testing.expectEqualStrings(&hex, done.items[0]);
}

fn readAll(r: *serve.Produce.Reading, into: *std.ArrayList(u8)) !void {
    while (try r.next()) |message| try into.appendSlice(gpa, message);
}

test "an HTTP producer streams a held export to any reader; a release or an expiry frees it at the last reader's close" {
    var arena_state: std.heap.ArenaAllocator = .init(gpa);
    defer arena_state.deinit();
    const a = arena_state.allocator();
    const fake = try Fake.init(250);
    defer fake.deinit();
    var problem: []const u8 = "";
    const p = try serve.Produce.open(gpa, io, fake.source(), .{ .http = true, .model = model, .ttl_ns = std.time.ns_per_hour }, &problem);
    const tokens = try tokensOf(a, 250);
    const id: [16]u8 = @splat(0x21);
    p.exported(id, tokens, try p.save(250));
    try std.testing.expectEqual(@as(usize, 1), p.held.count());
    try std.testing.expectEqual(@as(u32, 1), fake.released);

    // what a reader gets is what the file holds, and the stream says its length first
    var want: std.Io.Writer.Allocating = .init(gpa);
    defer want.deinit();
    try file.write(gpa, &want.writer, p.table.get(id).?.ready, model, 0, 1);
    var why: []const u8 = "";
    const first = try p.read(id, &why);
    const second = try p.read(id, &why); // another reader at once, on the same export
    try std.testing.expectEqual(@as(u64, want.written().len), first.size());
    var got: std.ArrayList(u8) = .empty;
    defer got.deinit(gpa);
    try readAll(first, &got);
    try std.testing.expectEqualSlices(u8, want.written(), got.items);
    first.close();

    // the decoder deletes it while the second reader is mid-stream: new readers find nothing, the second one finishes
    const manifest_len = (try second.next()).?.len; // the manifest
    try std.testing.expect(p.discard(id));
    try std.testing.expectEqual(@as(usize, 0), p.held.count());
    try std.testing.expectError(error.NotHeld, p.read(id, &why));
    try std.testing.expect(!p.discard(id));
    var rest: usize = 0;
    while (try second.next()) |message| rest += message.len;
    try std.testing.expectEqual(want.written().len, manifest_len + rest);
    second.close(); // the last close frees the export: the leak check proves it

    // a failed export is refused with its reason
    p.failed(@splat(0x22), "DeviceLost");
    try std.testing.expectError(error.Refused, p.read(@splat(0x22), &why));
    try std.testing.expectEqualStrings("DeviceLost", why);
    try std.testing.expectError(error.NotHeld, p.read(@splat(0x23), &why));
    p.stop();
}

test "an HTTP producer's export expires, and one being read outlives its expiry" {
    var arena_state: std.heap.ArenaAllocator = .init(gpa);
    defer arena_state.deinit();
    const a = arena_state.allocator();
    const fake = try Fake.init(130);
    defer fake.deinit();
    var problem: []const u8 = "";
    const p = try serve.Produce.open(gpa, io, fake.source(), .{ .http = true, .model = model, .ttl_ns = 20 * std.time.ns_per_ms }, &problem);
    const id: [16]u8 = @splat(0x31);
    p.exported(id, try tokensOf(a, 130), try p.save(130));
    var why: []const u8 = "";
    const reading = try p.read(id, &why);
    _ = try reading.next();
    try std.Io.sleep(io, .fromMilliseconds(60), .awake);
    try std.testing.expectError(error.NotHeld, p.read(id, &why)); // the sweep took it
    var rest: usize = 0;
    while (try reading.next()) |message| rest += message.len;
    try std.testing.expect(rest > 0); // the reader that held it still gets every frame
    reading.close();
    p.stop();
}

test "an export converted off the engine thread is awaited by its reader, and stop waits for the converters" {
    var arena_state: std.heap.ArenaAllocator = .init(gpa);
    defer arena_state.deinit();
    const a = arena_state.allocator();
    const fake = try Fake.init(250);
    defer fake.deinit();
    var problem: []const u8 = "";
    const p = try serve.Produce.open(gpa, io, fake.source(), .{ .http = true, .model = model, .ttl_ns = std.time.ns_per_hour }, &problem);
    const tokens = try tokensOf(a, 250);
    var ids: [4][16]u8 = undefined;
    for (&ids, 0..) |*id, i| {
        id.* = @splat(0x40 + @as(u8, @intCast(i)));
        p.exportedBg(id.*, tokens, try p.save(250)); // the tokens are copied: the caller's slice may go at once
    }
    // a reader of each finds its export (converting, or converted) and gets what `file.write` gives for it
    for (ids) |id| {
        var why: []const u8 = "";
        const r = try p.read(id, &why);
        var got: std.ArrayList(u8) = .empty;
        defer got.deinit(gpa);
        const size = r.size();
        try readAll(r, &got);
        r.close();
        try std.testing.expect(got.items.len > 0);
        try std.testing.expectEqual(@as(u64, got.items.len), size);
    }
    var why: []const u8 = "";
    try std.testing.expectError(error.NotHeld, p.read(@splat(0x4f), &why)); // an id nobody exports is not waited for
    p.stop(); // frees every held export and waits for converters: the leak check proves both
    try std.testing.expectEqual(@as(u32, 4), fake.released);
}

test "a KV_SPLIT pair's producers each dump their shard under one id, and the importer takes both" {
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    var arena_state: std.heap.ArenaAllocator = .init(gpa);
    defer arena_state.deinit();
    const a = arena_state.allocator();
    const dir = try tmp.dir.realPathFileAlloc(io, ".", a);
    const upto: u64 = 700;
    const tokens = try tokensOf(a, upto);
    const id: [16]u8 = @splat(0x44);
    const shape: plan.Shape = .{ .upto = upto, .ds_rows = 128, .shards = 2, .split = true };
    const via = try target(a);
    var imp = try im.Import.init(a, shape, .{ .@"packed" = via }, .{});
    for (0..2) |k| {
        const fake = try Fake.initShard(upto, @intCast(k), 2);
        defer fake.deinit();
        const dump = try std.fmt.allocPrint(a, "{s}/shard{d}", .{ dir, k });
        var problem: []const u8 = "";
        const p = try serve.Produce.open(gpa, io, fake.source(), .{ .dump = dump, .model = model, .shard = @intCast(k), .shards = 2 }, &problem);
        defer p.stop();
        p.exported(id, tokens, try p.save(upto));
        var name_buf: [32 + file.extension.len]u8 = undefined;
        const bytes = try std.Io.Dir.cwd().readFileAlloc(io, try std.fs.path.join(a, &.{ dump, file.fileName(&name_buf, id) }), a, .limited(64 << 20));
        var sink: p2.ShardSink = .{ .imp = &imp, .shard = @intCast(k) };
        var reason: fabric.decoder.Reason = .{};
        // a shard's stream is for its own rank and the pair's size only
        try std.testing.expectError(error.Mismatch, file.pull(a, bytes, .{ .model = model, .tokens = tokens, .protocol = 2 }, sink.sink(), &reason));
        const got = try file.pull(a, bytes, .{ .model = model, .tokens = tokens, .protocol = 2, .tp_rank = k, .tp_size = 2 }, sink.sink(), &reason);
        var sh = shape;
        sh.shard = @intCast(k);
        try p2.check(a, sh, got.manifest);
    }
    const done = try imp.complete();
    try std.testing.expectEqual(upto, done.upto);
}

test "an HTTP producer that also dumps writes an admitted export's file, and one refused at the cap leaves only its reason" {
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    var arena_state: std.heap.ArenaAllocator = .init(gpa);
    defer arena_state.deinit();
    const a = arena_state.allocator();
    const dump = try tmp.dir.realPathFileAlloc(io, ".", a);
    const fake = try Fake.init(130);
    defer fake.deinit();
    var problem: []const u8 = "";
    const p = try serve.Produce.open(gpa, io, fake.source(), .{ .http = true, .dump = dump, .model = model, .ttl_ns = std.time.ns_per_hour }, &problem);
    const tokens = try tokensOf(a, 130);
    const cwd = std.Io.Dir.cwd();
    var name_buf: [32 + file.extension.len]u8 = undefined;

    const kept: [16]u8 = @splat(0x61);
    p.exported(kept, tokens, try p.save(130));
    var want: std.Io.Writer.Allocating = .init(gpa);
    defer want.deinit();
    try file.write(gpa, &want.writer, p.table.get(kept).?.ready, model, 0, 1);
    const got = try cwd.readFileAlloc(io, try std.fs.path.join(a, &.{ dump, file.fileName(&name_buf, kept) }), a, .limited(64 << 20));
    try std.testing.expectEqualSlices(u8, want.written(), got);

    p.table.cap_bytes = p.table.held_bytes; // full: the next export is refused
    const refused: [16]u8 = @splat(0x62);
    p.exported(refused, tokens, try p.save(130));
    const mkvh = try std.fs.path.join(a, &.{ dump, file.fileName(&name_buf, refused) });
    try std.testing.expectError(error.FileNotFound, cwd.readFileAlloc(io, mkvh, a, .limited(64 << 20)));
    const part = try std.fmt.allocPrint(a, "{s}.part", .{mkvh});
    try std.testing.expectError(error.FileNotFound, cwd.readFileAlloc(io, part, a, .limited(64 << 20)));
    const ids = try std.fmt.allocPrint(a, "{s}/{x}.tokens.json", .{ dump, &refused });
    try std.testing.expectError(error.FileNotFound, cwd.readFileAlloc(io, ids, a, .limited(64 << 20)));
    const why = try cwd.readFileAlloc(io, try std.fmt.allocPrint(a, "{s}/{x}.error", .{ dump, &refused }), a, .limited(4096));
    try std.testing.expect(std.mem.indexOf(u8, why, "TF_PRODUCE_HELD_GIB") != null);
    var reason: []const u8 = "";
    try std.testing.expectError(error.Refused, p.read(refused, &reason));
    p.stop();
    try std.testing.expectEqual(fake.taken, fake.released);
}

/// A reader asking for `id` again and again while its export is admitted or refused.
const Race = struct {
    p: *serve.Produce,
    id: [16]u8,
    tokens: []const u32,
    saved: *serve.Saved,
    done: std.atomic.Value(bool) = .init(false),
    /// a read that found the export (pinned it) or failed past the lookup: it reached a refused export
    touched: bool = false,
    /// through `exportedBg`, as the cut hands an export over
    bg: bool,

    fn record(r: *Race) void {
        if (r.bg) r.p.exportedBg(r.id, r.tokens, r.saved) else r.p.exported(r.id, r.tokens, r.saved);
        r.done.store(true, .release);
    }

    fn read(r: *Race) void {
        var why: []const u8 = "";
        while (!r.touched) {
            const last = r.done.load(.acquire);
            if (r.p.read(r.id, &why)) |_| r.touched = true else |err| switch (err) {
                error.NotHeld, error.Refused => {},
                else => r.touched = true,
            }
            if (last) return;
        }
    }
};

/// Exports refused at the cap, each with a reader asking beside it from the moment both queue on the producer's lock.
fn raceRefusals(p: *serve.Produce, tokens: []const u32, bg: bool) !void {
    p.exported(@splat(0x50), tokens, try p.save(tokens.len));
    p.table.cap_bytes = p.table.held_bytes; // full: every later export of this size is refused
    for (0..40) |i| {
        var race: Race = .{ .p = p, .id = @splat(0x51), .tokens = tokens, .saved = try p.save(tokens.len), .bg = bg };
        race.id[0] = @intCast(i);
        while (!p.lock.tryLock()) std.atomic.spinLoopHint(); // both threads queue on it, then race when it opens
        const recorder = try std.Thread.spawn(.{}, Race.record, .{&race});
        const reader = try std.Thread.spawn(.{}, Race.read, .{&race});
        try std.Io.sleep(io, .fromMilliseconds(30), .awake);
        p.lock.unlock();
        recorder.join();
        reader.join();
        if (race.touched) return error.ReaderReachedARefusedExport;
        try std.testing.expect(p.table.get(race.id).? == .failed);
    }
    try std.testing.expectEqual(@as(usize, 1), p.held.count());
}

test "an export refused at the cap is never visible to a reader racing its admission, so none frees under a pin" {
    var arena_state: std.heap.ArenaAllocator = .init(gpa);
    defer arena_state.deinit();
    const fake = try Fake.init(40);
    defer fake.deinit();
    var problem: []const u8 = "";
    const p = try serve.Produce.open(gpa, io, fake.source(), .{ .http = true, .model = model, .ttl_ns = std.time.ns_per_hour }, &problem);
    try raceRefusals(p, try tokensOf(arena_state.allocator(), 40), false);
    p.stop();
    try std.testing.expectEqual(fake.taken, fake.released);
}

test "an export converted inline while both converters are busy is refused at the cap before a reader can see it" {
    var arena_state: std.heap.ArenaAllocator = .init(gpa);
    defer arena_state.deinit();
    const fake = try Fake.init(40);
    defer fake.deinit();
    var problem: []const u8 = "";
    const p = try serve.Produce.open(gpa, io, fake.source(), .{ .http = true, .model = model, .ttl_ns = std.time.ns_per_hour }, &problem);
    p.building.store(serve.Produce.max_building, .release); // the converters are taken: `exportedBg` converts inline
    try raceRefusals(p, try tokensOf(arena_state.allocator(), 40), true);
    try std.testing.expectEqual(@as(usize, 0), p.pending.count()); // an inline conversion is never pending
    p.building.store(0, .release);
    p.stop();
    try std.testing.expectEqual(fake.taken, fake.released);
}

/// A file under `dir` named for `id`, or null when it is not there.
fn fileOf(a: std.mem.Allocator, dir: []const u8, id: [16]u8, suffix: []const u8) !?[]const u8 {
    const path = try std.fmt.allocPrint(a, "{s}/{x}{s}", .{ dir, &id, suffix });
    return std.Io.Dir.cwd().readFileAlloc(io, path, a, .limited(64 << 20)) catch |err| if (err == error.FileNotFound) null else err;
}

/// How many entries `dir` holds.
fn entries(dir: std.Io.Dir) !usize {
    var n: usize = 0;
    var it = dir.iterate();
    while (try it.next(io)) |_| n += 1;
    return n;
}

test "a dump that fails at any step after its tokens leaves only its reason, and an earlier export stays whole" {
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var arena_state: std.heap.ArenaAllocator = .init(gpa);
    defer arena_state.deinit();
    const a = arena_state.allocator();
    const dump = try tmp.dir.realPathFileAlloc(io, ".", a);
    const fake = try Fake.init(130);
    defer fake.deinit();
    var problem: []const u8 = "";
    const p = try serve.Produce.open(gpa, io, fake.source(), .{ .dump = dump, .model = model }, &problem);
    defer p.stop();
    const tokens = try tokensOf(a, 130);
    const kept: [16]u8 = @splat(0x70);
    p.exported(kept, tokens, try p.save(130));
    const kept_state = (try fileOf(a, dump, kept, file.extension)).?;
    const kept_tokens = (try fileOf(a, dump, kept, ".tokens.json")).?;
    try std.testing.expectEqual(@as(usize, 2), try entries(tmp.dir));

    for ([_]serve.Produce.DumpStep{ .create, .write, .flush, .rename }, 0..) |step, i| {
        const id: [16]u8 = @splat(0x71 + @as(u8, @intCast(i)));
        p.dump_fault = step;
        p.exported(id, tokens, try p.save(130));
        p.dump_fault = null;
        try std.testing.expectEqualStrings("DumpFault", (try fileOf(a, dump, id, ".error")) orelse "");
        try std.testing.expectEqual(@as(usize, 3 + i), try entries(tmp.dir)); // the earlier two and a reason each
        try std.testing.expectEqualSlices(u8, kept_state, (try fileOf(a, dump, kept, file.extension)).?);
        try std.testing.expectEqualSlices(u8, kept_tokens, (try fileOf(a, dump, kept, ".tokens.json")).?);
    }
    try std.testing.expectEqual(fake.taken, fake.released);
}

test "a dump under an id an earlier export holds is refused, and that export's files stay byte for byte" {
    var tmp = std.testing.tmpDir(.{ .iterate = true });
    defer tmp.cleanup();
    var arena_state: std.heap.ArenaAllocator = .init(gpa);
    defer arena_state.deinit();
    const a = arena_state.allocator();
    const dump = try tmp.dir.realPathFileAlloc(io, ".", a);
    const fake = try Fake.init(130);
    defer fake.deinit();
    var problem: []const u8 = "";
    const p = try serve.Produce.open(gpa, io, fake.source(), .{ .dump = dump, .model = model }, &problem);
    defer p.stop();
    const id: [16]u8 = @splat(0x78);
    p.exported(id, try tokensOf(a, 130), try p.save(130));
    const kept_state = (try fileOf(a, dump, id, file.extension)).?;
    const kept_tokens = (try fileOf(a, dump, id, ".tokens.json")).?;

    const other = try tokensOf(a, 130);
    for (other) |*t| t.* += 1; // another prompt under the same id
    for ([_]?serve.Produce.DumpStep{ null, .rename }) |step| {
        p.dump_fault = step;
        p.exported(id, other, try p.save(130));
        p.dump_fault = null;
        try std.testing.expectEqualStrings("HandoffFileExists", (try fileOf(a, dump, id, ".error")) orelse "");
        try std.testing.expectEqualSlices(u8, kept_state, (try fileOf(a, dump, id, file.extension)).?);
        try std.testing.expectEqualSlices(u8, kept_tokens, (try fileOf(a, dump, id, ".tokens.json")).?);
        try std.testing.expectEqual(@as(usize, 3), try entries(tmp.dir));
    }
}

const OpenPause = struct {
    entered: std.atomic.Value(bool) = .init(false),
    release: std.atomic.Value(bool) = .init(false),
    stop_done: std.atomic.Value(bool) = .init(false),
    read_err: ?anyerror = null,

    fn hook(ctx: ?*anyopaque) void {
        const g: *OpenPause = @ptrCast(@alignCast(ctx.?));
        g.entered.store(true, .release);
        while (!g.release.load(.acquire)) std.atomic.spinLoopHint();
    }

    fn reader(g: *OpenPause, p: *serve.Produce, id: [16]u8) void {
        var why: []const u8 = "";
        if (p.read(id, &why)) |r| {
            r.close();
        } else |err| {
            g.read_err = err;
        }
    }

    fn stopper(g: *OpenPause, p: *serve.Produce) void {
        p.stop();
        g.stop_done.store(true, .release);
    }
};

test "stop waits for an opening reader before pinning and rejects new reads while stopping" {
    var arena_state: std.heap.ArenaAllocator = .init(gpa);
    defer arena_state.deinit();
    const fake = try Fake.init(40);
    defer fake.deinit();
    var problem: []const u8 = "";
    const p = try serve.Produce.open(gpa, io, fake.source(), .{ .http = true, .model = model, .ttl_ns = std.time.ns_per_hour }, &problem);
    const id: [16]u8 = @splat(0x88);
    p.exported(id, try tokensOf(arena_state.allocator(), 40), try p.save(40));

    var pause: OpenPause = .{};
    p.read_hook = OpenPause.hook;
    p.read_hook_ctx = &pause;

    const rd = try std.Thread.spawn(.{}, OpenPause.reader, .{ &pause, p, id });
    while (!pause.entered.load(.acquire)) std.Io.sleep(io, .fromMilliseconds(1), .awake) catch {};
    const st = try std.Thread.spawn(.{}, OpenPause.stopper, .{ &pause, p });
    std.Io.sleep(io, .fromMilliseconds(20), .awake) catch {};
    // Fail-before teardown check: stop must not complete while the opening reader is paused before pin.
    try std.testing.expect(!pause.stop_done.load(.acquire));

    // Clear the hook so a new concurrent read during stopping does not block, and must fail NotHeld.
    p.read_hook = null;
    var why: []const u8 = "";
    try std.testing.expectError(error.NotHeld, p.read(id, &why));

    pause.release.store(true, .release);
    rd.join();
    st.join();
    try std.testing.expectEqual(@as(?anyerror, error.NotHeld), pause.read_err);
    try std.testing.expectEqual(fake.taken, fake.released);
}
