//! Decode step graphs keyed by host words: capture once and replay while keyed host state holds.
const std = @import("std");
const graph = @import("graph.zig");
const Stream = @import("stream.zig").Stream;

/// Graphs kept at once (least recently used replaced), and step keys remembered while not yet captured.
pub const slots = 64;
const seen_n = 256;
/// Sightings a key needs before capture: two at first, up to `most_need` for a kind whose graphs do not replay.
pub const least_need: u8 = 2;
pub const most_need: u8 = 8;

/// One kept graph: its executable, its key's words and hash, its last use and its replays since capture.
pub const Entry = struct {
    exec: ?graph.Exec = null,
    words: []u64 = &.{},
    hash: u64 = 0,
    used: u64 = 0,
    nodes: usize = 0,
    kind: u8 = 0,
    replays: u32 = 0,
};

const Seen = struct { hash: u64 = 0, count: u8 = 0 };

/// What a graph cache does with one pass: run eager, capture into slot, update in place, or replay.
pub const Op = enum(u8) { eager = 0, capture = 1, update = 2, replay = 3 };

/// One pass's decision: `cache` names the cache, `slot`/`way` the entry, `clear` resets the cache first.
pub const Action = struct {
    cache: u8 = 0,
    op: Op = .eager,
    way: u8 = 0,
    clear: bool = false,
    slot: u32 = 0,
};

/// A step-graph cache over step kinds `Kind` (u64-backed enum, values from 1); `family` prefixes logs.
pub fn Cache(comptime Kind: type, comptime family: []const u8) type {
    return struct {
        const Self = @This();
        const kinds = @typeInfo(Kind).@"enum".field_names.len + 1;

        gpa: ?std.mem.Allocator = null,
        entries: [slots]Entry = @splat(.{}),
        last_slot: ?u32 = null,
        /// Keys of steps run plain, with their sightings: a key is captured on its `need[kind]`th.
        seen: [seen_n]Seen = @splat(.{}),
        seen_at: usize = 0,
        /// The step being keyed (begin, then word / fields and the family's own key words).
        words: std.ArrayList(u64) = .empty,
        tick: u64 = 0,
        captures: u64 = 0,
        replays: u64 = 0,
        /// Sightings before capture: +1 on low-replay eviction, -1 at 8 replays; preserved across clears.
        need: [kinds]u8 = @splat(least_need),
        kind_captures: [kinds]u64 = @splat(0),
        kind_replays: [kinds]u64 = @splat(0),
        /// A capture or instantiation failed: graphs off for the engine's life, every step plain.
        broken: bool = false,

        /// Frees every graph and sighting; the broken flag, each kind's need and the counts stay.
        pub fn clear(c: *Self) void {
            const kept: Self = .{ .broken = c.broken, .need = c.need, .kind_captures = c.kind_captures, .kind_replays = c.kind_replays, .captures = c.captures, .replays = c.replays };
            if (c.gpa) |gpa| {
                for (&c.entries) |*en| if (en.words.len > 0) gpa.free(en.words);
                c.words.deinit(gpa);
            }
            for (&c.entries) |*en| if (en.exec) |*x| x.deinit();
            c.* = kept;
        }

        /// A graph leaving: whether its kind's captures pay (see `need`).
        pub fn judge(c: *Self, en: *const Entry) void {
            const k = en.kind;
            const was = c.need[k];
            if (en.replays < 2 and c.need[k] < most_need) c.need[k] += 1;
            if (en.replays >= 8 and c.need[k] > least_need) c.need[k] -= 1;
            if (c.need[k] != was) std.log.info(family ++ ": decode graph {t} steps now captured on sighting {d} (a graph left after {d} replays)", .{ @as(Kind, @fromBackingInt(@intCast(k))), c.need[k], en.replays });
        }

        /// Starts a step's key.
        pub fn begin(c: *Self, gpa: std.mem.Allocator, kind: Kind) !void {
            c.gpa = gpa;
            c.words.clearRetainingCapacity();
            try c.word(@backingInt(kind));
        }

        /// One more word of the step's key.
        pub fn word(c: *Self, v: u64) !void {
            try c.words.append(c.gpa.?, v);
        }

        /// Flattened u64 word count of a struct of u64s and nested structs.
        fn fieldWordCount(comptime T: type) usize {
            var total: usize = 0;
            inline for (@typeInfo(T).@"struct".field_names) |name| {
                const FT = @FieldType(T, name);
                total += switch (@typeInfo(FT)) {
                    .@"struct" => fieldWordCount(FT),
                    else => 1,
                };
            }
            return total;
        }

        fn appendFieldsAssumeCapacity(c: *Self, v: anytype) void {
            inline for (@typeInfo(@TypeOf(v)).@"struct".field_names) |name| switch (@typeInfo(@TypeOf(@field(v, name)))) {
                .@"struct" => c.appendFieldsAssumeCapacity(@field(v, name)),
                else => c.words.appendAssumeCapacity(@as(u64, @field(v, name))),
            };
        }

        /// Every u64 of a struct of u64s and such structs, in field order, with a single capacity reservation.
        pub fn fields(c: *Self, v: anytype) !void {
            const count = comptime fieldWordCount(@TypeOf(v));
            if (count == 0) return;
            try c.words.ensureUnusedCapacity(c.gpa.?, count);
            c.appendFieldsAssumeCapacity(v);
        }

        /// Runs the keyed step from its graph (replayed or captured on `need[kind]`th sighting); false: plain.
        pub fn run(c: *Self, stream: Stream, step: anytype) !bool {
            if (c.broken) return false;
            // Repeated decode shapes can replay with one exact key comparison and no hash or scan.
            if (c.last_slot) |slot| {
                const en = &c.entries[slot];
                if (en.exec != null and std.mem.eql(u64, en.words, c.words.items))
                    return c.replay(slot, stream, step);
            }
            const hash = c.keyHash();
            return c.applyHashed(c.decideHashed(hash), hash, stream, step);
        }

        /// Policy for the keyed step: replay hit, capture into victim on `need[kind]`th sighting, else plain.
        pub fn decide(c: *Self) Action {
            if (c.broken) return .{};
            return c.decideHashed(c.keyHash());
        }

        fn keyHash(c: *const Self) u64 {
            return std.hash.Wyhash.hash(0, std.mem.sliceAsBytes(c.words.items));
        }

        fn decideHashed(c: *Self, hash: u64) Action {
            const key = c.words.items;
            const kind: u8 = @intCast(key[0]);
            for (&c.entries, 0..) |*en, i| {
                if (en.exec == null or en.hash != hash or !std.mem.eql(u64, en.words, key)) continue;
                return .{ .op = .replay, .slot = @intCast(i) };
            }
            if (!c.sighted(hash, c.need[kind])) return .{};
            const en = c.victim();
            return .{ .op = .capture, .slot = @intCast((@intFromPtr(en) - @intFromPtr(&c.entries[0])) / @sizeOf(Entry)) };
        }

        /// Applies `a` on entry `a.slot`; false runs plain; mismatched key recaptures before replay.
        pub fn apply(c: *Self, a: Action, stream: Stream, step: anytype) !bool {
            if (c.broken or a.op == .eager) return false;
            return c.applyHashed(a, c.keyHash(), stream, step);
        }

        fn applyHashed(c: *Self, a: Action, hash: u64, stream: Stream, step: anytype) !bool {
            if (a.op == .eager) return false;
            if (a.slot >= slots) return error.BadGraphAction;
            const key = c.words.items;
            const kind: u8 = @intCast(key[0]);
            const en = &c.entries[a.slot];
            if (a.op == .replay and en.exec != null and en.hash == hash and std.mem.eql(u64, en.words, key))
                return c.replay(a.slot, stream, step);
            c.tick += 1;
            // Reserve the host key before CUDA work. Pressure here can use eager without disturbing the held graph.
            var replacement: ?[]u64 = if (en.words.len == key.len) null else c.gpa.?.alloc(u64, key.len) catch return false;
            defer if (replacement) |words| c.gpa.?.free(words);
            const same_key = en.exec != null and en.hash == hash and std.mem.eql(u64, en.words, key);
            if (en.exec != null and !same_key) c.judge(en);
            // captured before the host side moves on: a failed capture leaves the step to run plain
            const nodes = capture(stream, en, step) catch |err| {
                c.broken = true;
                std.log.warn(family ++ ": decode graph capture failed ({t}): step graphs off, steps run without them", .{err});
                return false;
            };
            if (replacement) |words| {
                c.gpa.?.free(en.words);
                en.words = words;
                replacement = null;
            }
            @memcpy(en.words, key);
            en.hash = hash;
            en.used = c.tick;
            en.nodes = nodes;
            en.kind = kind;
            en.replays = 0;
            c.captures += 1;
            c.kind_captures[kind] += 1;
            if (c.captures <= 64 or c.captures % 64 == 0)
                std.log.info(family ++ ": decode graph {t} captured: {d} nodes; {d} captures, {d} replays so far; {t}: {d} captures, {d} replays, on sighting {d}", .{ @as(Kind, @fromBackingInt(@intCast(kind))), nodes, c.captures, c.replays, @as(Kind, @fromBackingInt(@intCast(kind))), c.kind_captures[kind], c.kind_replays[kind], c.need[kind] });
            try step.prepare();
            try en.exec.?.launchOn(stream);
            c.last_slot = a.slot;
            return true;
        }

        fn replay(c: *Self, slot: u32, stream: Stream, step: anytype) !bool {
            const en = &c.entries[slot];
            c.tick += 1;
            en.used = c.tick;
            en.replays +|= 1;
            try step.prepare();
            try en.exec.?.launchOn(stream);
            c.last_slot = slot;
            c.replays += 1;
            c.kind_replays[en.kind] += 1;
            return true;
        }

        /// Whether `hash` has now been seen `need` times (forgotten then); else its sighting counted.
        pub fn sighted(c: *Self, hash: u64, need: u8) bool {
            for (&c.seen) |*h| if (h.hash == hash and h.count > 0) {
                h.count +|= 1;
                if (h.count < need) return false;
                h.* = .{};
                return true;
            };
            c.seen[c.seen_at] = .{ .hash = hash, .count = 1 };
            c.seen_at = (c.seen_at + 1) % seen_n;
            return need <= 1;
        }

        fn victim(c: *Self) *Entry {
            var best = &c.entries[0];
            for (&c.entries) |*en| {
                if (en.exec == null) return en;
                if (en.used < best.used) best = en;
            }
            return best;
        }

        /// The step's body captured into `en`: its exec updated in place when topology allows, else anew.
        fn capture(stream: Stream, en: *Entry, step: anytype) !usize {
            try graph.beginCapture(stream, .thread_local);
            step.body() catch |err| {
                if (graph.endCapture(stream)) |g| {
                    var discarded = g;
                    discarded.deinit();
                } else |_| {}
                return err;
            };
            var g = try graph.endCapture(stream);
            defer g.deinit();
            const nodes = try g.nodeCount();
            // the old entry's key goes first: on any failure below it names no graph
            en.hash = 0;
            if (en.exec) |x| {
                if ((x.update(g) catch .@"error") == .success) {
                    try x.upload(stream);
                    return nodes;
                }
                var old = x;
                old.deinit();
                en.exec = null;
            }
            var x = try g.instantiate();
            errdefer x.deinit();
            try x.upload(stream);
            en.exec = x;
            return nodes;
        }
    };
}

const TestKind = enum(u64) { one = 1, two = 2 };

test "step graph cache: a key runs plain until its sighting, sightings and need per kind, both kept across a clear" {
    const t = std.testing;
    var c: Cache(TestKind, "test") = .{};
    defer c.clear();
    try c.begin(t.allocator, .two);
    try c.word(42);
    try c.fields(.{ .a = @as(u64, 1), .b = .{ .c = @as(usize, 2) } });
    try t.expectEqualSlices(u64, &.{ 2, 42, 1, 2 }, c.words.items);
    const hash = std.hash.Wyhash.hash(0, std.mem.sliceAsBytes(c.words.items));
    try t.expect(!c.sighted(hash, 2));
    try t.expect(c.sighted(hash, 2));
    try t.expect(!c.sighted(hash, 2)); // forgotten once due: counted afresh
    c.judge(&.{ .kind = 2, .replays = 0 });
    try t.expectEqual(@as(u8, 3), c.need[2]);
    try t.expectEqual(least_need, c.need[1]);
    c.broken = true;
    c.captures = 3;
    c.clear();
    try t.expect(c.broken and c.need[2] == 3 and c.captures == 3 and c.words.items.len == 0);
    try c.begin(t.allocator, .one);
    const Never = struct {
        fn prepare(_: @This()) !void {
            return error.TestUnexpectedResult;
        }
        fn body(_: @This()) !void {
            return error.TestUnexpectedResult;
        }
    };
    try t.expect(!try c.run(.{ .d = undefined, .handle = null }, Never{}));
}

test "step graph cache: capture fallback, resident replay and shape changes" {
    const t = std.testing;
    const abi = @import("abi.zig");
    const Driver = @import("driver.zig").Driver;
    const Fake = struct {
        var begins: usize = 0;
        var ends: usize = 0;
        var destroys: usize = 0;
        var updates: usize = 0;
        var uploads: usize = 0;
        var launches: usize = 0;
        var last_launch: abi.GraphExec = null;
        var capturing: bool = false;
        fn begin(_: abi.Stream, _: abi.CaptureMode) callconv(.c) abi.Result {
            begins += 1;
            capturing = true;
            return abi.success;
        }
        fn end(_: abi.Stream, out: *abi.Graph) callconv(.c) abi.Result {
            ends += 1;
            capturing = false;
            out.* = @ptrFromInt(0x100);
            return abi.success;
        }
        fn isCap(_: abi.Stream, out: *abi.CaptureStatus) callconv(.c) abi.Result {
            out.* = if (capturing) .active else .none;
            return abi.success;
        }
        fn destroy(_: abi.Graph) callconv(.c) abi.Result {
            destroys += 1;
            return abi.success;
        }
        fn getNodes(_: abi.Graph, _: ?[*]abi.GraphNode, n: *usize) callconv(.c) abi.Result {
            n.* = 4;
            return abi.success;
        }
        fn execUpdate(_: abi.GraphExec, _: abi.Graph, info: *abi.ExecUpdateResultInfo) callconv(.c) abi.Result {
            updates += 1;
            info.result = .success;
            return abi.success;
        }
        fn execNew(out: *abi.GraphExec, _: abi.Graph, _: u64) callconv(.c) abi.Result {
            out.* = @ptrFromInt(0x400);
            return abi.success;
        }
        fn execUpload(_: abi.GraphExec, _: abi.Stream) callconv(.c) abi.Result {
            uploads += 1;
            return abi.success;
        }
        fn execLaunch(exec: abi.GraphExec, _: abi.Stream) callconv(.c) abi.Result {
            launches += 1;
            last_launch = exec;
            return abi.success;
        }
        fn execDestroy(_: abi.GraphExec) callconv(.c) abi.Result {
            return abi.success;
        }
    };
    var d: Driver = .{ .lib = undefined, .api = undefined };
    d.api.cuStreamBeginCapture_v2 = Fake.begin;
    d.api.cuStreamEndCapture = Fake.end;
    d.api.cuStreamIsCapturing = Fake.isCap;
    d.api.cuGraphDestroy = Fake.destroy;
    d.api.cuGraphGetNodes = Fake.getNodes;
    d.api.cuGraphExecUpdate_v2 = Fake.execUpdate;
    d.api.cuGraphInstantiateWithFlags = Fake.execNew;
    d.api.cuGraphUpload = Fake.execUpload;
    d.api.cuGraphLaunch = Fake.execLaunch;
    d.api.cuGraphExecDestroy = Fake.execDestroy;
    const s: Stream = .{ .d = &d, .handle = @ptrFromInt(0x200) };

    // 1. Mid-capture body error calls endCapture, discards graph, marks broken, and lets later steps run plain.
    Fake.begins = 0;
    Fake.ends = 0;
    Fake.destroys = 0;
    Fake.capturing = false;
    var c1: Cache(TestKind, "test") = .{};
    defer c1.clear();
    const FailStep = struct {
        pub fn prepare(_: @This()) !void {}
        pub fn body(_: @This()) !void {
            return error.SimulatedBodyFailure;
        }
    };
    try c1.begin(t.allocator, .one);
    try c1.word(7);
    try t.expect(!try c1.run(s, FailStep{})); // sighting 1: plain
    try t.expectEqual(@as(usize, 0), Fake.begins);
    try t.expect(!try c1.run(s, FailStep{})); // sighting 2: capture attempted, body fails -> returns false
    try t.expect(c1.broken);
    try t.expect(!Fake.capturing);
    try t.expectEqual(@as(usize, 1), Fake.begins);
    try t.expectEqual(@as(usize, 1), Fake.ends);
    try t.expectEqual(@as(usize, 1), Fake.destroys);
    try t.expect(!try c1.run(s, FailStep{})); // subsequent step stays plain, no recapture
    try t.expectEqual(@as(usize, 1), Fake.begins);

    // 2. Same-key update does not judge/inflate need; replacing with a different key judges once.
    Fake.begins = 0;
    Fake.ends = 0;
    Fake.updates = 0;
    Fake.uploads = 0;
    Fake.launches = 0;
    var c2: Cache(TestKind, "test") = .{};
    defer c2.clear();
    const OkStep = struct {
        pub fn prepare(_: @This()) !void {}
        pub fn body(_: @This()) !void {}
    };
    try c2.begin(t.allocator, .one);
    try c2.word(11);
    const k1 = try t.allocator.dupe(u64, c2.words.items);
    defer t.allocator.free(k1);
    const h1 = std.hash.Wyhash.hash(0, std.mem.sliceAsBytes(k1));
    c2.entries[0] = .{ .exec = .{ .d = &d, .handle = @ptrFromInt(0x300) }, .words = try t.allocator.dupe(u64, k1), .hash = h1, .kind = 1, .replays = 0 };
    try t.expect(try c2.apply(.{ .op = .update, .slot = 0 }, s, OkStep{}));
    try t.expectEqual(least_need, c2.need[1]); // same-key update must not inflate need
    try c2.begin(t.allocator, .one);
    try c2.word(22);
    try t.expect(try c2.apply(.{ .op = .capture, .slot = 0 }, s, OkStep{}));
    try t.expectEqual(least_need + 1, c2.need[1]); // distinct-key eviction judges exactly once

    const captures = Fake.begins;
    const launches = Fake.launches;
    try c2.begin(t.allocator, .one);
    try c2.word(33);
    try c2.word(44);
    {
        var failing = t.FailingAllocator.init(t.allocator, .{ .fail_index = 0 });
        c2.gpa = failing.allocator();
        defer c2.gpa = t.allocator;
        try t.expect(!try c2.apply(.{ .op = .capture, .slot = 0 }, s, OkStep{}));
    }
    try t.expectEqual(captures, Fake.begins);
    try t.expectEqual(launches, Fake.launches);
    try t.expectEqualSlices(u64, &.{ 1, 22 }, c2.entries[0].words);
    try t.expectEqual(least_need + 1, c2.need[1]);
    try c2.begin(t.allocator, .one);
    try c2.word(22);
    try t.expect(try c2.run(s, OkStep{}));
    try t.expectEqual(captures, Fake.begins);
    try t.expectEqual(launches + 1, Fake.launches);
    try t.expectEqual(@as(?u32, 0), c2.last_slot);

    // 3. A same-length different key misses the last slot. Both keys then replay their own execs.
    try c2.begin(t.allocator, .two);
    try c2.word(22);
    try t.expect(!try c2.run(s, OkStep{}));
    try t.expectEqual(launches + 1, Fake.launches);
    try t.expect(try c2.run(s, OkStep{}));
    try t.expectEqual(@as(?u32, 1), c2.last_slot);
    try t.expect(try c2.run(s, OkStep{}));
    try t.expectEqual(c2.entries[1].exec.?.handle, Fake.last_launch);
    try c2.begin(t.allocator, .one);
    try c2.word(22);
    try t.expect(try c2.run(s, OkStep{}));
    try t.expectEqual(c2.entries[0].exec.?.handle, Fake.last_launch);
    try t.expectEqual(@as(?u32, 0), c2.last_slot);
    try t.expectEqual(captures + 1, Fake.begins);
    try t.expectEqual(launches + 4, Fake.launches);
    try t.expectEqual(@as(u64, 2), c2.kind_replays[1]);
    try t.expectEqual(@as(u64, 1), c2.kind_replays[2]);

    c2.clear();
    try t.expectEqual(@as(?u32, null), c2.last_slot);
    try c2.begin(t.allocator, .one);
    try c2.word(22);
    try t.expect(!try c2.run(s, OkStep{}));
    try t.expectEqual(launches + 4, Fake.launches);
}

test "step graph cache: fields reserves exact nested capacity in one allocation and stays atomic on OOM" {
    const t = std.testing;
    const Nested = struct {
        a: u64,
        b: u64,
        c: u64,
        d: u64,
        inner: struct {
            e: usize,
            f: u32,
            g: u64,
            h: u64,
            deep: struct {
                i: u16,
                j: u64,
                k: u32,
                l: u64,
            },
        },
        tail: struct {
            m: u8,
            n: u16,
            o: u32,
            p: u64,
            q: u64,
            r: u64,
            s: u64,
            z: u64,
        },
    };
    const sample: Nested = .{
        .a = 10,
        .b = 20,
        .c = 30,
        .d = 40,
        .inner = .{
            .e = 50,
            .f = 60,
            .g = 70,
            .h = 80,
            .deep = .{ .i = 90, .j = 100, .k = 110, .l = 120 },
        },
        .tail = .{ .m = 130, .n = 140, .o = 150, .p = 160, .q = 170, .r = 180, .s = 190, .z = 200 },
    };

    var c_opt: Cache(TestKind, "test") = .{};
    defer c_opt.clear();
    try c_opt.begin(t.allocator, .two);
    // Fill initial ArrayList capacity completely so the next fields() call must grow regardless of platform slab size.
    const pad_count = c_opt.words.capacity - c_opt.words.items.len;
    for (0..pad_count) |_| try c_opt.word(99);
    const before_len = c_opt.words.items.len;

    var c_ref: Cache(TestKind, "test") = .{};
    defer c_ref.clear();
    try c_ref.begin(t.allocator, .two);
    for (0..pad_count) |_| try c_ref.word(99);
    for ([_]u64{ 10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 110, 120, 130, 140, 150, 160, 170, 180, 190, 200 }) |w| {
        try c_ref.word(w);
    }

    {
        var failing = t.FailingAllocator.init(t.allocator, .{ .fail_index = 0, .resize_fail_index = 0 });
        c_opt.gpa = failing.allocator();
        defer c_opt.gpa = t.allocator;
        try t.expectError(error.OutOfMemory, c_opt.fields(sample));
        try t.expectEqual(before_len, c_opt.words.items.len);
        try t.expectEqual(@as(u64, @backingInt(TestKind.two)), c_opt.words.items[0]);
    }
    {
        // Only a single growth allocation is allowed for all 20 nested fields (exceeds single incremental step).
        var one_alloc = t.FailingAllocator.init(t.allocator, .{ .fail_index = 1, .resize_fail_index = 0 });
        c_opt.gpa = one_alloc.allocator();
        defer c_opt.gpa = t.allocator;
        try c_opt.fields(sample);
        try t.expectEqual(@as(usize, 1), one_alloc.alloc_index);
    }
    try t.expectEqualSlices(u64, c_ref.words.items, c_opt.words.items);
}
