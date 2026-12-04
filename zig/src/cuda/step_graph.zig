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

        /// Every u64 of a struct of u64s and such structs, in field order.
        pub fn fields(c: *Self, v: anytype) !void {
            inline for (@typeInfo(@TypeOf(v)).@"struct".field_names) |name| switch (@typeInfo(@TypeOf(@field(v, name)))) {
                .@"struct" => try c.fields(@field(v, name)),
                else => try c.word(@as(u64, @field(v, name))),
            };
        }

        /// Runs the keyed step from its graph (replayed or captured on `need[kind]`th sighting); false: plain.
        pub fn run(c: *Self, stream: Stream, step: anytype) !bool {
            return c.apply(c.decide(), stream, step);
        }

        /// Policy for the keyed step: replay hit, capture into victim on `need[kind]`th sighting, else plain.
        pub fn decide(c: *Self) Action {
            if (c.broken) return .{};
            const key = c.words.items;
            const kind: u8 = @intCast(key[0]);
            const hash = std.hash.Wyhash.hash(0, std.mem.sliceAsBytes(key));
            for (&c.entries, 0..) |*en, i| {
                if (en.exec == null or en.hash != hash or !std.mem.eql(u64, en.words, key)) continue;
                return .{ .op = .replay, .slot = @intCast(i) };
            }
            if (!c.sighted(hash, c.need[kind])) return .{};
            const en = c.victim();
            if (en.exec != null) c.judge(en);
            return .{ .op = .capture, .slot = @intCast((@intFromPtr(en) - @intFromPtr(&c.entries[0])) / @sizeOf(Entry)) };
        }

        /// Applies `a` on entry `a.slot`; false runs plain; mismatched key recaptures before replay.
        pub fn apply(c: *Self, a: Action, stream: Stream, step: anytype) !bool {
            if (c.broken or a.op == .eager) return false;
            if (a.slot >= slots) return error.BadGraphAction;
            const key = c.words.items;
            const kind: u8 = @intCast(key[0]);
            const hash = std.hash.Wyhash.hash(0, std.mem.sliceAsBytes(key));
            c.tick += 1;
            const en = &c.entries[a.slot];
            if (a.op == .replay and en.exec != null and en.hash == hash and std.mem.eql(u64, en.words, key)) {
                en.used = c.tick;
                en.replays +|= 1;
                try step.prepare();
                try en.exec.?.launchOn(stream);
                c.replays += 1;
                c.kind_replays[kind] += 1;
                return true;
            }
            if (en.exec != null) c.judge(en);
            // captured before the host side moves on: a failed capture leaves the step to run plain
            const nodes = capture(stream, en, step) catch |err| {
                c.broken = true;
                std.log.err(family ++ ": decode graph capture failed ({t}): step graphs off, steps run without them", .{err});
                return false;
            };
            en.words = try c.gpa.?.realloc(en.words, key.len);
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
    c.clear();
    try t.expect(c.broken and c.need[2] == 3 and c.words.items.len == 0);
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
