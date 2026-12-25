//! A chain-only family for the tests: a lane's cache is every token it was fed, and each draw depends on them all.
const std = @import("std");
const lanes = @import("lanes");
const universal = @import("root.zig");

const be = lanes.backend;
const Stream = lanes.Stream;
const Held = lanes.stream.Held;
const Row = lanes.logprob.Row;
const gpa = std.testing.allocator;

pub const Trees = universal.Trees(lanes);
pub const vocab = 12;
const spare_lanes = 3;
const spare_rows = 18; // the most rows of a forward with a spare lane in it

/// The draw after `fed` at `position` by a production rule (`wide`: the FP64 host one), among `mask`'s tokens.
pub fn draw(fed: []const u32, s: ?lanes.Sampling, position: u64, wide: bool, mask: []const u32) !u32 {
    var hash: u64 = 0x9e37_79b9_7f4a_7c15;
    for (fed) |token| hash = (hash ^ token) *% 0x0000_0100_0000_01b3 +% 0x2545_f491_4f6c_dd1d;
    var logits: [vocab]f32 = undefined;
    var values: [vocab]f64 = undefined;
    var narrow: [vocab]u32 = undefined;
    var ids: [vocab]u64 = undefined;
    var n: usize = 0;
    for (0..vocab) |id| {
        if (mask.len > 0 and mask[0] >> @intCast(id) & 1 == 0) continue;
        const bits = (hash ^ (hash >> 29)) *% (2 * @as(u64, id) + 1);
        logits[n] = @as(f32, @floatFromInt(bits >> 52)) / 512.0;
        values[n] = logits[n];
        narrow[n] = @intCast(id);
        ids[n] = id;
        n += 1;
    }
    if (s) |rule| if (wide) return @intCast(try lanes.sampling.choose(gpa, values[0..n], ids[0..n], position, rule));
    return lanes.gpu_rule.sample(gpa, logits[0..n], s, @intCast(position), narrow[0..n]);
}

/// The logprob row of a draw after `fed`, a function of the whole cache as the draw is.
pub fn rowAfter(fed: []const u32, token: u32) Row {
    var sum: u32 = 0;
    for (fed, 1..) |x, i| sum += x * @as(u32, @intCast(i));
    return .{ .token = token, .logprob = -@as(f32, @floatFromInt(sum)) / 64.0 };
}

pub const Toy = struct {
    pub const Lane = struct { stream: *Stream, fed: std.ArrayList(u32) = .empty, base: usize = 0, held: ?Held = null };

    trees: Trees,
    cache: std.ArrayList(*Lane) = .empty,
    drawn: std.ArrayList(u32) = .empty,
    spare: [spare_lanes]Stream = undefined,
    busy: [spare_lanes]bool = @splat(false),
    wide: bool = false,
    forwards: u64 = 0,
    fail_at: u64 = 0, // this forward fails, as a lost GPU does
    unstable: bool = false, // a fault: a row's draw moves with its window's width

    pub fn init(trees_gpa: std.mem.Allocator) Toy {
        return .{ .trees = .init(trees_gpa) };
    }

    pub fn deinit(t: *Toy) void {
        while (t.cache.items.len > 0) t.drop(t.cache.items[0].stream);
        t.cache.deinit(gpa);
        t.drawn.deinit(gpa);
        t.trees.deinit();
    }

    const chain_table: be.Backend.VTable = .{ .prefill = prefill, .first = first, .queue = queue, .read = read, .verify = verify, .keep = keep, .draft = draft, .tree = heldTree, .features = features, .release = release };
    /// What the toy gives for trees: on the stream's own lane, and with spare lanes beside it.
    pub const own_lane: Trees.More = .{ .undo = undo };
    pub const more_lanes: Trees.More = .{ .undo = undo, .rows = spare_rows, .again = true, .spare = .{ .fork = fork, .adopt = adopt, .free = free } };
    const lone_table = Trees.attach(Toy, "trees", chain_table, own_lane);
    const shared_table = Trees.attach(Toy, "trees", chain_table, .{ .undo = undo, .rows = 64, .again = true });
    const spare_table = Trees.attach(Toy, "trees", chain_table, more_lanes);

    /// `bare` has no trees; the others take them alone, in shared rounds too, and with spare lanes besides.
    pub const Kind = enum { bare, lone, shared, spare };

    pub fn backend(t: *Toy, kind: Kind) be.Backend {
        return .{ .ptr = t, .vtable = switch (kind) {
            .bare => &chain_table,
            .lone => &lone_table,
            .shared => &shared_table,
            .spare => &spare_table,
        } };
    }

    fn self(ptr: *anyopaque) *Toy {
        return @ptrCast(@alignCast(ptr));
    }

    pub fn lane(t: *Toy, s: *const Stream) *Lane {
        for (t.cache.items) |l| if (l.stream == s) return l;
        unreachable;
    }

    fn drop(t: *Toy, s: *const Stream) void {
        for (t.cache.items, 0..) |l, i| if (l.stream == s) {
            clearHeld(l);
            l.fed.deinit(gpa);
            gpa.destroy(t.cache.swapRemove(i));
            return;
        };
    }

    fn clearHeld(l: *Lane) void {
        const h = l.held orelse return;
        gpa.free(h.tokens.?);
        gpa.free(h.parents.?);
        l.held = null;
    }

    fn add(t: *Toy, s: *Stream, fed: []const u32) !void {
        const l = try gpa.create(Lane);
        errdefer gpa.destroy(l);
        l.* = .{ .stream = s };
        try l.fed.appendSlice(gpa, fed);
        errdefer l.fed.deinit(gpa);
        try t.cache.append(gpa, l);
    }

    fn prefill(ptr: *anyopaque, s: *Stream) anyerror!void {
        return self(ptr).add(s, s.prompt());
    }

    fn put(t: *Toy, l: *const Lane, s: *const Stream, position: u64) !u64 {
        if (position != l.fed.items.len) return error.PositionMismatch;
        try t.drawn.append(gpa, try draw(l.fed.items, s.sampling, position, t.wide, &.{}));
        return t.drawn.items.len - 1;
    }

    fn first(ptr: *anyopaque, s: *Stream, position: u64) anyerror!u64 {
        const t = self(ptr);
        return t.put(t.lane(s), s, position);
    }

    fn value(t: *const Toy, feed: be.Feed) u32 {
        return switch (feed) {
            .handle => |h| t.drawn.items[h],
            .value => |v| v,
        };
    }

    fn queue(ptr: *anyopaque, s: *Stream, feed: be.Feed, position: u64) anyerror!u64 {
        const t = self(ptr);
        const l = t.lane(s);
        l.base = l.fed.items.len;
        try l.fed.append(gpa, t.value(feed));
        return t.put(l, s, position);
    }

    fn read(ptr: *anyopaque, handle: u64) anyerror!u32 {
        return self(ptr).drawn.items[handle];
    }

    fn verify(ptr: *anyopaque, windows: []const be.Window, out: []be.Verified) anyerror!void {
        const t = self(ptr);
        t.forwards += 1;
        if (t.fail_at == t.forwards) return error.GpuFailed;
        var total: usize = 0;
        for (windows) |w| total += w.rows();
        for (windows, out) |w, o| {
            if (w.parents != null or w.held != 0) return error.ChainsOnly;
            for (&t.spare) |*x| if (x == w.stream and total > spare_rows) return error.ForwardTooWide;
            const l = t.lane(w.stream);
            l.base = l.fed.items.len;
            const words = w.masks.len / w.rows();
            for (0..w.rows()) |r| {
                try l.fed.append(gpa, if (r == 0) w.pending else w.tokens[r - 1]);
                if (w.positions[r] != l.fed.items.len) return error.PositionMismatch;
                const pick = try draw(l.fed.items, w.stream.sampling, w.positions[r], t.wide, w.masks[r * words ..][0..words]);
                o.sampled[r] = if (t.unstable) (pick + @as(u32, @intCast(w.rows()))) % vocab else pick;
                if (o.rows.len > 0) o.rows[r] = rowAfter(l.fed.items, pick);
            }
            @memcpy(o.drafts, w.tokens);
        }
    }

    fn keep(ptr: *anyopaque, windows: []const be.Window, paths: []const []const u32) anyerror!void {
        for (windows, paths) |w, path| {
            const l = self(ptr).lane(w.stream);
            if (path.len == 0 or path.len > w.rows()) return error.EmptyPath;
            for (path, 0..) |row, i| if (row != i) return error.ChainsOnly;
            if (l.fed.items.len != l.base + w.rows()) return error.StaleWindow;
            l.fed.shrinkRetainingCapacity(l.base + path.len);
        }
    }

    fn undo(ptr: *anyopaque, w: be.Window) anyerror!void {
        const l = self(ptr).lane(w.stream);
        if (l.fed.items.len != l.base + w.rows()) return error.StaleWindow;
        l.fed.shrinkRetainingCapacity(l.base);
    }

    fn fork(ptr: *anyopaque, s: *Stream) anyerror!?*Stream {
        const t = self(ptr);
        for (&t.spare, &t.busy) |*x, *busy| if (!busy.*) {
            x.* = s.*;
            try t.add(x, t.lane(s).fed.items);
            busy.* = true;
            return x;
        };
        return null;
    }

    fn adopt(ptr: *anyopaque, s: *Stream, from: *Stream) anyerror!void {
        const mine = self(ptr).lane(s);
        const other = self(ptr).lane(from);
        std.mem.swap(std.ArrayList(u32), &mine.fed, &other.fed);
        std.mem.swap(usize, &mine.base, &other.base);
    }

    fn free(ptr: *anyopaque, s: *Stream) void {
        const t = self(ptr);
        for (&t.spare, &t.busy) |*x, *busy| if (x == s) {
            t.drop(x);
            busy.* = false;
        };
    }

    fn release(ptr: *anyopaque, s: *Stream) void {
        self(ptr).drop(s);
    }

    /// The rows stay in their lane: `buffer` is the first one's index there.
    fn features(ptr: *anyopaque, s: *Stream, _: []const u32, start: u64, count: u32) anyerror!be.Features {
        if (start + count > self(ptr).lane(s).fed.items.len) return error.NoFeatures;
        return .{ .buffer = start, .rows = count, .row_bytes = 4, .space = .host, .dtype = .u32 };
    }

    pub fn heldTree(ptr: *anyopaque, s: *Stream, into: std.mem.Allocator) anyerror!?Held {
        const h = self(ptr).lane(s).held orelse return null;
        return .{ .count = h.count, .tokens = try into.dupe(u32, h.tokens.?), .parents = try into.dupe(i32, h.parents.?) };
    }

    fn draft(ptr: *anyopaque, asked: []const be.DraftRequest) anyerror!void {
        const t = self(ptr);
        for (asked) |r| {
            const l = t.lane(r.stream);
            clearHeld(l);
            if (r.depth == 0) continue;
            if (r.rows) |rows| for (rows, 0..) |row, i| if (row != i) return error.ChainsOnly;
            const kept = if (r.rows) |rows| l.base + rows.len else l.fed.items.len;
            if (r.position != kept + 1) return error.PositionMismatch;
            try t.grow(l, kept, if (r.first) |feed| t.value(feed) else r.follow[r.follow.len - 1]);
        }
    }

    /// Hold a tree from the target's own draws after `kept` rows and `pending`; the right token may come second.
    pub fn grow(t: *Toy, l: *Lane, kept: usize, pending: u32) !void {
        clearHeld(l);
        var fed: std.ArrayList(u32) = .empty;
        defer fed.deinit(gpa);
        try fed.appendSlice(gpa, l.fed.items[0..kept]);
        try fed.append(gpa, pending);
        var tokens: std.ArrayList(u32) = .empty;
        errdefer tokens.deinit(gpa);
        var parents: std.ArrayList(i32) = .empty;
        errdefer parents.deinit(gpa);
        var at: i32 = -1;
        const salt = fed.items.len + @as(usize, @intCast(t.forwards)); // so equal steps do not repeat one shape
        for (0..4) |level| {
            const right = try draw(fed.items, l.stream.sampling, fed.items.len, t.wide, &.{});
            const wrong = (right + 1) % vocab;
            const shape = (salt * 7 + level * 3) % 5;
            if (shape < 2) {
                try tokens.appendSlice(gpa, &.{ wrong, wrong });
                try parents.appendSlice(gpa, &.{ at, @intCast(tokens.items.len - 2) });
            }
            try tokens.append(gpa, right);
            try parents.append(gpa, at);
            const next: i32 = @intCast(tokens.items.len - 1);
            if (shape == 2) {
                try tokens.append(gpa, wrong);
                try parents.append(gpa, at);
            }
            at = next;
            try fed.append(gpa, right);
        }
        const count: u32 = @intCast(tokens.items.len);
        const ids = try tokens.toOwnedSlice(gpa);
        errdefer gpa.free(ids);
        l.held = .{ .count = count, .tokens = ids, .parents = try parents.toOwnedSlice(gpa) };
    }
};
