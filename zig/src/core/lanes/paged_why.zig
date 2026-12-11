//! Paged-cache diagnostics read the chosen lookup afterward; fixed-size history never changes reuse or eviction.
const std = @import("std");
const Identity = struct { at: u32, tokens: u32, gh: u32, gw: u32, hash: u64 };
const Ns = struct { namespace: u64 = 0, frame: u32 = 0, salt: ?u64 = null };

pub const Why = @import("why.zig").Why;
pub const Reason = @import("why.zig").Reason;

const Hash = struct {
    h: std.hash.Wyhash,
    last: ?Identity = null,
    fn init(ns: anytype, n: usize) Hash {
        var h = std.hash.Wyhash.init(0);
        h.update(std.mem.asBytes(&ns.namespace));
        h.update(std.mem.asBytes(&ns.frame));
        h.update(std.mem.asBytes(&@as(u8, @intFromBool(ns.salt != null))));
        if (ns.salt) |salt| h.update(std.mem.asBytes(&salt));
        h.update(std.mem.asBytes(&n));
        return .{ .h = h };
    }
    fn image(h: *Hash, value: anytype) void {
        const i: Identity = .{ .at = value.at, .tokens = value.tokens, .gh = value.gh, .gw = value.gw, .hash = value.hash };
        if (h.last) |last| if (std.meta.eql(last, i)) return;
        h.h.update(std.mem.asBytes(&[_]u64{ i.at, i.tokens, i.gh, i.gw, i.hash }));
        h.last = i;
    }
};
fn digest(k: anytype, n: usize) u64 {
    var h = Hash.init(k.ns, n);
    h.h.update(std.mem.sliceAsBytes(k.tokens[0..n]));
    for (k.images) |i| if (i.at < n) h.image(i);
    return h.h.final();
}
fn Key(comptime Q: type) type {
    return struct { tokens: []const u32, images: @FieldType(Q, "images"), ns: Ns };
}
pub fn query(q: anytype) Key(@TypeOf(q)) {
    return .{ .tokens = q.key, .images = q.images, .ns = .{ .namespace = q.namespace, .frame = q.frame, .salt = q.salt } };
}
pub const Gone = struct {
    pub const Rec = struct { key: u64 = 0, n: u32 = 0, at: u32 = 0, reason: Reason = .cold };
    recs: [64]Rec = @splat(.{}),
    next: u8 = 0,
    pub fn note(g: *Gone, key: u64, n: usize, at: u32, reason: Reason) void {
        if (n == 0 or at == 0) return;
        for (&g.recs) |*r| if (r.key == key and r.n == n and r.at == at) {
            r.reason = reason;
            return;
        };
        g.recs[g.next] = .{ .key = key, .n = @intCast(n), .at = at, .reason = reason };
        g.next = @intCast((@as(usize, g.next) + 1) % g.recs.len);
    }
    pub fn match(g: *const Gone, k: anytype, from: u32) ?Rec {
        var best: ?Rec = null;
        for (g.recs) |r| {
            if (r.n == 0 or r.n > k.tokens.len or r.at <= from or (best != null and r.at <= best.?.at)) continue;
            if (digest(k, r.n) == r.key) best = r;
        }
        return best;
    }
};

fn words(h: *Hash, n: anytype, end: usize) void {
    const lo = if (n.parent) |parent| blk: {
        words(h, parent, parent.end);
        break :blk parent.end;
    } else 0;
    const count = @min(n.tokens.len, end -| lo);
    h.h.update(std.mem.sliceAsBytes(n.tokens[0..count]));
}
fn images(h: *Hash, n: anytype, end: usize) void {
    if (n.parent) |parent| images(h, parent, end);
    for (n.images) |i| if (i.at < end) h.image(i);
}
pub fn removed(t: anytype, f: anytype, reason: Reason) void {
    const end = @as(usize, f.at()) + t.ahead;
    const tail = f.entry().tail;
    var h = Hash.init(if (tail) |tl| tl.ns else f.node.ns, end);
    words(&h, f.node, if (tail != null) f.node.end else end);
    if (tail) |tl| h.h.update(std.mem.sliceAsBytes(tl.key));
    images(&h, f.node, end);
    if (tail) |tl| for (tl.images) |i| if (i.at < end) h.image(i);
    t.gone.note(h.h.final(), end, f.at(), reason);
}
pub fn pruned(t: anytype, n: anytype) void {
    const end = @as(usize, n.end) + t.ahead;
    var h = Hash.init(n.ns, end);
    words(&h, n, end);
    images(&h, n, end);
    t.gone.note(h.h.final(), end, n.end, t.removal_reason);
}
pub fn refused(s: anytype, q: anytype, at: u32) void {
    const n = @as(usize, at) + s.rules.lookahead;
    if (at > 0 and n <= q.key.len) s.tree.gone.note(digest(query(q), n), n, at, .not_kept);
}

fn prefix(n: anytype, tokens: []const u32) usize {
    const lo: usize = if (n.parent) |p| blk: {
        const got = prefix(p, tokens);
        if (got < p.end) return got;
        break :blk p.end;
    } else 0;
    if (lo >= tokens.len) return tokens.len;
    const len = @min(tokens.len - lo, n.tokens.len);
    return lo + (std.mem.indexOfDiff(u32, tokens[lo..][0..len], n.tokens[0..len]) orelse len);
}
fn hasImage(n: anytype, image: anytype) bool {
    for (n.images) |i| if (std.meta.eql(i, image)) return true;
    return if (n.parent) |p| hasImage(p, image) else false;
}
fn imagesMatch(n: anytype, extra: anytype, wanted: anytype, end: usize) bool {
    for (wanted) |i| if (i.at < end and !hasImage(n, i)) {
        var found = false;
        for (extra) |j| if (std.meta.eql(i, j)) {
            found = true;
            break;
        };
        if (!found) return false;
    };
    for (n.images) |i| if (i.at < end) {
        var found = false;
        for (wanted) |j| if (std.meta.eql(i, j)) {
            found = true;
            break;
        };
        if (!found) return false;
    };
    for (extra) |i| if (i.at < end) {
        var found = false;
        for (wanted) |j| if (std.meta.eql(i, j)) {
            found = true;
            break;
        };
        if (!found) return false;
    };
    return if (n.parent) |p| imagesMatch(p, &.{}, wanted, @min(end, p.end)) else true;
}
fn Scan(comptime Store: type, comptime Query: type) type {
    return struct {
        s: *const Store,
        q: Query,
        why: Why,
        identity: bool = false,
        fn candidate(x: *@This(), ns: anytype, shared: usize, at: u32, last_len: usize, n: anytype, extra: anytype) void {
            if (ns.salt != x.q.salt or shared < x.why.shared) return;
            const same = ns.namespace == x.q.namespace and ns.frame == x.q.frame and imagesMatch(n, extra, x.q.images, shared);
            if (shared == x.why.shared and (!same or x.identity)) return;
            x.identity = same;
            var rules = x.s.rules;
            if (x.s.tails) rules.page = 1;
            x.why.shared = @intCast(shared);
            x.why.reason = if (ns.namespace != x.q.namespace) .rows_changed else if (ns.frame != x.q.frame) .frame_changed else if (!same) .image_changed else if (shared == x.q.key.len and at >= x.q.key.len) .ends_inside else if (at > x.why.resumed and at <= shared and !Store.WhySchedule.usable(rules, x.q, at)) .off_grid else if (shared < @min(last_len, x.q.key.len)) .prompt_changed else .between_marks;
        }
        fn visit(x: *@This(), n: anytype) void {
            if (n.parent != null) x.candidate(n.ns, prefix(n, x.q.key), n.end, n.end + x.s.tree.ahead, n, &.{});
            if (n.entry) |e| {
                const shared = std.mem.indexOfDiff(u32, e.last, x.q.key) orelse @min(e.last.len, x.q.key.len);
                x.candidate(n.ns, shared, n.end, e.last.len, n, &.{});
            }
            for (n.tails.items) |e| {
                const shared = std.mem.indexOfDiff(u32, e.last, x.q.key) orelse @min(e.last.len, x.q.key.len);
                x.candidate(e.tail.?.ns, shared, n.end + e.tail.?.r, e.last.len, n, e.tail.?.images);
            }
            for (n.kids.items) |kid| x.visit(kid);
        }
    };
}
pub fn diagnose(s: anytype, q: anytype, from: u32) Why {
    const Store = @typeInfo(@TypeOf(s)).pointer.child;
    if (!s.on() or !Store.WhySchedule.keyed(q)) return .{};
    var scan: Scan(@typeInfo(@TypeOf(s)).pointer.child, @TypeOf(q)) = .{ .s = s, .q = q, .why = .{ .reason = .cold, .shared = from, .resumed = from } };
    scan.visit(s.tree.root);
    if (s.tree.gone.match(query(q), from)) |gone| {
        if (gone.at >= scan.why.shared) {
            scan.why.shared = @max(scan.why.shared, gone.at);
            scan.why.reason = gone.reason;
        }
    }
    if (from > 0 and scan.why.shared -| from < @import("why.zig").SLACK) scan.why.reason = .none;
    if (from == 0 and scan.why.shared == 0 and (q.key.len < s.rules.min_prompt or q.key.len <= s.rules.lookahead)) scan.why.reason = .too_short;
    return scan.why;
}
