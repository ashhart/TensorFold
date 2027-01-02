//! A rollout tree as one line of JSON: all that another process needs to go on with it and end at the same digest.
const std = @import("std");
const tree = @import("tree.zig");
const rc = @import("receipt.zig");
const Allocator = std.mem.Allocator;
const Tree = tree.Tree;
const Sha256 = std.crypto.hash.sha2.Sha256;

/// Before the digest of all the text so far, which ends it.
const seal = ",\"sha256\":\"";
const tail = seal.len + 64 + 2;

const digests = [_][]const u8{ "model", "contract", "settings" };
/// The sampling's numbers of 64 bits, in hex: a float is saved as the bits it is, for a decimal may round.
const words = [_][]const u8{ "seed", "temperature", "top_p", "min_p" };

/// The text of `t`, the caller's. A branch in flight is saved as waiting: run again, it draws the same tokens.
pub fn save(t: *const Tree, gpa: Allocator) error{OutOfMemory}![]u8 {
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(gpa);
    const s = t.spec;
    try out.appendSlice(gpa, "{\"rollout_tree\":1");
    for (digests, [_]rc.Digest{ s.model, s.contract, s.settings }) |name, d| {
        try out.print(gpa, ",\"{s}\":\"{s}\"", .{ name, hex(d) });
    }
    try out.print(gpa, ",\"max_new\":{d},\"sampling\":", .{s.max_new});
    if (s.sampling) |x| {
        try out.print(gpa, "{{\"top_k\":{d}", .{x.top_k});
        for (words, [_]u64{ x.seed, bits(x.temperature), bits(x.top_p), bits(x.min_p) }) |name, v| {
            try out.print(gpa, ",\"{s}\":\"{x:0>16}\"", .{ name, v });
        }
        try out.appendSlice(gpa, "}");
    } else try out.appendSlice(gpa, "null");
    for (t.nodes.items, 0..) |*n, id| {
        if (id == tree.trunk) try out.appendSlice(gpa, ",\"trunk\":") else {
            const finish = if (n.state == .done or n.state == .pruned) @tagName(n.ended.finish) else "none";
            const text = "{s}{{\"parent\":{d},\"index\":{d},\"finish\":\"{s}\",\"drawn\":";
            try out.print(gpa, text, .{ if (id == 1) "" else ",", n.parent, n.index, finish });
            try list(&out, gpa, n.drawn);
            try out.appendSlice(gpa, ",\"given\":");
        }
        try list(&out, gpa, n.given);
        try out.print(gpa, ",\"closed\":{}", .{n.cut});
        try out.appendSlice(gpa, if (id == tree.trunk) ",\"branches\":[" else "}");
    }
    try out.print(gpa, "],\"receipts\":\"{s}\"", .{hex(try t.soFar(gpa))});
    var digest: rc.Digest = undefined;
    Sha256.hash(out.items, &digest, .{});
    try out.print(gpa, seal ++ "{s}\"}}", .{hex(digest)});
    return out.toOwnedSlice(gpa);
}

/// The tree that `save` wrote, under this process's own limits; Corrupt if one byte of it or one receipt differs.
pub fn load(gpa: Allocator, text: []const u8, limits: tree.Limits) error{ Corrupt, OutOfMemory }!Tree {
    if (text.len < tail) return error.Corrupt;
    var digest: rc.Digest = undefined;
    Sha256.hash(text[0 .. text.len - tail], &digest, .{});
    var end: Reader = .{ .text = text[text.len - tail ..] };
    try end.take(seal);
    try end.take(&hex(digest));
    try end.take("\"}");
    var r: Reader = .{ .text = text[0 .. text.len - tail] };
    return r.read(gpa, limits) catch |e| switch (e) {
        error.OutOfMemory => return error.OutOfMemory,
        else => return error.Corrupt, // a sealed text that no `save` wrote
    };
}

fn hex(d: rc.Digest) [64]u8 {
    return std.fmt.bytesToHex(d, .lower);
}

fn bits(x: f64) u64 {
    return @bitCast(x);
}

fn list(out: *std.ArrayList(u8), gpa: Allocator, ids: []const u32) error{OutOfMemory}!void {
    for (ids, 0..) |id, i| try out.print(gpa, "{s}{d}", .{ if (i == 0) "[" else ",", id });
    try out.appendSlice(gpa, if (ids.len == 0) "[]" else "]");
}

/// Takes the text apart exactly as `save` put it together.
const Reader = struct {
    text: []const u8,

    const Error = error{Corrupt} || tree.InitError || tree.BranchError;

    fn read(r: *Reader, gpa: Allocator, limits: tree.Limits) Error!Tree {
        var ids: std.ArrayList(u32) = .empty;
        defer ids.deinit(gpa);
        var spec: rc.Spec = .{ .model = undefined, .contract = undefined, .sampling = null, .max_new = undefined };
        try r.take("{\"rollout_tree\":1");
        for (digests, [_]*rc.Digest{ &spec.model, &spec.contract, &spec.settings }) |name, d| {
            try r.field(name);
            d.* = try r.digest();
        }
        try r.field("max_new");
        spec.max_new = try r.number();
        try r.field("sampling");
        if (!r.has("null")) {
            try r.take("{\"top_k\":");
            const top_k = try r.number();
            var v: [words.len]u64 = undefined;
            for (words, &v) |name, *x| {
                try r.field(name);
                x.* = try r.word();
            }
            try r.take("}");
            spec.sampling = .{ .seed = v[0], .top_k = top_k };
            spec.sampling.?.temperature = @bitCast(v[1]);
            spec.sampling.?.top_p = @bitCast(v[2]);
            spec.sampling.?.min_p = @bitCast(v[3]);
        }
        try r.field("trunk");
        try r.numbers(gpa, &ids);
        var t = try Tree.init(gpa, spec, limits, ids.items);
        errdefer t.deinit();
        var closed: std.ArrayList(tree.Id) = .empty;
        defer closed.deinit(gpa);
        if (try r.isClosed()) try closed.append(gpa, tree.trunk);
        try r.field("branches");
        try r.take("[");
        while (r.has(if (t.nodes.items.len == 1) "{" else ",{")) try r.branch(gpa, &t, &ids, &closed);
        for (closed.items) |id| t.prune(id); // last: a closed one's own branches are added above
        try r.take("]");
        try r.field("receipts");
        const receipts = try r.digest();
        if (r.text.len > 0 or !std.mem.eql(u8, &receipts, &try t.soFar(gpa))) return error.Corrupt;
        return t;
    }

    fn branch(r: *Reader, gpa: Allocator, t: *Tree, ids: *std.ArrayList(u32), closed: *std.ArrayList(u32)) Error!void {
        try r.take("\"parent\":");
        const parent = try r.number();
        if (parent >= t.nodes.items.len) return error.Corrupt;
        try r.field("index");
        const index = try r.number();
        try r.field("finish");
        const finish: ?rc.Finish = for ([_]rc.Finish{ .stop, .length, .pruned }) |f| {
            if (r.quoted(@tagName(f))) break f;
        } else null;
        if (finish == null and !r.quoted("none")) return error.Corrupt;
        try r.field("drawn");
        try r.numbers(gpa, ids);
        const drawn = try gpa.dupe(u32, ids.items);
        defer gpa.free(drawn);
        try r.field("given");
        try r.numbers(gpa, ids);
        const id = try t.branch(parent, index, ids.items);
        if (finish) |f| if (f == .pruned) t.prune(id) else try t.recall(id, drawn, f);
        if (try r.isClosed()) try closed.append(gpa, id);
        try r.take("}");
    }

    fn isClosed(r: *Reader) error{Corrupt}!bool {
        try r.field("closed");
        if (r.has("true")) return true;
        try r.take("false");
        return false;
    }

    fn has(r: *Reader, want: []const u8) bool {
        if (!std.mem.startsWith(u8, r.text, want)) return false;
        r.text = r.text[want.len..];
        return true;
    }

    fn take(r: *Reader, want: []const u8) error{Corrupt}!void {
        if (!r.has(want)) return error.Corrupt;
    }

    /// The next field's name, up to its value.
    fn field(r: *Reader, name: []const u8) error{Corrupt}!void {
        try r.take(",");
        if (!r.quoted(name)) return error.Corrupt;
        try r.take(":");
    }

    /// Whether `want` comes next in its quotes.
    fn quoted(r: *Reader, want: []const u8) bool {
        const n = want.len + 2;
        if (r.text.len < n or r.text[0] != '"' or r.text[n - 1] != '"') return false;
        if (!std.mem.eql(u8, r.text[1 .. n - 1], want)) return false;
        r.text = r.text[n..];
        return true;
    }

    fn digest(r: *Reader) error{Corrupt}!rc.Digest {
        var d: rc.Digest = undefined;
        if (r.text.len < 66) return error.Corrupt;
        _ = std.fmt.hexToBytes(&d, r.text[1..65]) catch return error.Corrupt;
        return if (r.quoted(&hex(d))) d else error.Corrupt;
    }

    /// A u64 as 16 lower-case hex digits.
    fn word(r: *Reader) error{Corrupt}!u64 {
        if (r.text.len < 18) return error.Corrupt;
        const v = std.fmt.parseInt(u64, r.text[1..17], 16) catch return error.Corrupt;
        var digits: [16]u8 = undefined;
        return if (r.quoted(std.fmt.bufPrint(&digits, "{x:0>16}", .{v}) catch unreachable)) v else error.Corrupt;
    }

    /// A u32 in decimal, with no zero before it: one tree has one text.
    fn number(r: *Reader) error{Corrupt}!u32 {
        const n = for (r.text, 0..) |c, i| {
            if (c < '0' or c > '9') break i;
        } else r.text.len;
        if (n > 1 and r.text[0] == '0') return error.Corrupt;
        const v = std.fmt.parseInt(u32, r.text[0..n], 10) catch return error.Corrupt;
        r.text = r.text[n..];
        return v;
    }

    fn numbers(r: *Reader, gpa: Allocator, out: *std.ArrayList(u32)) Error!void {
        out.clearRetainingCapacity();
        try r.take("[");
        if (r.has("]")) return;
        while (true) {
            try out.append(gpa, try r.number());
            if (r.has("]")) return;
            try r.take(",");
        }
    }
};
