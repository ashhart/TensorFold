//! What `tf-flashnext-horizon` compares, apart from any engine: options, replies, how two differ, state digests.
const std = @import("std");
const testing = std.testing;
const Hash = std.crypto.hash.Blake3;

pub const Digest = [Hash.digest_length]u8;

pub const TAIL = 16; // a restored conversation's own tokens after its saved state
pub const LAST = 512; // the long prompt's last call: its rows read keys and values from SSD
pub const SHORT = 32; // tokens below the window where the first state is kept: nothing is on SSD yet

/// What the engine serves: the shortest window, and the tokens a context needs past a prompt and its reply.
pub const Limits = struct { window: usize, past: usize };

pub const Options = struct {
    model: [:0]const u8 = "",
    folder: []const u8 = "",
    context: usize = 16384,
    window: usize = 12288,
    prompt: usize = 0,
    reply: u32 = SHORT,
    ple_on_ssd: bool = false,

    pub fn parse(args: []const [:0]const u8, limits: Limits) !Options {
        var o: Options = .{};
        var i: usize = 1;
        while (i < args.len) : (i += 1) {
            const arg = args[i];
            if (std.mem.eql(u8, arg, "--ple-on-ssd")) {
                o.ple_on_ssd = true;
            } else if (std.mem.startsWith(u8, arg, "--")) {
                i += 1;
                if (i == args.len) return error.MissingValue;
                const n = try std.fmt.parseInt(u32, args[i], 10);
                if (std.mem.eql(u8, arg, "--context")) o.context = n else if (std.mem.eql(u8, arg, "--window")) o.window = n else if (std.mem.eql(u8, arg, "--prompt")) o.prompt = n else if (std.mem.eql(u8, arg, "--tokens")) o.reply = n else return error.UnknownOption;
            } else if (o.model.len == 0) {
                o.model = arg;
            } else if (o.folder.len == 0) {
                o.folder = arg;
            } else return error.UnexpectedArgument;
        }
        if (o.folder.len == 0) return error.ExpectedModelAndFolder;
        if (o.window < limits.window or o.window % 4 != 0) return error.WindowNotServed;
        if (o.context % 4 != 0) return error.ContextNotServed;
        if (o.prompt == 0) o.prompt = o.window + 2 * LAST;
        // The first conversation spills after `SHORT - TAIL` reply rows: some rows before it and some after.
        if (o.reply < SHORT or o.prompt < o.window + 2 * LAST) return error.NothingSpills;
        // The second one ends before its window has to move, or the stopped write would stop it too.
        if (o.prompt - LAST + TAIL + o.reply > 2 * o.window - SHORT) return error.BothWouldSpill;
        if (o.prompt + o.reply + limits.past > o.context) return error.PastTheContext;
        return o;
    }
};

/// One reply: its tokens, and for each the logits it was drawn from and the last layer's attention output there.
pub const Reply = struct {
    logit_bytes: usize, // a row's
    attention_bytes: usize,
    tokens: std.ArrayList(u32) = .empty,
    logits: std.ArrayList(u8) = .empty,
    attention: std.ArrayList(u8) = .empty,

    pub fn init(a: std.mem.Allocator, logit_bytes: usize, attention_bytes: usize, most: usize) !Reply {
        var r: Reply = .{ .logit_bytes = logit_bytes, .attention_bytes = attention_bytes };
        errdefer r.deinit(a);
        try r.tokens.ensureTotalCapacityPrecise(a, most);
        try r.logits.ensureTotalCapacityPrecise(a, most * logit_bytes);
        try r.attention.ensureTotalCapacityPrecise(a, most * attention_bytes);
        return r;
    }

    pub fn deinit(r: *Reply, a: std.mem.Allocator) void {
        r.tokens.deinit(a);
        r.logits.deinit(a);
        r.attention.deinit(a);
    }

    /// Adds the rows of one forward pass, as many as there is room for.
    pub fn add(r: *Reply, logits: []const u8, attention: []const u8) void {
        r.logits.appendSliceAssumeCapacity(logits[0..@min(logits.len, r.logits.capacity - r.logits.items.len)]);
        r.attention.appendSliceAssumeCapacity(attention[0..@min(attention.len, r.attention.capacity - r.attention.items.len)]);
    }

    /// The tokens that have both their logits and their attention output.
    pub fn rows(r: *const Reply) usize {
        return @min(r.tokens.items.len, r.logits.items.len / r.logit_bytes, r.attention.items.len / r.attention_bytes);
    }

    /// Whether it has `n` tokens, and the logits and the attention output of just as many.
    pub fn has(r: *const Reply, n: usize) bool {
        return r.tokens.items.len == n and r.logits.items.len == n * r.logit_bytes and r.attention.items.len == n * r.attention_bytes;
    }

    fn logitsAt(r: *const Reply, i: usize) []const u8 {
        return r.logits.items[i * r.logit_bytes ..][0..r.logit_bytes];
    }

    fn attentionAt(r: *const Reply, i: usize) []const u8 {
        return r.attention.items[i * r.attention_bytes ..][0..r.attention_bytes];
    }

    /// Of every whole row: its token, its logits and its attention output.
    pub fn digest(r: *const Reply) Digest {
        var hash: Hash = .init(.{});
        const n = r.rows();
        hash.update(std.mem.sliceAsBytes(r.tokens.items[0..n]));
        hash.update(r.logits.items[0 .. n * r.logit_bytes]);
        hash.update(r.attention.items[0 .. n * r.attention_bytes]);
        var out: Digest = undefined;
        hash.final(&out);
        return out;
    }
};

/// How far a reply is from the one it should equal: the rows that differ, and a row's largest divergence in nats.
pub const Diff = struct {
    rows: usize,
    tokens: usize = 0,
    logits: usize = 0,
    attention: usize = 0,
    odd: usize = 0, // rows with a logit that isn't finite, in either reply: no divergence says anything there
    kl: f64 = 0,

    pub fn of(want: *const Reply, got: *const Reply) Diff {
        var d: Diff = .{ .rows = @min(want.rows(), got.rows()) };
        for (0..d.rows) |i| {
            const p, const q = .{ want.logitsAt(i), got.logitsAt(i) };
            d.tokens += @intFromBool(want.tokens.items[i] != got.tokens.items[i]);
            d.logits += @intFromBool(!std.mem.eql(u8, p, q));
            d.attention += @intFromBool(!std.mem.eql(u8, want.attentionAt(i), got.attentionAt(i)));
            if (finite(p) and finite(q)) d.kl = @max(d.kl, divergence(p, q)) else d.odd += 1;
        }
        return d;
    }

    /// Whether both have `rows` rows and every one is the same, bit for bit.
    pub fn none(d: Diff, rows: usize) bool {
        return d.rows == rows and d.tokens + d.logits + d.attention + d.odd == 0 and d.kl == 0;
    }

    /// Whether both have `rows` rows, every one differs in logits and attention output, and one at least in KL.
    pub fn all(d: Diff, rows: usize) bool {
        return d.rows == rows and d.logits == rows and d.attention == rows and d.odd == 0 and d.kl > 0;
    }
};

/// KL(p || q) of two rows of finite BF16 logits.
fn divergence(p: []const u8, q: []const u8) f64 {
    var top: [2]f64 = @splat(-std.math.inf(f64));
    for ([_][]const u8{ p, q }, &top) |row, *t| for (0..row.len / 2) |i| {
        t.* = @max(t.*, logit(row, i));
    };
    var sum: [2]f64 = @splat(0);
    for ([_][]const u8{ p, q }, top, &sum) |row, t, *s| for (0..row.len / 2) |i| {
        s.* += @exp(logit(row, i) - t);
    };
    var kl: f64 = 0;
    for (0..p.len / 2) |i| {
        const one = logit(p, i) - top[0] - @log(sum[0]);
        const two = logit(q, i) - top[1] - @log(sum[1]);
        kl += @exp(one) * (one - two);
    }
    return kl;
}

fn finite(row: []const u8) bool {
    for (0..row.len / 2) |i| if (!std.math.isFinite(logit(row, i))) return false;
    return true;
}

fn logit(row: []const u8, i: usize) f64 {
    return @as(f32, @bitCast(@as(u32, std.mem.readInt(u16, row[2 * i ..][0..2], .little)) << 16));
}

/// What a saved state holds, in order: linear layers' rows, each full layer's keys, values, index keys, the tail.
pub const Layout = struct {
    linear: usize, // linear layers
    linear_bytes: usize, // of all of them
    full: usize, // full-attention layers
    heads: usize, // key heads, and as many value heads
    key_row: usize, // bytes of a token's keys, or values, in one head
    raw_row: usize, // bytes of a token's index key
    tail: usize, // bytes of the n-gram layer's last rows
};

/// A digest a layer of a state at token `at`, then the n-gram layer's: `file` has keys and values below `from`.
pub fn digests(a: std.mem.Allocator, l: Layout, bytes: []const u8, at: usize, last: [2]i64, from: usize, file: anytype) ![]Digest {
    var parts: Parts = .{ .bytes = bytes };
    const out = try a.alloc(Digest, l.linear + l.full + 1);
    errdefer a.free(out);
    for (out[0..l.linear]) |*d| Hash.hash(try parts.next(l.linear_bytes / l.linear), d, .{});
    const plane = at * l.key_row; // one head's keys, or values, at every token
    const rows = try a.alloc(u8, 2 * l.heads * plane);
    defer a.free(rows);
    for (out[l.linear..][0..l.full], 0..) |*d, layer| {
        for (0..2 * l.heads) |h| @memcpy(rows[h * plane ..][from * l.key_row .. plane], try parts.next(plane - from * l.key_row));
        if (from > 0) {
            if (@TypeOf(file) == @TypeOf(null)) return error.StateLayout;
            try (file orelse return error.StateLayout).read(layer, 0, from / 4, .{ .keys = rows.ptr, .vals = rows.ptr + l.heads * plane, .stride = at }, 0);
        }
        var hash: Hash = .init(.{});
        hash.update(rows);
        hash.update(try parts.next(at * l.raw_row));
        hash.final(d);
    }
    var hash: Hash = .init(.{});
    hash.update(try parts.next(l.tail));
    hash.update(std.mem.sliceAsBytes(&last));
    hash.final(&out[out.len - 1]);
    if (parts.at != bytes.len) return error.StateLayout;
    return out;
}

const Parts = struct {
    bytes: []const u8,
    at: usize = 0,

    fn next(p: *Parts, n: usize) ![]const u8 {
        if (n > p.bytes.len - p.at) return error.StateLayout;
        defer p.at += n;
        return p.bytes[p.at..][0..n];
    }
};

fn made(rows: usize, seed: u64) !Reply {
    var r: Reply = try .init(testing.allocator, 8, 6, rows);
    var rng: std.Random.DefaultPrng = .init(seed);
    for (0..rows) |_| {
        r.tokens.appendAssumeCapacity(rng.random().int(u16));
        var row: [8]u8 = undefined;
        for (0..4) |i| std.mem.writeInt(u16, row[2 * i ..][0..2], @truncate(@as(u32, @bitCast(rng.random().float(f32) * 8 + 1)) >> 16), .little);
        var other: [6]u8 = undefined;
        rng.random().bytes(&other);
        r.add(&row, &other);
    }
    return r;
}

test "horizon: a reply that differs in one token, logit or attention byte is no match, in its first row too" {
    var want = try made(3, 1);
    defer want.deinit(testing.allocator);
    var got = try made(3, 1);
    defer got.deinit(testing.allocator);
    try testing.expect(Diff.of(&want, &got).none(3));
    const same = got.digest();
    try testing.expectEqual(want.digest(), same);
    for (got.tokens.items) |*token| {
        token.* ^= 1;
        defer token.* ^= 1;
        const d: Diff = .of(&want, &got);
        try testing.expectEqual([3]usize{ 1, 0, 0 }, .{ d.tokens, d.logits, d.attention });
        try testing.expect(!d.none(3) and !d.all(3) and !std.mem.eql(u8, &same, &got.digest()));
    }
    for ([_][]u8{ got.logits.items, got.attention.items }, 0..) |bytes, kind| for (bytes) |*byte| {
        byte.* ^= 1;
        defer byte.* ^= 1;
        const d: Diff = .of(&want, &got);
        try testing.expectEqual([4]usize{ 0, 1 - kind, kind, 0 }, .{ d.tokens, d.logits, d.attention, d.odd });
        try testing.expect(!d.none(3) and !d.all(3) and !std.mem.eql(u8, &same, &got.digest()));
    };
    try testing.expect(Diff.of(&want, &got).none(3));
}

test "horizon: a reply that ends early, or has a logit that is no number, is no match and no seen difference" {
    var want = try made(3, 1);
    defer want.deinit(testing.allocator);
    var short = try made(2, 1);
    defer short.deinit(testing.allocator);
    try testing.expect(Diff.of(&want, &short).none(2) and !Diff.of(&want, &short).none(3));
    var other = try made(3, 2);
    defer other.deinit(testing.allocator);
    try testing.expect(Diff.of(&want, &other).all(3) and !Diff.of(&want, &other).none(3));
    try testing.expect(!Diff.of(&other, &short).all(3));
    inline for (.{ "logits", "attention" }) |kind| { // two rows of three that differ are not all of them
        var most = try made(3, 2);
        defer most.deinit(testing.allocator);
        const row = @field(want, kind).items.len / 3;
        @memcpy(@field(most, kind).items[row..][0..row], @field(want, kind).items[row..][0..row]);
        try testing.expect(!Diff.of(&want, &most).all(3) and !Diff.of(&want, &most).none(3));
    }
    for ([_]u16{ 0x7fc0, 0x7f80, 0xff80 }) |bits| { // not a number, and both infinities
        std.mem.writeInt(u16, want.logits.items[8..10], bits, .little);
        const itself: Diff = .of(&want, &want);
        try testing.expectEqual([2]usize{ 0, 1 }, .{ itself.logits, itself.odd });
        try testing.expect(!itself.none(3) and !Diff.of(&want, &other).all(3) and !Diff.of(&other, &want).all(3));
    }
}

test "horizon: a reply has as many logits and attention rows as tokens, or it is not whole" {
    var r = try made(3, 1);
    defer r.deinit(testing.allocator);
    try testing.expect(r.has(3) and !r.has(2) and !r.has(4));
    inline for (.{ "tokens", "logits", "attention" }) |name| {
        @field(r, name).items.len -= 1;
        defer @field(r, name).items.len += 1;
        try testing.expect(!r.has(3) and !r.has(2));
    }
}

test "horizon: logits that all moved by one constant pick the same tokens, so they are no seen difference" {
    var want = try made(3, 1);
    defer want.deinit(testing.allocator);
    var moved = try made(3, 2); // another attention output in every row
    defer moved.deinit(testing.allocator);
    for (0..3 * 4) |i| for ([_][]u8{ want.logits.items, moved.logits.items }, 1..) |bytes, up| {
        const x: f32 = @floatFromInt(up + i % 4); // 1 to 5: exact as BF16
        std.mem.writeInt(u16, bytes[2 * i ..][0..2], @intCast(@as(u32, @bitCast(x)) >> 16), .little);
    };
    const d: Diff = .of(&want, &moved);
    try testing.expectEqual([4]usize{ 3, 3, 3, 0 }, .{ d.rows, d.logits, d.attention, d.odd });
    try testing.expectEqual(0, d.kl);
    try testing.expect(!d.all(3) and !d.none(3));
}

test "horizon: the divergence of two rows is KL in nats" {
    const even = [4]u8{ 0, 0, 0, 0 };
    const one = [4]u8{ 0, 0, 0x80, 0x3f }; // logits 0 and 1
    try testing.expectApproxEqAbs(@log((1 + std.math.e) / 2.0) - 0.5, divergence(&even, &one), 1e-12);
    try testing.expectEqual(0, divergence(&one, &one));
}

test "horizon: each byte of a whole state is in its own layer's digest, on SSD or not, and so are the last tokens" {
    const l: Layout = .{ .linear = 2, .linear_bytes = 8, .full = 2, .heads = 2, .key_row = 2, .raw_row = 3, .tail = 4 };
    const at, const from = .{ 10, 4 };
    const Kept = struct {
        bytes: []u8, // a layer's key heads, then its value heads

        pub fn read(k: @This(), layer: usize, block: usize, n: usize, to: anytype, row: usize) !void {
            try testing.expectEqual([3]usize{ 0, from / 4, 0 }, .{ block, n, row });
            for (0..2) |h| {
                const size = from * l.key_row;
                @memcpy(to.keys[h * to.stride * l.key_row ..][0..size], k.bytes[(layer * 4 + h) * size ..][0..size]);
                @memcpy(to.vals[h * to.stride * l.key_row ..][0..size], k.bytes[(layer * 4 + 2 + h) * size ..][0..size]);
            }
        }
    };
    const layer_bytes = 4 * (at - from) * l.key_row + at * l.raw_row;
    var memory: [l.linear_bytes + l.full * layer_bytes + l.tail]u8 = undefined;
    var ssd: [l.full * 4 * from * l.key_row]u8 = undefined;
    var rng: std.Random.DefaultPrng = .init(3);
    rng.random().bytes(&memory);
    rng.random().bytes(&ssd);
    var last = [2]i64{ 7, 9 };
    const file: ?Kept = .{ .bytes = &ssd };
    const want = try digests(testing.allocator, l, &memory, at, last, from, file);
    defer testing.allocator.free(want);

    const Only = struct {
        fn part(want_: []const Digest, got: []const Digest, k: usize) !void {
            defer testing.allocator.free(got);
            for (want_, got, 0..) |x, y, i| try testing.expectEqual(i != k, std.mem.eql(u8, &x, &y));
        }
    };
    for (0..memory.len) |i| {
        memory[i] ^= 1;
        defer memory[i] ^= 1;
        const part = if (i < l.linear_bytes) i / (l.linear_bytes / l.linear) else l.linear + (i - l.linear_bytes) / layer_bytes;
        try Only.part(want, try digests(testing.allocator, l, &memory, at, last, from, file), part);
    }
    for (0..ssd.len) |i| {
        ssd[i] ^= 1;
        defer ssd[i] ^= 1;
        try Only.part(want, try digests(testing.allocator, l, &memory, at, last, from, file), l.linear + i / (ssd.len / l.full));
    }
    for (&last) |*token| {
        token.* += 1;
        defer token.* -= 1;
        try Only.part(want, try digests(testing.allocator, l, &memory, at, last, from, file), l.linear + l.full);
    }
    // The same rows all in memory have the same digests, also in a tree that has no file to give.
    var whole: [l.linear_bytes + l.full * (4 * at * l.key_row + at * l.raw_row) + l.tail]u8 = undefined;
    var out: std.Io.Writer = .fixed(&whole);
    var parts: Parts = .{ .bytes = &memory };
    try out.writeAll(try parts.next(l.linear_bytes));
    for (0..l.full) |layer| {
        for (0..4) |h| {
            try out.writeAll(ssd[(layer * 4 + h) * from * l.key_row ..][0 .. from * l.key_row]);
            try out.writeAll(try parts.next((at - from) * l.key_row));
        }
        try out.writeAll(try parts.next(at * l.raw_row));
    }
    try out.writeAll(try parts.next(l.tail));
    try Only.part(want, try digests(testing.allocator, l, &whole, at, last, 0, null), want.len);
    try testing.expectError(error.StateLayout, digests(testing.allocator, l, whole[1..], at, last, 0, null));
    try testing.expectError(error.StateLayout, digests(testing.allocator, l, &memory, at - 1, last, from, file));
    try testing.expectError(error.StateLayout, digests(testing.allocator, l, &memory, at, last, from, null));
}

test "horizon: the checkpoint check refuses options that would leave something unchecked" {
    const limits: Limits = .{ .window = 12288, .past = 18 };
    const good = try Options.parse(&.{ "tool", "model", "folder", "--ple-on-ssd" }, limits);
    try testing.expectEqual([4]usize{ 16384, 12288, 13312, 32 }, [4]usize{ good.context, good.window, good.prompt, good.reply });
    try testing.expect(good.ple_on_ssd);
    const exact = try Options.parse(&.{ "tool", "model", "folder", "--context", "13364" }, limits);
    try testing.expect(!exact.ple_on_ssd and exact.context == 13312 + 32 + 18 + 2); // 2 more to a multiple of 4
    const longest = try Options.parse(&.{ "tool", "model", "folder", "--context", "32768", "--prompt", "25008" }, limits);
    try testing.expectEqual(@as(usize, 25008), longest.prompt);
    const Case = struct { anyerror, []const [:0]const u8 };
    for ([_]Case{
        .{ error.ExpectedModelAndFolder, &.{"model"} },
        .{ error.UnexpectedArgument, &.{ "model", "folder", "more" } },
        .{ error.MissingValue, &.{ "model", "folder", "--window" } },
        .{ error.UnknownOption, &.{ "model", "folder", "--windows", "12288" } },
        .{ error.InvalidCharacter, &.{ "model", "folder", "--window", "12k" } },
        .{ error.WindowNotServed, &.{ "model", "folder", "--window", "12284" } },
        .{ error.WindowNotServed, &.{ "model", "folder", "--window", "12290" } },
        .{ error.NothingSpills, &.{ "model", "folder", "--tokens", "31" } },
        .{ error.NothingSpills, &.{ "model", "folder", "--prompt", "13311" } },
        .{ error.ContextNotServed, &.{ "model", "folder", "--context", "13362" } },
        .{ error.PastTheContext, &.{ "model", "folder", "--context", "13360" } },
        .{ error.BothWouldSpill, &.{ "model", "folder", "--context", "32768", "--prompt", "25009" } },
    }) |case| {
        var args: [8][:0]const u8 = undefined;
        args[0] = "tool";
        @memcpy(args[1..][0..case[1].len], case[1]);
        try testing.expectError(case[0], Options.parse(args[0 .. 1 + case[1].len], limits));
    }
}
