//! Lossless entropy coding of MXFP4 and FP8 weights: encoder and host decoder of core/entropy_weight_decode.metal.
const std = @import("std");

/// Lanes that share a strip's stream, and the zero words after the last strip that they may read ahead into.
pub const lanes = 32;
/// The longest code of either table.
const longest = 10;

pub const Kind = enum {
    /// E2M1 codes, two a byte, low first; the E8M0 scale of every 32 codes is coded too.
    mxfp4,
    /// E4M3 codes; their E8M0 scales, one a 32x32 block, stay as they are.
    fp8,

    /// Bytes of codes in a group: the 32 codes of a row that share a scale.
    pub fn groupBytes(k: Kind) usize {
        return if (k == .mxfp4) 16 else 32;
    }
};

/// A tensor as the kernels' EwdArgs. A strip is `blocks` blocks of 32 / chains rows: one SIMD group, one stream.
pub const Shape = extern struct {
    rows: u32,
    /// Groups of 32 codes a row.
    groups: u32,
    /// Lane chains * o + c takes groups c, c + chains, ... of its block's row o, the chains the row kernels sum.
    chains: u32 = 8,
    blocks: u32 = 4,

    /// Refuses a shape the kernels cannot walk; inside it every index and word offset fits 32 bits.
    pub fn check(s: Shape) error{BadEntropyShape}!void {
        if (s.rows == 0 or s.groups == 0 or s.blocks == 0 or s.blocks > 64) return error.BadEntropyShape;
        if (s.chains == 0 or s.chains > lanes or !std.math.isPowerOfTwo(s.chains)) return error.BadEntropyShape;
        if (s.rows % s.outputs() != 0 or s.groups % s.chains != 0) return error.BadEntropyShape;
        if (@as(u64, s.rows) * s.groups > std.math.maxInt(u32) / 16) return error.BadEntropyShape;
    }

    /// Rows a SIMD group decodes at once.
    pub fn outputs(s: Shape) u32 {
        return lanes / s.chains;
    }

    /// Streams of the tensor: the threadgroups of a launch.
    pub fn strips(s: Shape) u32 {
        return std.math.divCeil(u32, s.rows, s.outputs() * s.blocks) catch unreachable;
    }

    /// Groups each lane of a strip decodes; the last strip may hold fewer blocks.
    fn depth(s: Shape, strip: usize) usize {
        return @min(s.rows / s.outputs() - strip * s.blocks, s.blocks) * (s.groups / s.chains);
    }

    /// The group of the tensor that a lane decodes `n`th.
    fn at(s: Shape, strip: usize, n: usize, lane: usize) usize {
        const tiles = s.groups / s.chains;
        const row = (strip * s.blocks + n / tiles) * s.outputs() + lane / s.chains;
        return row * s.groups + (n % tiles) * s.chains + lane % s.chains;
    }
};

/// Weights as a checkpoint holds them: codes row by row, scales [rows][groups] or FP8's [rows / 32, up][groups].
pub const Plain = struct {
    kind: Kind,
    shape: Shape,
    codes: []const u8,
    scales: []const u8,

    /// The bytes that coding replaces.
    pub fn bytes(p: Plain) usize {
        return p.codes.len + if (p.kind == .mxfp4) p.scales.len else 0;
    }

    /// Refuses lengths that are not the shape's, and values the row kernels do not form exactly.
    pub fn check(p: Plain) error{ BadEntropyShape, NotFinite, ScaleRange }!void {
        try p.shape.check();
        const codes = @as(usize, p.shape.rows) * p.shape.groups * p.kind.groupBytes();
        const scale_rows: usize = if (p.kind == .mxfp4) p.shape.rows else (p.shape.rows + 31) / 32;
        if (p.codes.len != codes or p.scales.len != scale_rows * p.shape.groups) return error.BadEntropyShape;
        if (p.kind == .fp8) for (p.codes) |c| if ((c & 0x7F) == 0x7F) return error.NotFinite;
        const top: u8 = if (p.kind == .mxfp4) 240 else 246;
        for (p.scales) |s| if (s > top) return error.ScaleRange;
    }
};

/// A prefix code over bytes; a symbol that never occurs has length 0.
pub const Code = struct {
    len: [256]u8 = @splat(0),
    word: [256]u32 = @splat(0),

    /// The cheapest code of at most `limit` bits a symbol, by package-merge: a leaf goes before an equal package.
    pub fn init(counts: *const [256]u64, limit: usize) Code {
        var c: Code = .{};
        var order: [256]u8 = undefined;
        var n: usize = 0;
        for (counts, 0..) |count, s| if (count != 0) {
            order[n] = @intCast(s);
            n += 1;
        };
        std.debug.assert(limit <= longest and n <= @as(usize, 1) << @intCast(limit));
        std.mem.sort(u8, order[0..n], counts, rarer);
        if (n == 1) c.len[order[0]] = 1;
        if (n > 1) c.measure(counts, order[0..n], limit);
        c.assign(limit);
        return c;
    }

    fn rarer(counts: *const [256]u64, a: u8, b: u8) bool {
        return if (counts[a] == counts[b]) a < b else counts[a] < counts[b];
    }

    /// A level is the leaves merged with the pairs of the level below; a leaf kept at a level adds a bit.
    fn measure(c: *Code, counts: *const [256]u64, rare: []const u8, limit: usize) void {
        var leaf: [longest][512]bool = undefined;
        var cost: [512]u64 = undefined;
        var size: usize = 0;
        for (leaf[0..limit]) |*flags| {
            var pairs: [256]u64 = undefined;
            const made = size / 2;
            for (pairs[0..made], 0..) |*p, i| p.* = cost[2 * i] + cost[2 * i + 1];
            size = rare.len + made;
            var used: usize = 0;
            for (cost[0..size], flags[0..size], 0..) |*v, *is_leaf, i| {
                is_leaf.* = used < rare.len and (i - used == made or counts[rare[used]] <= pairs[i - used]);
                v.* = if (is_leaf.*) counts[rare[used]] else pairs[i - used];
                used += @intFromBool(is_leaf.*);
            }
        }
        var take = 2 * rare.len - 2;
        var level = limit;
        while (level > 0) {
            level -= 1;
            var kept: usize = 0;
            for (leaf[level][0..take]) |is_leaf| kept += @intFromBool(is_leaf);
            for (rare[0..kept]) |s| c.len[s] += 1;
            take = 2 * (take - kept);
        }
    }

    /// Words by length, then symbol, with the first bit lowest: a window's low bits are its next code.
    fn assign(c: *Code, limit: usize) void {
        var next: u32 = 0;
        for (1..limit + 1) |bits| {
            for (&c.len, &c.word) |l, *w| if (l == bits) {
                w.* = @bitReverse(next) >> @intCast(32 - bits);
                next += 1;
            };
            next *= 2;
        }
    }

    /// Every window's entry: its code's length in the low five bits, its symbol's bits in place; 1 without a code.
    fn fill(c: *const Code, out: []u32, comptime place: fn (u32) u32) void {
        @memset(out, 1);
        for (&c.len, &c.word, 0..) |l, w, s| if (l != 0) {
            var i: usize = w;
            while (i < out.len) : (i += @as(usize, 1) << @intCast(l)) out[i] = place(@intCast(s)) | l;
        };
    }
};

/// A pair of FP8 exponents in the exponent fields of a half2.
fn placeExponents(s: u32) u32 {
    return ((s & 15) << 10) | ((s >> 4) << 26);
}

/// A pair of MXFP4 magnitudes in a half2's exponents and top mantissa bits.
fn placeMagnitudes(s: u32) u32 {
    return ((s & 7) << 9) | (((s >> 4) & 7) << 25);
}

/// An E8M0 scale times 2^14 as fp32's exponent.
fn placeScale(s: u32) u32 {
    return (s + 14) << 23;
}

fn exponents(pair: *const [2]u8) u8 {
    return ((pair[0] >> 3) & 0x0F) | ((pair[1] << 1) & 0xF0);
}

/// Eight FP8 codes' signs and mantissas, each where `fp8Field` turns it into its field.
fn storeFp8(v: *const [8]u8) u32 {
    var out: u32 = 0;
    for (0..4) |k| {
        const lo: u32 = v[2 * k];
        const hi: u32 = v[2 * k + 1];
        out |= std.math.rotr(u32, ((lo & 7) << 7) | ((hi & 7) << 23), 3 * k);
        out |= std.math.rotr(u32, ((lo & 0x80) << 8) | ((hi & 0x80) << 24), 2 + k);
    }
    return out;
}

/// The half2 of value / 256 the row kernels multiply for pair `k` of a stored word: ewd_fp8_sixteen's bits.
fn fp8Field(entry: u32, stored: u32, k: usize) u32 {
    const mantissas = std.math.rotl(u32, stored, 3 * k) & 0x03800380;
    const signs = std.math.rotl(u32, stored, 2 + k) & 0x80008000;
    return (entry & 0x3C003C00) | mantissas | signs;
}

/// The FP8 code of the low half of a field.
fn fp8Code(half: u32) u8 {
    return @truncate(((half >> 7) & 0x7F) | ((half >> 8) & 0x80));
}

/// Sixteen MXFP4 bytes' signs: byte i's low code at bit 15 - i, its high code at bit 31 - i.
fn storeMxfp4(v: *const [16]u8) u32 {
    var out: u32 = 0;
    for (v, 0..) |b, i| out |= ((@as(u32, b & 0x08) << 12) | (@as(u32, b & 0x80) << 24)) >> @intCast(i);
    return out;
}

/// The half2 of value / 2^14 the row kernels multiply for byte `i` of a group: ewd_mxfp4_eight's bits.
fn mxfp4Field(entry: u32, stored: u32, i: usize) u32 {
    return (entry & 0x0E000E00) | ((stored << @intCast(i)) & 0x80008000);
}

fn mxfp4Byte(f: u32) u8 {
    return @truncate(((f >> 9) & 0x07) | ((f >> 12) & 0x08) | ((f >> 21) & 0x70) | ((f >> 24) & 0x80));
}

/// A tensor's codes: exponent or magnitude pairs, and MXFP4's scales.
const Codes = struct {
    pairs: Code,
    scales: Code,

    fn init(p: Plain) Codes {
        var pairs: [256]u64 = @splat(0);
        var scales: [256]u64 = @splat(0);
        if (p.kind == .mxfp4) {
            for (p.codes) |b| pairs[b & 0x77] += 1;
            for (p.scales) |s| scales[s] += 1;
            return .{ .pairs = Code.init(&pairs, 8), .scales = Code.init(&scales, 8) };
        }
        for (0..p.codes.len / 2) |i| pairs[exponents(p.codes[2 * i ..][0..2])] += 1;
        return .{ .pairs = Code.init(&pairs, longest), .scales = .{} };
    }

    /// The kernels' table: 1024 exponent pairs, or 256 magnitude pairs and 256 scales.
    fn table(c: *const Codes, a: std.mem.Allocator, kind: Kind) ![]u32 {
        const out = try a.alloc(u32, if (kind == .mxfp4) 512 else 1 << longest);
        if (kind == .mxfp4) {
            c.pairs.fill(out[0..256], placeMagnitudes);
            c.scales.fill(out[256..], placeScale);
        } else c.pairs.fill(out, placeExponents);
        return out;
    }
};

/// One lane of a strip before it is woven in: its stored words, its coded bits, and the bits each round takes.
const Run = struct {
    stored: std.ArrayList(u32) = .empty,
    words: std.ArrayList(u32) = .empty,
    rounds: std.ArrayList(u8) = .empty,
    hold: u64 = 0,
    held: u8 = 0,

    fn deinit(r: *Run, a: std.mem.Allocator) void {
        r.stored.deinit(a);
        r.words.deinit(a);
        r.rounds.deinit(a);
    }

    /// The lane's groups of strip `strip`, replacing what the run held.
    fn take(r: *Run, a: std.mem.Allocator, p: Plain, c: *const Codes, strip: usize, lane: usize) !void {
        r.stored.clearRetainingCapacity();
        r.words.clearRetainingCapacity();
        r.rounds.clearRetainingCapacity();
        r.hold = 0;
        r.held = 0;
        const depth = p.shape.depth(strip);
        for (0..depth) |n| {
            const g = p.shape.at(strip, n, lane);
            if (p.kind == .fp8) {
                for (0..2) |half| {
                    const v = p.codes[32 * g + 16 * half ..][0..16];
                    try r.stored.append(a, storeFp8(v[0..8]));
                    try r.stored.append(a, storeFp8(v[8..16]));
                    var e: [8]u8 = undefined;
                    for (&e, 0..) |*s, j| s.* = exponents(v[2 * j ..][0..2]);
                    try r.round(a, &c.pairs, e[0..3]);
                    try r.round(a, &c.pairs, e[3..6]);
                    try r.round(a, &c.pairs, e[6..8]);
                }
                continue;
            }
            const v = p.codes[16 * g ..][0..16];
            try r.stored.append(a, storeMxfp4(v));
            if (n % 4 == 0) {
                var ahead: [4]u8 = undefined;
                for (&ahead, n..) |*s, m| s.* = p.scales[p.shape.at(strip, @min(m, depth - 1), lane)];
                try r.round(a, &c.scales, &ahead);
            }
            for (0..4) |q| {
                var e: [4]u8 = undefined;
                for (&e, v[4 * q ..][0..4]) |*s, b| s.* = b & 0x77;
                try r.round(a, &c.pairs, &e);
            }
        }
    }

    /// Symbols a lane takes from one window: at most 32 bits.
    fn round(r: *Run, a: std.mem.Allocator, code: *const Code, symbols: []const u8) !void {
        var bits: u8 = 0;
        for (symbols) |s| {
            r.hold |= @as(u64, code.word[s]) << @intCast(r.held);
            r.held += code.len[s];
            bits += code.len[s];
            if (r.held < 32) continue;
            try r.words.append(a, @truncate(r.hold));
            r.hold >>= 32;
            r.held -= 32;
        }
        try r.rounds.append(a, bits);
    }

    /// Word `i` of the lane's bits; zero past their end, where a lane only reads ahead.
    fn word(r: *const Run, i: usize) u32 {
        if (i < r.words.items.len) return r.words.items[i];
        return if (i == r.words.items.len) @truncate(r.hold) else 0;
    }
};

/// A strip in the order its lanes take it: two words each, then every beat's stored words and its rounds' refills.
fn weave(a: std.mem.Allocator, out: *std.ArrayList(u32), kind: Kind, runs: *const [lanes]Run) !void {
    for (0..2) |i| for (runs) |*r| try out.append(a, r.word(i));
    var bit: [lanes]u8 = @splat(0);
    var next: [lanes]usize = @splat(2);
    var first: usize = 0;
    const planes: usize = if (kind == .fp8) 2 else 1;
    for (0..runs[0].stored.items.len / planes) |beat| {
        for (0..planes) |i| for (runs) |*r| try out.append(a, r.stored.items[planes * beat + i]);
        const rounds: usize = if (kind == .fp8) 3 else if (beat % 4 == 0) 5 else 4;
        for (first..first + rounds) |i| for (runs, &bit, &next) |*r, *b, *n| {
            if (b.* > 31) {
                try out.append(a, r.word(n.*));
                n.* += 1;
                b.* -= 32;
            }
            b.* += r.rounds.items[i];
        };
        first += rounds;
    }
}

/// The streams, their offsets and the table: what a device holds of a tensor besides FP8's block scales.
pub const Coded = struct {
    kind: Kind,
    shape: Shape,
    /// Every strip's stream end to end, then `lanes` zero words.
    words: []u32,
    /// The word each strip starts at, and where the last one ends.
    starts: []u32,
    table: []u32,

    pub fn deinit(c: Coded, a: std.mem.Allocator) void {
        a.free(c.words);
        a.free(c.starts);
        a.free(c.table);
    }

    pub fn bytes(c: Coded) usize {
        return 4 * (c.words.len + c.starts.len + c.table.len);
    }

    /// The plain bytes, read as the kernels read them; a stream that does not end where its strip ends is refused.
    pub fn decode(c: Coded, codes: []u8, scales: []u8) error{BadEntropyStream}!void {
        for (0..c.shape.strips()) |strip| {
            var r = try Reader.open(c.words, c.starts[strip]);
            for (0..c.shape.depth(strip)) |n| switch (c.kind) {
                .mxfp4 => try c.group(&r, codes, scales, strip, n),
                .fp8 => for (0..2) |half| {
                    const stored: [2]*const [lanes]u32 = .{ try r.plane(), try r.plane() };
                    for (0..8) |j| {
                        if (j % 3 == 0) try r.refill();
                        for (0..lanes) |lane| {
                            const f = fp8Field(r.symbol(lane, c.table), stored[j / 4][lane], j % 4);
                            const to = 32 * c.shape.at(strip, n, lane) + 16 * half + 2 * j;
                            codes[to] = fp8Code(f);
                            codes[to + 1] = fp8Code(f >> 16);
                        }
                    }
                },
            };
            if (r.at != c.starts[strip + 1]) return error.BadEntropyStream;
        }
    }

    /// Every lane's `n`th MXFP4 group; the scales of four groups come with the first.
    fn group(c: Coded, r: *Reader, codes: []u8, scales: []u8, strip: usize, n: usize) error{BadEntropyStream}!void {
        const stored = try r.plane();
        if (n % 4 == 0) {
            try r.refill();
            for (&r.ahead, 0..) |*four, lane| for (four) |*s| {
                s.* = @truncate((r.symbol(lane, c.table[256..]) >> 23) -% 14);
            };
        }
        for (0..16) |i| {
            if (i % 4 == 0) try r.refill();
            for (0..lanes) |lane| {
                const f = mxfp4Field(r.symbol(lane, c.table[0..256]), stored[lane], i);
                codes[16 * c.shape.at(strip, n, lane) + i] = mxfp4Byte(f);
            }
        }
        for (&r.ahead, 0..) |four, lane| scales[c.shape.at(strip, n, lane)] = four[n % 4];
    }
};

/// A strip's stream as its lanes read it: ewd_open, ewd_window and ewd_four in scalar code.
const Reader = struct {
    words: []const u32,
    at: usize,
    /// Two words and the next bit of each lane.
    hold: [lanes]u64 = @splat(0),
    bit: [lanes]u8 = @splat(0),
    ahead: [lanes][4]u8 = @splat(@splat(0)),

    fn open(words: []const u32, at: usize) error{BadEntropyStream}!Reader {
        var r: Reader = .{ .words = words, .at = at };
        const low = try r.plane();
        const high = try r.plane();
        for (&r.hold, low, high) |*h, lo, hi| h.* = lo | (@as(u64, hi) << 32);
        return r;
    }

    /// The next word of every lane.
    fn plane(r: *Reader) error{BadEntropyStream}!*const [lanes]u32 {
        if (r.at + lanes > r.words.len) return error.BadEntropyStream;
        r.at += lanes;
        return r.words[r.at - lanes ..][0..lanes];
    }

    /// Lanes past their first word take the next words, one each, in lane order.
    fn refill(r: *Reader) error{BadEntropyStream}!void {
        for (&r.hold, &r.bit) |*h, *b| if (b.* > 31) {
            if (r.at == r.words.len) return error.BadEntropyStream;
            h.* = (h.* >> 32) | (@as(u64, r.words[r.at]) << 32);
            b.* -= 32;
            r.at += 1;
        };
    }

    /// A lane's next symbol as its table entry.
    fn symbol(r: *Reader, lane: usize, table: []const u32) u32 {
        const window: usize = @truncate(r.hold[lane] >> @intCast(r.bit[lane]));
        const entry = table[window & (table.len - 1)];
        r.bit[lane] += @truncate(entry & 31);
        return entry;
    }
};

/// Codes a tensor whether or not that makes it smaller; the caller owns the result.
pub fn encode(a: std.mem.Allocator, p: Plain) !Coded {
    try p.check();
    const codes = Codes.init(p);
    const table = try codes.table(a, p.kind);
    errdefer a.free(table);
    const starts = try a.alloc(u32, p.shape.strips() + 1);
    errdefer a.free(starts);
    var words: std.ArrayList(u32) = .empty;
    errdefer words.deinit(a);
    var runs: [lanes]Run = @splat(.{});
    defer for (&runs) |*r| r.deinit(a);
    starts[0] = 0;
    for (starts[1..], 0..) |*end, strip| {
        for (&runs, 0..) |*r, lane| try r.take(a, p, &codes, strip, lane);
        try weave(a, &words, p.kind, &runs);
        end.* = @intCast(words.items.len);
    }
    try words.appendNTimes(a, 0, lanes);
    return .{ .kind = p.kind, .shape = p.shape, .words = try words.toOwnedSlice(a), .starts = starts, .table = table };
}

/// A tensor coded and proven: decoded again and compared byte for byte. Null: coding does not make it smaller.
pub fn pack(a: std.mem.Allocator, p: Plain) !?Coded {
    const c = try encode(a, p);
    errdefer c.deinit(a);
    const back = try a.alloc(u8, p.bytes());
    defer a.free(back);
    const codes = back[0..p.codes.len];
    const scales = back[p.codes.len..];
    try c.decode(codes, scales);
    const same = std.mem.eql(u8, codes, p.codes) and (p.kind == .fp8 or std.mem.eql(u8, scales, p.scales));
    if (!same) return error.NotLossless;
    if (c.bytes() < p.bytes()) return c;
    c.deinit(a);
    return null;
}

test {
    _ = @import("entropy_weight_test.zig");
}

test "a decoded field is the half2 the row kernels multiply: value / 256 for FP8, value / 2^14 for MXFP4" {
    for (0..256) |i| {
        const b: u8 = @intCast(i);
        const other: u8 = @intCast((37 * i + 11) % 255);
        for (0..4) |k| {
            var v: [8]u8 = @splat(0xFF);
            v[2 * k] = b;
            v[2 * k + 1] = other;
            const f = fp8Field(placeExponents(exponents(v[2 * k ..][0..2])), storeFp8(&v), k);
            for ([_]u8{ b, other }, [_]u32{ f, f >> 16 }) |code, half| {
                const e: i32 = (code >> 3) & 15;
                const m: f64 = @floatFromInt(code & 7);
                const size = if (e == 0) std.math.ldexp(m, -9) else std.math.ldexp(8 + m, e - 10);
                const got: f16 = @bitCast(@as(u16, @truncate(half)));
                try std.testing.expectEqual((if (code & 0x80 != 0) -size else size) / 256, @as(f64, got));
                try std.testing.expectEqual(code, fp8Code(half));
            }
        }
        var bytes: [16]u8 = @splat(other);
        bytes[i % 16] = b;
        const f = mxfp4Field(placeMagnitudes(b & 0x77), storeMxfp4(&bytes), i % 16);
        try std.testing.expectEqual(b, mxfp4Byte(f));
        const e2m1 = [_]f64{ 0, 0.5, 1, 1.5, 2, 3, 4, 6, -0.0, -0.5, -1, -1.5, -2, -3, -4, -6 };
        for ([_]u8{ b & 15, b >> 4 }, [_]u32{ f, f >> 16 }) |code, half| {
            const got: f16 = @bitCast(@as(u16, @truncate(half)));
            try std.testing.expectEqual(e2m1[code] / 16384, @as(f64, got));
        }
    }
    for (0..241) |s| {
        const got: f32 = @bitCast(placeScale(@intCast(s)));
        try std.testing.expectEqual(std.math.ldexp(@as(f64, 16384), @as(i32, @intCast(s)) - 127), @as(f64, got));
    }
}
