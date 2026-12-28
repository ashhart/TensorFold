//! The host side of the TFQ6 routed-expert decoders' contract: slots of pairs, and the products in float64.
const std = @import("std");
const contract = @import("contract");
const ref = @import("metal_ling_tfq6_ref.zig");

const c = contract.spec;
const g = contract.gates;
const Allocator = std.mem.Allocator;
/// The experts' inputs are stored at a quarter of their size, to stay in FP16, and the decoders give it back.
const restore = 4;

pub const rates = ref.rates;
/// The pairs of one expert after another, cut at the last row: 5 to 7 leave a second turn of four 1 to 3 of them.
const runs = [_]usize{ 6, 1, 7, 3, 2, 5, 4 };
pub const all_runs = 28;
/// A set of launches: m1 for slots of one pair, `form` for the others, and the most pairs a slot holds.
pub const Set = struct { form: usize, most: usize };
/// Windows of 1, 2, 3 and more rows as the engine cuts them; mu takes slots of 2 and 3 too, alone in the last two.
pub const sets = [_]Set{
    .{ .form = 0, .most = 1 },
    .{ .form = 1, .most = 2 },
    .{ .form = 2, .most = 3 },
    .{ .form = 3, .most = std.math.maxInt(usize) },
    .{ .form = 3, .most = 3 },
    .{ .form = 3, .most = 2 },
};

/// Two experts at one rate. For gate and up, expert 0 gives each matrix its input, expert 1 swaps them on one.
pub const Experts = struct {
    shape: c.Shape,
    sides: usize,
    m: [2]ref.Matrix,
    x: [2][]u16,
    descs: [2]ref.Desc,

    pub fn init(a: Allocator, s: c.Shape, sides: usize, rate: u32, fill: g.Fill, rng: std.Random) !Experts {
        var p: Experts = .{ .shape = s, .sides = sides, .m = undefined, .x = undefined, .descs = undefined };
        for (&p.m, &p.x) |*m, *x| {
            m.* = try .init(a, s, rate, fill, rng);
            x.* = try a.alloc(u16, m.x.len);
            // the kernels read FP16 inputs, so the reference multiplies those
            for (x.*, m.x) |*bits, *v| {
                bits.* = ref.half(v.*);
                v.* = @as(f16, @bitCast(bits.*));
            }
        }
        const w = [2]u64{ 0, p.m[0].words.len };
        const sc = [2]u32{ 0, @intCast(p.m[0].scales.len) };
        const none: [3]u32 = @splat(0xffffffff);
        for (&p.descs, 0..) |*d, e| d.* = .{
            .words = .{ w[e], w[1 - e], w[e] },
            .scales = .{ sc[e], sc[1 - e], sc[e] },
            .su = none,
            .sv = none,
            .rates = @splat(@intCast(rate)),
            .flags = @intCast(e), // bit 0: gate and up share their rotated input
        };
        return p;
    }

    pub fn joined(p: *const Experts, a: Allocator, comptime field: []const u8) !@FieldType(ref.Matrix, field) {
        const both = [2]@FieldType(ref.Matrix, field){ @field(p.m[0], field), @field(p.m[1], field) };
        return std.mem.concat(a, std.meta.Child(@FieldType(ref.Matrix, field)), &both);
    }

    /// Each side's rows with a block's sums in `acc`; `allow` gets each output's error bound.
    pub fn eval(p: *const Experts, a: Allocator, acc: c.Accum, order: g.Order, want: []f64, allow: ?[]f64) !void {
        const s = p.shape;
        const parts: usize = if (p.sides == 2) 8 else 6;
        const each = std.math.divCeil(usize, s.k / 128, parts) catch unreachable;
        const block = 16 + 2; // a sum's products, then two adds of four sums; exact on integers
        const fold = 1 + each + (parts - 1) + 1; // the scale's product, a part's blocks, the parts and two lanes
        // integers fill two blocks: the scale, those two, a part and the lanes round
        const e = ref.chain(if (p.m[0].exact) 5 else block + fold);
        var w: [2][]i8 = undefined;
        for (&w, &p.m) |*d, *m| d.* = try m.weights(a);
        defer for (w) |d| a.free(d);
        for (0..p.sides) |side| for (0..s.rows) |row| {
            const expert = expertOf(row);
            const at = side ^ expert;
            const x = p.m[if (side == 1 and expert == 0) 1 else 0].x[row * s.k ..][0..s.k];
            for (0..s.n) |i| {
                const o = (side * s.rows + row) * s.n + i;
                var mag: f64 = 0;
                want[o] = restore * p.m[at].sums(w[at], x, i, acc, order, &mag);
                if (allow) |l| l[o] = e * restore * mag + 0x1p-149;
            }
        };
    }
};

fn expertOf(row: usize) usize {
    var at: usize = 0;
    var i: usize = 0;
    while (true) : (i += 1) {
        at += runs[i % runs.len];
        if (row < at) return i % 2;
    }
}

/// Slots of [expert, first pair, pairs] with at most `limit` pairs, the rest all ones. Returns their number.
pub fn slots(rows: usize, limit: usize, out: []u32) u32 {
    @memset(out, 0xffffffff);
    var at: usize = 0;
    var i: usize = 0;
    var made: u32 = 0;
    while (at < rows) : (i += 1) {
        const end = @min(rows, at + runs[i % runs.len]);
        while (at < end) : (made += 1) {
            const n = @min(limit, end - at);
            out[made * 3 ..][0..3].* = .{ @intCast(expertOf(at)), @intCast(at), @intCast(n) };
            at += n;
        }
    }
    return made;
}

test "ling tfq6 experts: every slot size a form takes is there, and each pair is in one slot of its expert" {
    var all: [all_runs * 3]u32 = undefined;
    for (sets) |set| {
        const n = slots(all_runs, set.most, &all);
        var next: u32 = 0;
        var seen: [8]bool = @splat(false);
        for (0..n) |i| {
            const s = all[i * 3 ..][0..3];
            try std.testing.expectEqual(next, s[1]);
            for (s[1]..s[1] + s[2]) |row| try std.testing.expectEqual(@as(usize, s[0]), expertOf(row));
            next += s[2];
            seen[s[2]] = true;
        }
        try std.testing.expectEqual(@as(u32, all_runs), next);
        for (seen[1..], 1..) |x, size| try std.testing.expectEqual(size <= set.most, x);
    }
}

test "ling tfq6 experts: stress inputs keep FP32 sums in their bounds and FP16 and BF16 ones 100 times out" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var prng = std.Random.DefaultPrng.init(4);
    const s: c.Shape = .{ .rows = 2, .n = 128, .k = 512 };
    for ([_]usize{ 2, 1 }) |sides| for (0..rates) |i| {
        const p = try Experts.init(a, s, sides, @intCast(ref.first_rate + i), .stress, prng.random());
        const n = sides * s.rows * s.n;
        const buf = try a.alloc(f64, 3 * n);
        try p.eval(a, .none, .sequential, buf[0..n], buf[n..][0..n]);
        for ([_]c.Accum{ .f32, .f16, .bf16 }) |acc| for ([_]g.Order{ .sequential, .pairwise, .strided }) |order| {
            try p.eval(a, acc, order, buf[2 * n ..], null);
            var worst: f64 = 0;
            for (buf[2 * n ..], buf[0..n], buf[n..][0..n]) |got, want, l| worst = @max(worst, if (std.math.isFinite(got)) @abs(got - want) / l else std.math.inf(f64));
            try std.testing.expect(if (acc == .f32) worst <= 1 else worst >= 100);
        };
    };
}
