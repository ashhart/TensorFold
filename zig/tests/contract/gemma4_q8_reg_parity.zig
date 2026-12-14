//! Gemma 4's 8-bit g64 reg lane against the row path on the host: the same codes, scales, biases, sums and slots.
const std = @import("std");
const tf = @import("tensorfold");
const ks = @import("kernel_sources");
const c = @import("contract").spec;
const lane = tf.lane_projection;

const n = 96;
const k = 256;
const rows = 16;
const ng = k / 64;

/// One MLX 8-bit g64 linear as the checkpoint stores it, and 16 input rows; every sum below is exact in fp32.
const Fixture = struct {
    words: [n * k / 4]u32,
    scales: [n * ng]u16,
    biases: [n * ng]u16,
    x: [rows * k]u16,

    fn init(seed: u64) Fixture {
        var prng: std.Random.DefaultPrng = .init(seed);
        const r = prng.random();
        var f: Fixture = undefined;
        for (&f.words) |*w| w.* = r.int(u32); // every byte is a code, 0 to 255
        const s = [_]f32{ 0.25, -0.25, 0.5, -0.5, 1, -1, 2, -2 };
        const b = [_]f32{ 0.125, -0.125, 1, -1, 4, -4, 0, 0.5 };
        for (&f.scales) |*v| v.* = c.toBf16(s[r.uintLessThan(usize, s.len)]);
        for (&f.biases) |*v| v.* = c.toBf16(b[r.uintLessThan(usize, b.len)]);
        for (&f.x) |*v| v.* = c.toBf16(@floatFromInt(r.intRangeAtMost(i32, -8, 8)));
        return f;
    }

    /// Group g's input sum for row m, as the sums pass hands it to either path.
    fn sum(f: *const Fixture, m: usize, g: usize) f32 {
        var s: f32 = 0;
        for (0..64) |j| s += c.fromBf16(f.x[m * k + g * 64 + j]);
        return s;
    }
};

/// The row path: code j of row `col` is byte j of that row's stored words; scale and bias are [col][group].
fn rowPath(f: *const Fixture, y: *[rows * n]u16) void {
    for (0..rows) |m| for (0..n) |col| {
        var acc: f32 = 0;
        for (0..ng) |g| {
            var dot: f32 = 0;
            for (0..64) |j| {
                const at = g * 64 + j;
                const code: f32 = @floatFromInt((f.words[col * (k / 4) + at / 4] >> @intCast(8 * (at % 4))) & 0xff);
                dot += c.fromBf16(f.x[m * k + at]) * code;
            }
            acc += c.fromBf16(f.scales[col * ng + g]) * dot + c.fromBf16(f.biases[col * ng + g]) * f.sum(m, g);
        }
        y[m * n + col] = c.toBf16(acc);
    };
}

const Plant = enum { none, tile_order, stride_64 };

/// tf_lane_reg at TF_BITS 8 (gemma4/lane_projection.metal), line for line: fetch, unpack, product, two FMAs, store.
fn regLane(f: *const Fixture, y: *[rows * n]u16, written: *[rows * n]u8, plant: Plant) !void {
    const l = lane.Layout{ .n = n, .k = k, .format = .{ .bits = 8, .group = 64 }, .reg = true, .precompute_sums = true };
    var w: [n * k / 4]u32 = undefined;
    var sb: [n * ng * 2]u16 = undefined;
    try lane.pack(l, &f.words, &f.scales, &f.biases, &w, &sb);
    if (plant != .tile_order) try lane.regOrder8(&w, n, k); // tf_lane_order_q8's CPU twin
    const stride: usize = if (plant == .stride_64) 64 else 128; // TF_REG_STRIDE, in uint4
    for (0..n / 32) |tile| {
        const wt = w[tile * ng * 512 ..];
        var acc: [32][16]f32 = @splat(@splat(0));
        for (0..ng) |g| {
            const wg = wt[g * stride * 4 ..];
            // Right input: lane L's register 16 kc + 4 nj + e is code 4(L&1) + 8(L>>3&1) + 16 kc + e of column nj's.
            var codes: [64][32]f32 = undefined;
            for (0..32) |ln| {
                var reg: [64]f32 = undefined;
                for (0..8) |wi| {
                    const e = 16 * (wi & 1) + 2 * (wi >> 1);
                    const a = wg[((wi >> 1) * 32 + ln) * 4 + 2 * (wi & 1)];
                    const d = wg[((wi >> 1) * 32 + ln) * 4 + 2 * (wi & 1) + 1];
                    for ([2]u32{ a, d }, [2]usize{ e, e + 8 }) |word, at| {
                        reg[2 * at] = @floatFromInt(word & 0xff);
                        reg[2 * at + 1] = @floatFromInt((word >> 8) & 0xff);
                        reg[2 * at + 2] = @floatFromInt((word >> 16) & 0xff);
                        reg[2 * at + 3] = @floatFromInt((word >> 24) & 0xff);
                    }
                }
                for (reg, 0..) |v, i| {
                    const code = 4 * (ln & 1) + 8 * ((ln >> 3) & 1) + 16 * (i >> 4) + (i & 3);
                    codes[code][((ln >> 1) & 3) + 4 * ((ln >> 4) & 1) + 8 * ((i >> 2) & 3)] = v;
                }
            }
            for (0..32) |ln| {
                const nb = 4 * (ln & 1) + 8 * ((ln >> 3) & 1);
                const mb = ((ln >> 1) & 3) + 4 * ((ln >> 4) & 1);
                for (0..16) |i| {
                    const m = mb + 8 * ((i >> 2) & 1);
                    const col = nb + 16 * (i >> 3) + (i & 3);
                    var p: f32 = 0;
                    for (0..64) |j| p += c.fromBf16(f.x[m * k + g * 64 + j]) * codes[j][col];
                    const q = (g * n + tile * 32 + col) * 2; // sbv[(g N + n) / 4][j]: scale low, bias high
                    acc[ln][i] = @mulAdd(f32, c.fromBf16(sb[q]), p, @mulAdd(f32, c.fromBf16(sb[q + 1]), f.sum(m, g), acc[ln][i]));
                }
            }
        }
        for (0..32) |ln| for (0..16) |i| {
            const m = ((ln >> 1) & 3) + 4 * ((ln >> 4) & 1) + 8 * ((i >> 2) & 1);
            const col = tile * 32 + 4 * (ln & 1) + 8 * ((ln >> 3) & 1) + 16 * (i >> 3) + (i & 3);
            y[m * n + col] = c.toBf16(acc[ln][i]);
            written[m * n + col] += 1;
        };
    }
}

fn squeezed(a: std.mem.Allocator, text: []const u8) ![]u8 {
    return std.mem.replaceOwned(u8, a, text, " ", "");
}

test "gemma4 q8 reg lane: the host model gives the row path's bytes, and wrong order or stride does not" {
    for ([_]u64{ 0x6687, 0x51a7e, 3 }) |seed| {
        const f = Fixture.init(seed);
        var row: [rows * n]u16 = undefined;
        rowPath(&f, &row);
        var reg: [rows * n]u16 = undefined;
        var written: [rows * n]u8 = @splat(0);
        try regLane(&f, &reg, &written, .none);
        try std.testing.expectEqualSlices(u16, &row, &reg);
        for (written) |times| try std.testing.expectEqual(@as(u8, 1), times); // every output slot, once
        for ([_]Plant{ .tile_order, .stride_64 }) |plant| {
            written = @splat(0);
            try regLane(&f, &reg, &written, plant);
            try std.testing.expect(!std.mem.eql(u16, &row, &reg));
        }
    }
}

test "gemma4 q8 reg lane: the kernel text is the modelled one and the core lane's own q8 unpack" {
    const a = std.testing.allocator;
    const family = tf.gemma4.contracts;
    const v = family.Variant{ .name = "gemma4 12b q8 reg", .geo = family.entries[6].geo, .kind = 1, .n = 3840, .k = 3840, .bits = 8, .q8_reg = true };
    const text = try family.fused.source(a, v.layout());
    defer a.free(text);
    const gemma = try squeezed(a, text);
    defer a.free(gemma);
    const core = try squeezed(a, ks.core_lane_projection);
    defer a.free(core);
    const both = [_][]const u8{
        "constant constexpr int TF_REG_STRIDE = 128;",
        "wg[lane], wg[32 + lane], wg[64 + lane], wg[96 + lane]",
        "const uint a = cur.w[w >> 1][2 * (w & 1)], c = cur.w[w >> 1][2 * (w & 1) + 1];",
        "b2[e] = as_type<half2>((a & 0xFFu) | ((a << 8) & 0x00FF0000u) | 0x64006400u) - bias;",
        "b2[e + 1] = as_type<half2>(((a >> 16) & 0xFFu) | ((a >> 8) & 0x00FF0000u) | 0x64006400u) - bias;",
        "b2[e + 8] = as_type<half2>((c & 0xFFu) | ((c << 8) & 0x00FF0000u) | 0x64006400u) - bias;",
        "b2[e + 9] = as_type<half2>(((c >> 16) & 0xFFu) | ((c >> 8) & 0x00FF0000u) | 0x64006400u) - bias;",
        "C[j] = fma(s0, P[j], fma(b0, cur.x0, C[j]));",
        "C[12 + j] = fma(s1, P[12 + j], fma(b1, cur.x1, C[12 + j]));",
        "const int m = mb + 8 * ((i >> 2) & 1), n = n0 + nb + 16 * (i >> 3) + (i & 3);",
    };
    for (both) |line| {
        const want = try squeezed(a, line);
        defer a.free(want);
        try std.testing.expect(std.mem.indexOf(u8, gemma, want) != null);
        try std.testing.expect(std.mem.indexOf(u8, core, want) != null);
    }
    // tf_lane_order_q8 moves the words regOrder8 moves.
    for ([_][]const u8{
        "const uint col = ((lane >> 1) & 3u) + 4u * ((lane >> 4) & 1u) + 8u * (w >> 1);",
        "const uint first = 2u * (((lane >> 3) & 1u) + 4u * (w & 1u)) + (lane & 1u);",
        "b[(q * 32u + lane) * 4u + j] = tiled[col * 16u + first];",
        "b[(q * 32u + lane) * 4u + j + 1u] = tiled[col * 16u + first + 4u];",
    }) |line| try std.testing.expect(std.mem.indexOf(u8, ks.core_lane_order, line) != null);
}
