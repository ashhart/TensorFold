// Host-only rope/SDPA contract vs f64; fixture caps at 8 keys; shader SDPA uses 256 lanes and the 8192-key ceiling.
const std = @import("std");
const contract = @import("contract");
const c = contract.spec;
pub const fx = @import("stage3_fixture.zig");
const sources = @import("attention_sources");

pub const Report = fx.Report;

// The reduction geometry the depth derivation names, pinned to the shader source by the tests below.
pub const lanes: u64 = 256; // softmax threads: s_tree's width
pub const tree_levels: u64 = 8; // log2(lanes) binary-tree levels
pub const dot_terms: u64 = fx.head_dim; // 256 ascending-d score FMAs
pub const key_tile: u64 = 16; // 16-key output tiles / load batches
pub const key_stride: u64 = 1024; // threads striding the score scan
pub const max_visible_keys: u64 = 8192; // the arm's ceiling: attendPlan refuses past it
pub const shared_stream_keys: u64 = 7168; // kStreamKeys: the shared-memory stream; totals past it ride the f32 stream

// For n keys, denominator depth is ceil(n/256)+8: 256 lanes, 8 tree levels, and 36 at n=7168.
pub fn softmaxDepth(n: u64) u64 {
    return (n + lanes - 1) / lanes + tree_levels;
}

/// The output accumulation's depth: sequential over the n visible keys.
pub fn outputDepth(n: u64) u64 {
    return n;
}

fn rel(depth: f64) f64 {
    const u: f64 = 0x1p-24;
    return depth * u / (1 - depth * u);
}

/// The reference walk's magnitudes for one case, at the shader's own scales.
pub const Mags = struct {
    /// max over keys of sum_d |alpha*q_d*k_d|: the score dot's term scale.
    terms: f64 = 0,
    /// max |score|: exp's argument is |s - max| <= 2*score.
    score: f64 = 0,
    /// max |value|: probs sum to 1, so the output term scale is this.
    value: f64 = 0,
};

// Bound each output by per-stage depths/scales, two f32 exp ulps, and one RNE bf16 store (2^-8).
pub fn sdpaBound(n: u64, m: Mags, want: f64) f64 {
    const u: f64 = 0x1p-24;
    const dot = rel(dot_terms) * m.terms; // score dot depth 256
    const arg = dot + u * 2 * m.score; // s - max: subtraction at |arg| <= 2S
    const e_rel = arg + 2 * u; // exp's own f32 error, two ops
    const den_rel = rel(@floatFromInt(softmaxDepth(n))) + e_rel; // chain + tree, NOT n
    const prob_rel = e_rel + den_rel + u; // p = e * (1/D): one multiply
    const work = prob_rel * m.value + rel(@floatFromInt(outputDepth(n))) * m.value;
    return work + 0x1p-8 * (@abs(want) + work) + 0x1p-133;
}

// Same stage bound for f32 output (sdpa_rows_f32q): f32 store rounding replaces the 2^-8 bf16 store term.
pub fn sdpaBoundF32(n: u64, m: Mags, want: f64) f64 {
    const u: f64 = 0x1p-24;
    const dot = rel(dot_terms) * m.terms;
    const arg = dot + u * 2 * m.score;
    const e_rel = arg + 2 * u;
    const den_rel = rel(@floatFromInt(softmaxDepth(n))) + e_rel;
    const prob_rel = e_rel + den_rel + u;
    const work = prob_rel * m.value + rel(@floatFromInt(outputDepth(n))) * m.value;
    return work + u * (@abs(want) + work) + 0x1p-149;
}

pub const SdpaCase = struct { name: []const u8, rows: u64, prefix: u64 };

// Capacity covers prefix + rows and rejects totals above max_visible_keys.
pub fn capacityOf(case: SdpaCase) u64 {
    return case.prefix + case.rows;
}

/// One row's visible key count: the causal bound, prefix + r + 1.
pub fn visibleKeys(case: SdpaCase, r: u64) u64 {
    return case.prefix + r + 1;
}

// Cases test n=1,15/16/17,255/256/257,1023/1024/1025,7167/7168,7169/8192 and rows 17/32/64 at 1024/7168/8192.
pub const served_cases = [_]SdpaCase{
    .{ .name = "decode n=1", .rows = 1, .prefix = 0 },
    .{ .name = "decode n=16 tile", .rows = 1, .prefix = 15 },
    .{ .name = "decode n=17 tile+1", .rows = 1, .prefix = 16 },
    .{ .name = "decode n=255 scan", .rows = 1, .prefix = 254 },
    .{ .name = "decode n=256 scan", .rows = 1, .prefix = 255 },
    .{ .name = "decode n=257 scan+1", .rows = 1, .prefix = 256 },
    .{ .name = "decode n=1024 stride", .rows = 1, .prefix = 1023 },
    .{ .name = "decode n=1025 stride+1", .rows = 1, .prefix = 1024 },
    .{ .name = "decode n=7167 stream-1", .rows = 1, .prefix = 7166 },
    .{ .name = "decode n=7168 stream", .rows = 1, .prefix = 7167 },
    .{ .name = "decode n=7169 long stream", .rows = 1, .prefix = 7168 },
    .{ .name = "decode n=8192 long stream", .rows = 1, .prefix = 8191 },
    .{ .name = "prefill rows64 n1..64", .rows = 64, .prefix = 0 },
    .{ .name = "prefill rows17 across 1024", .rows = 17, .prefix = 1007 },
    .{ .name = "prefill rows64 to 7168", .rows = 64, .prefix = 7104 },
    .{ .name = "prefill rows64 to 8192", .rows = 64, .prefix = 8128 },
};

/// A tiled prefill case with non-finite V planted from `poison_from` on: rows whose window ends before it stay finite.
pub const TileCase = struct {
    name: []const u8,
    rows: u64,
    prefix: u64,
    capacity: u64,
    poison_from: u64,
    zero_qk: bool = false, // the review's repro: zero Q/K, V0 = 1, V1 = NaN, row 0 exactly 1.0
};

// Plants sit past row 0's bound but inside the loaded chunk the PV tile reads; poison cycles NaN, +inf, -inf.
pub const tile_cases = [_]TileCase{
    .{ .name = "tile 2 rows V1 NaN", .rows = 2, .prefix = 0, .capacity = 2, .poison_from = 1, .zero_qk = true },
    .{ .name = "tile 17 rows poison tail", .rows = 17, .prefix = 5, .capacity = 100, .poison_from = 19 },
    .{ .name = "tile 64 rows poison second half", .rows = 64, .prefix = 0, .capacity = 80, .poison_from = 32 },
};

/// 1-row decodes at the 512 routing threshold: byte-identical outputs; 496 is the 16-aligned control.
pub const route_keys = [_]u64{ 496, 508, 510, 511, 512, 513, 514, 1024, 1025, 2048 };

/// Probes past the shared stream (7168): byte-compare both paths' probability arrays.
pub const probe_keys = [_]u64{ 256, 511, 513, 1025, 7200, 7201, 7205 };
/// The first four keys carry the served-token check: 256 is the default decode window, 511/513/1025 the routing boundaries.

/// Rows 0..finiteRows-1 see only finite V; later rows legitimately read the plants and may go non-finite.
pub fn finiteRows(case: TileCase) u64 {
    return case.poison_from - case.prefix;
}

// Attend f64 dots/max/softmax/output for n=prefix+r+1 in (kv_head,capacity,head_dim); matches fx.Attend.init order.
pub fn attendRef(
    a: std.mem.Allocator,
    q_bits: []const u16,
    keys: []const u16,
    values: []const u16,
    case: SdpaCase,
    capacity: u64,
    mags: *Mags,
    want: []f64,
    visible: []usize,
) !void {
    const row_elems: usize = @intCast(fx.heads * fx.head_dim);
    const cap: usize = @intCast(capacity);
    const kh_span: usize = @intCast(fx.heads / fx.kv_heads); // repeats: 8/2
    // Per-(row, head) score scratch; capacity <= 8192 (attendPlan's bound).
    const scores = try a.alloc(f64, cap);
    defer a.free(scores);
    for (0..@intCast(case.rows)) |r| {
        const n: usize = @intCast(visibleKeys(case, @intCast(r)));
        visible[r] = n;
        for (0..@intCast(fx.heads)) |h| {
            const kh = h / kh_span;
            const qrow = q_bits[r * row_elems + h * @as(usize, @intCast(fx.head_dim)) ..][0..@intCast(fx.head_dim)];
            var m: f64 = -std.math.floatMax(f64);
            for (0..n) |j| {
                const kbase = (kh * cap + j) * @as(usize, @intCast(fx.head_dim));
                var dot: f64 = 0;
                var terms: f64 = 0;
                for (0..@intCast(fx.head_dim)) |d| {
                    const qv = c.fromBf16(qrow[d]);
                    const kv = c.fromBf16(keys[kbase + d]);
                    dot += qv * kv;
                    terms += @abs(qv) * @abs(kv);
                }
                scores[j] = dot * fx.scale;
                mags.terms = @max(mags.terms, terms * fx.scale);
                m = @max(m, scores[j]);
                mags.score = @max(mags.score, @abs(scores[j]));
            }
            var denom: f64 = 0;
            for (scores[0..n]) |s| denom += @exp(s - m);
            for (0..@intCast(fx.head_dim)) |d| {
                if (n == 1) {
                    const vbase = (kh * cap) * @as(usize, @intCast(fx.head_dim));
                    want[r * row_elems + h * @as(usize, @intCast(fx.head_dim)) + d] = c.fromBf16(values[vbase + d]);
                    continue;
                }
                var acc: f64 = 0;
                for (0..n) |j| {
                    const vbase = (kh * cap + j) * @as(usize, @intCast(fx.head_dim));
                    acc += (@exp(scores[j] - m) / denom) * c.fromBf16(values[vbase + d]);
                }
                want[r * row_elems + h * @as(usize, @intCast(fx.head_dim)) + d] = acc;
            }
        }
    }
}

// Causal SDPA compares GPU bits to f64 references; n=1 preserves V bits, and finite wants require finite outputs.
pub const Sdpa = struct {
    a: std.mem.Allocator,
    case: SdpaCase,
    capacity: u64,
    q_bits: []u16,
    k_bits: []u16,
    v_bits: []u16,
    want: []f64,
    visible: []usize,
    mags: Mags,

    pub fn init(a: std.mem.Allocator, case: SdpaCase, seed: u64) !Sdpa {
        const capacity = capacityOf(case);
        const q_elems: usize = @intCast(case.rows * fx.heads * fx.head_dim);
        const cache_elems: usize = @intCast(fx.kv_heads * capacity * fx.head_dim);
        const q_bits = try a.alloc(u16, q_elems);
        errdefer a.free(q_bits);
        const k_bits = try a.alloc(u16, cache_elems);
        errdefer a.free(k_bits);
        const v_bits = try a.alloc(u16, cache_elems);
        errdefer a.free(v_bits);
        const want = try a.alloc(f64, q_elems);
        errdefer a.free(want);
        const visible = try a.alloc(usize, @intCast(case.rows));
        errdefer a.free(visible);
        var prng = std.Random.DefaultPrng.init(seed);
        const rng = prng.random();
        for (q_bits) |*x| x.* = fx.sampleDyadic(rng, -5, 3);
        for (k_bits) |*x| x.* = fx.sampleDyadic(rng, -5, 3);
        for (v_bits) |*x| x.* = fx.sampleDyadic(rng, -5, 3);
        if (case.prefix == 0) {
            const cap_u: usize = @intCast(capacity);
            const dim_u: usize = @intCast(fx.head_dim);
            for (0..@intCast(fx.kv_heads)) |kh| {
                const base = kh * cap_u * dim_u;
                v_bits[base + 0] = 0x8000;
                v_bits[base + 1] = 0x0001;
                v_bits[base + 2] = 0x8001;
            }
        }
        var f: Sdpa = .{
            .a = a,
            .case = case,
            .capacity = capacity,
            .q_bits = q_bits,
            .k_bits = k_bits,
            .v_bits = v_bits,
            .want = want,
            .visible = visible,
            .mags = .{},
        };
        for (f.v_bits) |bits| f.mags.value = @max(f.mags.value, @abs(c.fromBf16(bits)));
        try attendRef(a, f.q_bits, f.k_bits, f.v_bits, case, capacity, &f.mags, f.want, f.visible);
        return f;
    }

    pub fn deinit(f: Sdpa) void {
        f.a.free(f.q_bits);
        f.a.free(f.k_bits);
        f.a.free(f.v_bits);
        f.a.free(f.want);
        f.a.free(f.visible);
    }

    // Check outputs against row bounds; single-key rows preserve V bits, and finite references require finite outputs.
    pub fn check(f: Sdpa, bits: []const u16) !Report {
        var r: Report = .{};
        const row_elems: usize = @intCast(fx.heads * fx.head_dim);
        const kh_span: usize = @intCast(fx.heads / fx.kv_heads);
        for (0..@intCast(f.case.rows)) |row| {
            const n = f.visible[row];
            for (0..@intCast(fx.heads)) |h| {
                for (0..@intCast(fx.head_dim)) |d| {
                    const i = row * row_elems + h * @as(usize, @intCast(fx.head_dim)) + d;
                    const got = c.fromBf16(bits[i]);
                    if (!std.math.isFinite(got)) return error.NonFiniteOutput;
                    const w = f.want[i];
                    const bound = sdpaBound(n, f.mags, w);
                    const dist = @abs(got - w);
                    if (dist > bound) return error.OverBound;
                    const ratio = dist / bound;
                    if (ratio > r.worst) r = .{ .worst = ratio, .where = i };
                    if (n == 1) {
                        const vb = f.v_bits[(h / kh_span) * @as(usize, @intCast(f.capacity)) * @as(usize, @intCast(fx.head_dim)) + d];
                        if (bits[i] != vb) return error.SingleKeyNotTransport;
                    }
                }
            }
        }
        return r;
    }

    // Check f32 outputs from sdpa_rows_f32q against f64 bounds; single-key rows preserve exact widened V bits.
    pub fn checkF32(f: Sdpa, bits: []const u32) !Report {
        var r: Report = .{};
        const row_elems: usize = @intCast(fx.heads * fx.head_dim);
        const kh_span: usize = @intCast(fx.heads / fx.kv_heads);
        for (0..@intCast(f.case.rows)) |row| {
            const n = f.visible[row];
            for (0..@intCast(fx.heads)) |h| {
                for (0..@intCast(fx.head_dim)) |d| {
                    const i = row * row_elems + h * @as(usize, @intCast(fx.head_dim)) + d;
                    const got: f64 = @as(f32, @bitCast(bits[i]));
                    if (!std.math.isFinite(got)) return error.NonFiniteOutput;
                    const w = f.want[i];
                    const bound = sdpaBoundF32(n, f.mags, w);
                    const dist = @abs(got - w);
                    if (dist > bound) return error.OverBound;
                    const ratio = dist / bound;
                    if (ratio > r.worst) r = .{ .worst = ratio, .where = i };
                    if (n == 1) {
                        const vb = f.v_bits[(h / kh_span) * @as(usize, @intCast(f.capacity)) * @as(usize, @intCast(fx.head_dim)) + d];
                        if (bits[i] != (@as(u32, vb) << 16)) return error.SingleKeyNotTransport;
                    }
                }
            }
        }
        return r;
    }
};

/// Native SDPA must match the composed Vulkan SDPA baseline byte for byte at every served shape.
pub fn checkBaseline(got: []const u16, baseline: []const u16) !void {
    if (got.len != baseline.len) return error.BaselineLengthMismatch;
    if (std.mem.indexOfDiff(u16, got, baseline) != null) return error.BaselineMismatch;
}

/// Native sdpa_rows_f32q must match the f32 composed Vulkan SDPA baseline byte for byte at every served shape.
pub fn checkBaselineF32(got: []const u32, baseline: []const u32) !void {
    if (got.len != baseline.len) return error.BaselineLengthMismatch;
    if (std.mem.indexOfDiff(u32, got, baseline) != null) return error.BaselineMismatch;
}

const testing = std.testing;

test "softmax depth is the shader's chain plus tree, never the plain key sum" {
    // One strided pass per lane + 8 tree levels at and under one full scan.
    try testing.expectEqual(@as(u64, 9), softmaxDepth(1));
    try testing.expectEqual(@as(u64, 9), softmaxDepth(255));
    try testing.expectEqual(@as(u64, 9), softmaxDepth(256));
    try testing.expectEqual(@as(u64, 10), softmaxDepth(257));
    try testing.expectEqual(@as(u64, 12), softmaxDepth(1024));
    try testing.expectEqual(@as(u64, 13), softmaxDepth(1025));
    try testing.expectEqual(@as(u64, 36), softmaxDepth(7168));
    try testing.expectEqual(@as(u64, 40), softmaxDepth(8192));
    // The point of the derivation: 40, not 8192.
    try testing.expect(softmaxDepth(max_visible_keys) < max_visible_keys / 100);
}

test "sdpaBound covers a planted wrong finite and grows with the honest depths" {
    const m: Mags = .{ .terms = 128, .score = 64, .value = 8 };
    const b1 = sdpaBound(1, m, 1);
    try testing.expect(b1 > 0);
    try testing.expect(sdpaBound(257, m, 1) > sdpaBound(256, m, 1)); // chain edge
    try testing.expect(sdpaBound(7168, m, 1) > sdpaBound(1025, m, 1)); // output depth
    try testing.expect(sdpaBound(8192, m, 1) > sdpaBound(7168, m, 1)); // output depth at the ceiling
    try testing.expect(sdpaBound(8192, m, 1) < 1 << 20); // 2^31 plants are refused
    try testing.expect(sdpaBound(1, .{}, 0) > 0); // finite on zeros
}

test "generalized reference equals the fixture's Attend element for element" {
    const a = testing.allocator;
    // Same shape family the fixture's [8]f64 score buffer allows.
    const case = SdpaCase{ .name = "fixture parity", .rows = 2, .prefix = 1 };
    const capacity = capacityOf(case);
    const row_elems: usize = @intCast(fx.heads * fx.head_dim);
    const cache_elems: usize = @intCast(fx.kv_heads * capacity * fx.head_dim);
    var prng = std.Random.DefaultPrng.init(0xc0ffee);
    const rng = prng.random();
    const q = try a.alloc(u16, case.rows * row_elems);
    defer a.free(q);
    const k = try a.alloc(u16, cache_elems);
    defer a.free(k);
    const v = try a.alloc(u16, cache_elems);
    defer a.free(v);
    for (q) |*x| x.* = fx.sampleDyadic(rng, -5, 3);
    for (k) |*x| x.* = fx.sampleDyadic(rng, -5, 3);
    for (v) |*x| x.* = fx.sampleDyadic(rng, -5, 3);
    const fixture = try fx.Attend.init(a, .{ .name = case.name, .rows = case.rows, .prefix = case.prefix, .capacity = capacity }, q, k, v, 0);
    defer fixture.deinit();
    const want = try a.alloc(f64, case.rows * row_elems);
    defer a.free(want);
    const visible = try a.alloc(usize, @intCast(case.rows));
    defer a.free(visible);
    var mags: Mags = .{};
    try attendRef(a, q, k, v, case, capacity, &mags, want, visible);
    try testing.expectEqualSlices(f64, fixture.want, want);
    for (0..case.rows) |r| try testing.expectEqual(@as(usize, @intCast(visibleKeys(case, @intCast(r)))), visible[r]);
}

test "served cases stay inside the engine's shapes and hit every reduction edge" {
    for (served_cases) |case| {
        try testing.expect(case.rows == 1 or case.rows <= 64); // decode rows 1, prefill <= max_prefill_rows (64)
        const capacity = capacityOf(case);
        try testing.expect(capacity <= max_visible_keys); // the arm's ceiling
        try testing.expectEqual(visibleKeys(case, case.rows - 1), capacity); // exact fit
        try testing.expect(visibleKeys(case, 0) >= 1);
    }
    // The named edges all appear as some decode case's single-row count.
    const decode_edges = [_]u64{ 1, 16, 17, 256, 257, 1024, 1025, 7168, 7169, 8192 };
    for (decode_edges) |n| {
        var found = false;
        for (served_cases) |case| {
            if (case.rows == 1 and visibleKeys(case, 0) == n) found = true;
        }
        try testing.expect(found); // every claimed edge is actually served
    }
    // Multi-row prefill crosses the 1024 stride and fills 7168 and 8192.
    try testing.expect(served_cases[13].prefix < key_stride and capacityOf(served_cases[13]) >= key_stride);
    try testing.expectEqual(max_visible_keys, capacityOf(served_cases[served_cases.len - 1]));
    var long_count: usize = 0;
    for (served_cases) |case| {
        if (capacityOf(case) > shared_stream_keys) long_count += 1;
    }
    try testing.expectEqual(@as(usize, 3), long_count); // the 7169/8192 decodes and the row-64 prefill to 8192 ride the long arm
}

test "tile poison cases plant past row 0, inside the chunk, with capacity room and a finite leading row" {
    for (tile_cases) |case| {
        try testing.expect(case.rows >= 2 and case.rows <= 64); // the tiled path serves rows 2..tile_max_rows
        const total = case.prefix + case.rows;
        try testing.expect(case.capacity >= total); // attendPlan's fit; the tail past total is never loaded
        try testing.expect(case.poison_from > case.prefix and case.poison_from < total); // future for row 0, loaded by the tile
        try testing.expect(finiteRows(case) >= 1); // a leading row must come out finite
    }
    try testing.expect(tile_cases[0].zero_qk); // the review's two-row repro is an explicit case
}

test "sdpa checkers accept the honest bf16 output and refuse planted ones" {
    const a = testing.allocator;
    const case = SdpaCase{ .name = "plants", .rows = 2, .prefix = 0 }; // row 0 sees exactly 1 key
    const f = try Sdpa.init(a, case, 0x5d1);
    defer f.deinit();
    const good = try a.alloc(u16, f.want.len);
    defer a.free(good);
    for (f.want, 0..) |w, i| good[i] = c.toBf16(@floatCast(w));
    const rep = try f.check(good); // the honest rounded output passes
    try testing.expect(rep.worst <= 1);
    // Single-key row: -0 (0x8000) and subnormal (0x0001) transport bit-for-bit; sign or flush drift is caught.
    try testing.expectEqual(@as(u16, 0x8000), f.v_bits[0]);
    try testing.expectEqual(@as(u16, 0x0001), f.v_bits[1]);
    try testing.expectEqual(f.v_bits[0], good[0]);
    try testing.expectEqual(f.v_bits[1], good[1]);
    good[0] = 0x0000;
    try testing.expectError(error.SingleKeyNotTransport, f.check(good));
    good[0] = f.v_bits[0];
    good[1] = 0x0000;
    try testing.expectError(error.SingleKeyNotTransport, f.check(good));
    good[1] = f.v_bits[1];
    good[3] = 0x4f00; // 2^31: an absolutely wrong finite past any bound
    try testing.expectError(error.OverBound, f.check(good));
    good[3] = 0x7fc0;
    try testing.expectError(error.NonFiniteOutput, f.check(good));
    // an all-poison output (dead kernel) is refused
    const dead = try a.alloc(u16, f.want.len);
    defer a.free(dead);
    @memset(dead, fx.poison16);
    try testing.expectError(error.NonFiniteOutput, f.check(dead));
    // Byte-comparison against the composed Vulkan baseline rejects any single-bit drift.
    try checkBaseline(good, good);
    const drifted = try a.dupe(u16, good);
    defer a.free(drifted);
    drifted[0] ^= 1;
    try testing.expectError(error.BaselineMismatch, checkBaseline(good, drifted));
    try testing.expectError(error.BaselineLengthMismatch, checkBaseline(good, good[0 .. good.len - 1]));
    // F32 output checker and baseline parity behave identically for sdpa_rows_f32q.
    const good32 = try a.alloc(u32, f.want.len);
    defer a.free(good32);
    for (f.want, 0..) |w, i| good32[i] = @bitCast(@as(f32, @floatCast(w)));
    const rep32 = try f.checkF32(good32);
    try testing.expect(rep32.worst <= 1);
    try checkBaselineF32(good32, good32);
    good32[0] ^= 1;
    try testing.expectError(error.SingleKeyNotTransport, f.checkF32(good32));
    good32[0] = @as(u32, f.v_bits[0]) << 16;
    const drifted32 = try a.dupe(u32, good32);
    defer a.free(drifted32);
    drifted32[1] ^= 1;
    try testing.expectError(error.BaselineMismatch, checkBaselineF32(good32, drifted32));
}

test "depth derivation is pinned to the shader source this contract reads" {
    const src = sources.sdpa_decode_native;
    // 256-lane scan and the 8-level tree: the denominator's depth (gather covers levels 128..32, xor butterfly 16..1).
    try testing.expect(std.mem.indexOf(u8, src, "if (thread < 256u)") != null);
    try testing.expect(std.mem.indexOf(u8, src, "index = thread; index < key_end; index += 256u") != null);
    try testing.expect(std.mem.indexOf(u8, src, "red[thread + 128u]") != null);
    try testing.expect(std.mem.indexOf(u8, src, "for (uint stride = 16u; stride > 0u; stride >>= 1u)") != null);
    try testing.expect(std.mem.indexOf(u8, src, "subgroupShuffleXor") != null);
    // The output accumulation's depth: sequential over the visible keys.
    try testing.expect(std.mem.indexOf(u8, src, "key + 16u <= key_end; key += 16u") != null);
    // The causal multi-row bound the served shapes ride.
    try testing.expect(std.mem.indexOf(u8, src, "params.matrix_k - params.dims + row + 1u") != null);
    // The shared-memory bound that caps the served context.
    try testing.expect(std.mem.indexOf(u8, src, "kStreamKeys = 7168u") != null);
    // The long arm: binding 4 replaces the shared stream, one total_keys region per workgroup.
    try testing.expect(std.mem.indexOf(u8, src, "#define STREAM(i) s_stream[i]") != null);
    try testing.expect(std.mem.indexOf(u8, src, "#define STREAM(i) stream_data.values[stream_base + i]") != null);
    try testing.expect(std.mem.indexOf(u8, src, "coherent buffer Stream") != null);
    try testing.expect(std.mem.indexOf(u8, src, "gl_WorkGroupID.y * gl_NumWorkGroups.x + gl_WorkGroupID.x") != null);
    try testing.expect(std.mem.indexOf(u8, src, "memoryBarrierBuffer()") != null);
}
