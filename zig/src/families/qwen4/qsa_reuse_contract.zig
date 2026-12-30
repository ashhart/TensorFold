//! Exact Qwen4 MTP QSA reuse against the maintained fresh score and selector kernels.
const std = @import("std");
const ct = @import("core").contract;
const spec = ct.spec;
const gate = ct.gates;

pub const top = 512;
pub const ratio = 4;
pub const id_width = (top + 1) * ratio;
pub const query_count = 4 * 128;
pub const max_complete = 1048576 / ratio;
const Entry = struct { score: f32, block: usize };

fn before(_: void, a: Entry, b: Entry) bool {
    const an = std.math.isNan(a.score);
    const bn = std.math.isNan(b.score);
    const ab: u32 = @bitCast(a.score);
    const bb: u32 = @bitCast(b.score);
    const na = std.math.signbit(a.score);
    const nb = std.math.signbit(b.score);
    if (an or bn) {
        if (an and bn) {
            if (na != nb) return !na;
            const ap = ab & 0x7fffff;
            const bp = bb & 0x7fffff;
            if (ap != bp) return if (na) ap < bp else ap > bp;
        } else return if (an) !na else nb;
    } else {
        if (a.score != b.score) return a.score > b.score;
        if (na != nb) return !na;
    }
    return a.block < b.block;
}

pub const Fixture = struct {
    complete: usize,
    extra_complete: usize,
    tail: usize,
    hit_tail: usize,
    score_stride: usize,
    scores: []f32,
    query: []u16,
    query_first: []u16,
    query_last: []u16,
    query_multi: []u16,
    pooled: []u16,
    want: []i32,
    want_initial: []i32,
    want_next: []i32,
    valid_ids: usize,
    initial_valid_ids: usize,
    next_valid_ids: usize,

    pub fn make(a: std.mem.Allocator, shape: spec.Shape, fill: gate.Fill, seed: u64) !Fixture {
        if (shape.rows != 1 or shape.n <= top or shape.n > max_complete or shape.k >= ratio) return error.Qwen4QsaReuseShape;
        const complete = shape.n;
        const extra = if (complete < max_complete) complete + 1 else complete;
        const hit_tail = if (complete == max_complete) shape.k else if (shape.k < ratio - 1) shape.k + 1 else shape.k - 1;
        const f: Fixture = .{
            .complete = complete,
            .extra_complete = extra,
            .tail = shape.k,
            .hit_tail = hit_tail,
            .score_stride = extra,
            .scores = try a.alloc(f32, extra),
            .query = try a.alloc(u16, query_count),
            .query_first = try a.alloc(u16, query_count),
            .query_last = try a.alloc(u16, query_count),
            .query_multi = try a.alloc(u16, query_count),
            .pooled = try a.alloc(u16, extra * 128),
            .want = try a.alloc(i32, id_width),
            .want_initial = try a.alloc(i32, id_width),
            .want_next = try a.alloc(i32, id_width),
            .valid_ids = top * ratio + hit_tail,
            .initial_valid_ids = top * ratio + shape.k,
            .next_valid_ids = top * ratio + shape.k,
        };
        var random = std.Random.DefaultPrng.init(seed);
        @memset(f.query, spec.toBf16(1));
        for (0..extra) |block| {
            const tie = complete == 514 and shape.k == 1;
            const scalar: f32 = if (tie) 1 else @floatFromInt(random.random().uintLessThan(u32, 4096));
            const word: u16 = if (fill == .nonfinite) switch (block % 97) {
                0 => 0x7fc1,
                1 => 0x7f80,
                2 => 0xff80,
                else => spec.toBf16(scalar),
            } else spec.toBf16(scalar);
            @memset(f.pooled[block * 128 ..][0..128], word);
            // With an all-one query, QSA's score is a positive monotone scale of this value.
            // A NaN key maps to zero through the existing max-number ReLU in the score kernel.
            f.scores[block] = if (word == 0x7fc1 or word == 0xff80) 0 else spec.fromBf16(word);
        }
        @memcpy(f.query_first, f.query);
        @memcpy(f.query_last, f.query);
        @memcpy(f.query_multi, f.query);
        f.query_first[0] ^= 1;
        f.query_last[query_count - 1] ^= 1;
        f.query_multi[0] ^= 1;
        f.query_multi[query_count - 1] ^= 1;
        try expected(a, f.scores[0..complete], complete, shape.k, f.want_initial);
        try expected(a, f.scores[0..complete], complete, hit_tail, f.want);
        try expected(a, f.scores[0..extra], extra, shape.k, f.want_next);
        return f;
    }
};

/// Independent full ordering for the fixture's monotone QSA scores, including stable block ties.
pub fn expected(a: std.mem.Allocator, scores: []const f32, complete: usize, tail: usize, out: []i32) !void {
    if (complete <= top or tail >= ratio or scores.len < complete or out.len != id_width) return error.Qwen4QsaReuseShape;
    @memset(out, -1);
    const entries = try a.alloc(Entry, complete);
    defer a.free(entries);
    const selected = try a.alloc(bool, complete);
    defer a.free(selected);
    for (entries, scores[0..complete], 0..) |*entry, score, block| entry.* = .{ .score = score, .block = block };
    std.mem.sort(Entry, entries, {}, before);
    @memset(selected, false);
    for (entries[0..top]) |entry| selected[entry.block] = true;
    var at: usize = 0;
    for (selected, 0..) |yes, block| if (yes) {
        for (0..ratio) |j| {
            out[at] = @intCast(block * ratio + j);
            at += 1;
        }
    };
    for (complete * ratio..complete * ratio + tail) |token| {
        out[at] = @intCast(token);
        at += 1;
    }
}

pub fn Case(comptime contract: type, comptime B: type) type {
    const g = contract.gates;
    return struct {
        const Self = @This();
        a: std.mem.Allocator,
        rig: B.Rig,
        backend: B,
        label: [160]u8 = undefined,
        arena: ?std.heap.ArenaAllocator = null,
        fixture: Fixture = undefined,
        repeat: u32 = 0,
        pub fn deinit(s: *Self) void {
            s.rig.deinit();
            if (s.arena) |*arena| arena.deinit();
        }
        fn depth(_: spec.Shape) usize {
            return 0;
        }
        pub fn kernel(s: *Self) g.Kernel {
            return .{ .ctx = s, .vt = &vt, .control = if (s.backend.corrupt) .shapes else null, .spec = .{
                .name = if (s.backend.corrupt) "control: Qwen4 MTP QSA corrupted ordered ID" else std.fmt.bufPrint(&s.label, "{s} Qwen4 MTP QSA exact reuse", .{B.name}) catch unreachable,
                .replaces = "fresh four-head tiled scores and fn_qsa_select",
                .accum = .none,
                .out = .raw,
                .depth = depth,
                .nan = .{ .stated = "NaN and negative infinity contribute zero after ReLU. Positive infinity ranks first. Ties retain block order." },
                .tiles = .{ .{ .size = 1 }, .{ .size = 4096, .min = top + 1 }, .{ .size = 4 } },
                .served = B.served,
            } };
        }
        const vt = g.hooks(Self);
        pub fn prepare(s: *Self, requested: spec.Shape, fill: g.Fill, seed: u64) !bool {
            // Gate 1 asks for five rows. This launch has exactly one row, with all three
            // nonfinite classes planted in separate complete blocks of that row.
            var shape = requested;
            if (fill == .nonfinite) shape.rows = 1;
            if (shape.rows != 1 or shape.n <= top or shape.n > max_complete or shape.k >= ratio) return false;
            s.rig.reset();
            if (s.arena) |*arena| arena.deinit();
            s.arena = .init(s.a);
            s.repeat = 0;
            s.fixture = try Fixture.make(s.arena.?.allocator(), shape, fill, seed);
            try s.backend.bind(&s.rig, s.fixture);
            return true;
        }
        pub fn count(_: *Self) usize {
            return id_width;
        }
        pub fn run(s: *Self) !void {
            try s.backend.launch(&s.rig, s.fixture);
            s.repeat += 1;
        }
        pub fn reference(s: *Self, want: []f64, mag: []f64) !void {
            for (s.fixture.want, want, mag) |value, *w, *m| {
                w.* = @floatFromInt(value);
                m.* = 0;
            }
        }
        pub fn replaced(s: *Self) ![]const u8 {
            // Gate 3 compares bytes directly. Check the guard, miss path and independent oracle too.
            if (!try s.rig.intact() or !try s.backend.scoreChecks(&s.rig, s.fixture)) return error.QsaReuseMetadata;
            const ids = try s.rig.bytes(s.backend.fresh_hit_ids, id_width * @sizeOf(i32));
            if (!std.mem.eql(u8, ids, std.mem.sliceAsBytes(s.fixture.want))) return error.QsaFreshOrdering;
            return ids;
        }
        pub fn check(s: *Self, _: g.Gate) !?[]const u8 {
            if (!try s.rig.intact()) return "exact QSA reuse wrote outside a guarded buffer";
            const candidate = try s.rig.outputBytes();
            if (!std.mem.eql(u8, candidate, std.mem.sliceAsBytes(s.fixture.want))) return "reused ordered IDs, causal tail or untouched padding differ from the independent reference";
            if (!try s.backend.scoreChecks(&s.rig, s.fixture)) return "reuse hit, exact query guard, fresh score fallback or selector metadata differs";
            if (!s.backend.corrupt) {
                const overlap = try s.backend.approximateOverlapBlocks(&s.rig, s.fixture);
                std.debug.print("QSA_APPROX_OVERLAP context_tokens={d} blocks={d}/{d}\n", .{ s.fixture.complete * ratio + s.fixture.hit_tail, overlap, top });
            }
            return null;
        }
    };
}

test "Qwen4 MTP QSA reuse contract fixture: 16K tail change retains the same pooled selection" {
    const a = std.testing.allocator;
    var arena: std.heap.ArenaAllocator = .init(a);
    defer arena.deinit();
    const f = try Fixture.make(arena.allocator(), .{ .rows = 1, .n = 4096, .k = 0 }, .random, 0x6545);
    try std.testing.expectEqual(@as(usize, 1), f.hit_tail);
    try std.testing.expectEqual(@as(usize, 16384), f.complete * ratio + f.tail);
    try std.testing.expectEqual(f.initial_valid_ids, f.valid_ids - 1);
    try std.testing.expectEqual(@as(i32, 16384), f.want[f.valid_ids - 1]);
    try std.testing.expectEqual(@as(i32, -1), f.want[f.valid_ids]);
}
