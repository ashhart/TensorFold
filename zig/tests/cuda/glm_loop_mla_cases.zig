//! GLM-5.4 looped MLA cases for the host source run and the device check: seeded inputs, rows alone, chunks.
const std = @import("std");
const mla = @import("glm_cuda").loop_mla;

/// One launch's inputs, owned: the full banks, the rings, each row's query and picks.
pub const Case = struct {
    gpa: std.mem.Allocator,
    shape: mla.Shape,
    q_lat: []f32,
    q_rope: []f32,
    rows: []mla.Row,
    keys: []u32,
    nkeys: []u32,
    full: []u16,
    ring: []u16,

    pub fn deinit(c: *Case) void {
        inline for (.{ "q_lat", "q_rope", "rows", "keys", "nkeys", "full", "ring" }) |f| c.gpa.free(@field(c, f));
    }

    pub fn inputs(c: *const Case) mla.Inputs {
        return .{ .q_lat = c.q_lat, .q_rope = c.q_rope, .rows = c.rows, .keys = c.keys, .nkeys = c.nkeys, .full = c.full, .ring = c.ring };
    }

    /// Row `r` as a launch of its own: the same banks, its query, picks and count alone.
    pub fn alone(c: *const Case, r: u32) struct { mla.Inputs, mla.Shape } {
        var s = c.shape;
        s.rows = 1;
        const h: usize = s.heads;
        return .{ .{
            .q_lat = c.q_lat[r * h * mla.lat ..][0 .. h * mla.lat],
            .q_rope = c.q_rope[r * h * mla.rope ..][0 .. h * mla.rope],
            .rows = c.rows[r..][0..1],
            .keys = c.keys[@as(usize, r) * s.topk ..][0..s.topk],
            .nkeys = c.nkeys[r..][0..1],
            .full = c.full,
            .ring = c.ring,
        }, s };
    }
};

fn value(rng: std.Random, spread: f32) f32 {
    return mla.bf(mla.toBf16(rng.floatNorm(f32) * spread));
}

fn bf16Row(rng: std.Random, out: []u16) void {
    for (out) |*x| x.* = mla.toBf16(rng.floatNorm(f32));
}

/// Seeded inputs for `rows` (slot, position) of `shape`; each row picks min(want, pos + 1) distinct earlier keys.
pub fn make(gpa: std.mem.Allocator, seed: u64, shape: mla.Shape, slots: u32, rows: []const mla.Row, want: []const u32) !Case {
    var prng = std.Random.DefaultPrng.init(seed);
    const rng = prng.random();
    const n = rows.len;
    const h: usize = shape.heads;
    var c: Case = .{
        .gpa = gpa,
        .shape = shape,
        .q_lat = try gpa.alloc(f32, n * h * mla.lat),
        .q_rope = try gpa.alloc(f32, n * h * mla.rope),
        .rows = try gpa.dupe(mla.Row, rows),
        .keys = try gpa.alloc(u32, n * shape.topk),
        .nkeys = try gpa.alloc(u32, n),
        .full = try gpa.alloc(u16, @as(usize, slots) * shape.max_ctx * mla.width),
        .ring = try gpa.alloc(u16, @as(usize, slots) * @max(shape.ring_cap, 1) * mla.width),
    };
    for (c.q_lat) |*x| x.* = value(rng, 0.5);
    for (c.q_rope) |*x| x.* = value(rng, 0.5);
    bf16Row(rng, c.full);
    bf16Row(rng, c.ring);
    @memset(c.keys, 0);
    const order = try gpa.alloc(u32, shape.max_ctx);
    defer gpa.free(order);
    for (rows, want, 0..) |rm, w, r| {
        const live = rm.pos + 1;
        for (order[0..live], 0..) |*o, i| o.* = @intCast(i);
        rng.shuffle(u32, order[0..live]);
        c.nkeys[r] = @min(w, live, shape.topk);
        @memcpy(c.keys[r * shape.topk ..][0..c.nkeys[r]], order[0..c.nkeys[r]]);
    }
    return c;
}

/// A later pass's chunk of `chunk` rows of one sequence from `first`: its new key rows and the ring before them.
pub const Chunk = struct {
    case: Case,
    new_rows: []u16, // [chunk, width] bf16: the rows the chunk stores before it attends

    pub fn deinit(k: *Chunk) void {
        k.case.gpa.free(k.new_rows);
        k.case.deinit();
    }
};

/// Slot 0 of a ring that already holds the `ring_cap` positions before `first` (written as decode would).
pub fn chunk(gpa: std.mem.Allocator, seed: u64, shape: mla.Shape, first: u32, picks: u32) !Chunk {
    const rows = try gpa.alloc(mla.Row, shape.rows);
    defer gpa.free(rows);
    const want = try gpa.alloc(u32, shape.rows);
    defer gpa.free(want);
    for (rows, want, 0..) |*rm, *w, i| {
        rm.* = .{ .slot = 0, .pos = first + @as(u32, @intCast(i)) };
        w.* = picks + @as(u32, @intCast(i)) * 37;
    }
    var c = try make(gpa, seed, shape, 1, rows, want);
    errdefer c.deinit();
    var prng = std.Random.DefaultPrng.init(seed ^ 0x9e3779b97f4a7c15);
    const new_rows = try gpa.alloc(u16, @as(usize, shape.rows) * mla.width);
    bf16Row(prng.random(), new_rows);
    return .{ .case = c, .new_rows = new_rows };
}

/// The bytes of `out` as one slice, for whole-output comparisons.
pub fn bytes(out: []const f32) []const u8 {
    return std.mem.sliceAsBytes(out);
}
