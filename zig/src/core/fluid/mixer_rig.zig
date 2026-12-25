//! The fluid tests' pool, page bytes and toy forward. It reads planes alone, so every stack runs the same code.
const std = @import("std");
const kv = @import("../kv_pool.zig");
const mixers = @import("token_mixers.zig");
const state = mixers.state;
const skip = mixers.skip;
const Group = mixers.Group;
const Spec = mixers.TokenMixerSpec;
const Stream = state.Stream;
const gpa = std.testing.allocator;

pub const index: mixers.Dsa.Index = .{ .dim = 4, .block = 4 };
const gqa: Spec = .{ .gqa = .{ .kv_heads = 2, .head_dim = 3 } };
const mla: Spec = .{ .mla = .{ .latent = 5, .rope = 2 } };
const gdn: Spec = .{ .gdn = .{ .key_heads = 1, .value_heads = 2, .key_dim = 3, .value_dim = 2, .taps = 4 } };
const mamba: Spec = .{ .mamba = .{ .heads = 2, .head_dim = 2, .state_dim = 3, .groups = 1, .taps = 4 } };
const dsa: Spec = .{ .dsa = .{ .base = .{ .mla = .{ .latent = 5, .rope = 2 } }, .topk = 5, .index = index } };
const reuses: Spec = .{ .dsa = .{ .base = .{ .gqa = .{ .kv_heads = 2, .head_dim = 3 } }, .topk = 5, .index = null } };

/// Two sparse layers, each with index keys of its own.
pub const indexed: []const Group = &.{.{ .spec = dsa, .layers = 2 }};

/// Each mixer alone, then mixed stacks: recurrences beside rows, and layers that reuse another's picks.
pub const stacks = [_][]const Group{
    &.{.{ .spec = gqa, .layers = 2 }},
    &.{.{ .spec = mla, .layers = 2 }},
    &.{.{ .spec = gdn, .layers = 2 }},
    indexed,
    &.{ .{ .spec = gdn, .layers = 3 }, .{ .spec = gqa, .layers = 1 } },
    &.{ .{ .spec = dsa, .layers = 1 }, .{ .spec = reuses, .layers = 2 } },
    &.{.{ .spec = mamba, .layers = 2 }},
    &.{ .{ .spec = mamba, .layers = 3 }, .{ .spec = gqa, .layers = 1 } },
};

pub const Rig = struct {
    m: state.StateMap,
    pool: kv.Pool,
    memory: []u8,
    work: []u8, // the fixed block after each row of a window
    log: []u8,

    const window = 8;
    const total = 64;

    pub fn init(pool_gpa: std.mem.Allocator, stack: []const Group, page_tokens: u32) !Rig {
        var m = try state.StateMap.init(gpa, stack, page_tokens);
        errdefer m.deinit(gpa);
        const page = m.layout().pageBytes();
        var pool = try kv.Pool.init(pool_gpa, total, page);
        errdefer pool.deinit();
        var prng = std.Random.DefaultPrng.init(page_tokens);
        prng.random().shuffle(u32, pool.free); // a lease's ids are no run, so a table index used as an id shows
        const memory = try gpa.alloc(u8, @intCast(total * page));
        errdefer gpa.free(memory);
        @memset(memory, 0xa5);
        const work = try gpa.alloc(u8, window * m.fixed);
        errdefer gpa.free(work);
        return .{ .m = m, .pool = pool, .memory = memory, .work = work, .log = try gpa.alloc(u8, window * m.inputs) };
    }

    pub fn deinit(r: *Rig) void {
        if (!r.pool.idle()) @panic("a stream still holds pages");
        gpa.free(r.log);
        gpa.free(r.work);
        gpa.free(r.memory);
        r.pool.deinit();
        r.m.deinit(gpa);
    }

    pub fn mem(r: *Rig) state.Pages {
        return .{ .pool = &r.pool, .memory = r.memory };
    }

    /// A stream with no tokens yet, and pages promised for `tokens`.
    pub fn open(r: *Rig, tokens: u64) !Stream {
        var s: Stream = .{ .fixed = try gpa.alloc(u8, r.m.fixed) };
        errdefer gpa.free(s.fixed);
        @memset(s.fixed, 0);
        try r.pool.promise(&s.lease, r.m.pages(tokens));
        return s;
    }

    pub fn close(r: *Rig, s: *Stream) void {
        r.pool.finish(&s.lease);
        gpa.free(s.fixed);
    }

    /// Token `t` at row `at`, after row `prev`. All it writes follows from all it reads, so a wrong byte spreads.
    fn run(r: *Rig, s: *const Stream, fixed: []u8, t: u32, prev: ?u32, at: u32, log: []u8) void {
        var h = std.hash.Wyhash.init(t);
        h.update(fixed);
        if (prev) |p| {
            for (0..r.m.strips.len) |i| h.update(r.m.rowAt(r.mem(), s, i, p));
        }
        var prng = std.Random.DefaultPrng.init(h.final());
        for (0..r.m.strips.len) |i| prng.random().bytes(r.m.rowAt(r.mem(), s, i, at));
        prng.random().bytes(log);
        r.slide(fixed, log);
        r.fold(fixed, log);
    }

    fn slide(r: *const Rig, fixed: []u8, log: []const u8) void {
        var in: usize = 0;
        for (r.m.held) |h| {
            if (h.growth != .slide) continue;
            const row = h.bytes / h.rows;
            for (0..h.bytes - row) |i| fixed[h.off + i] = fixed[h.off + row + i];
            @memcpy(fixed[h.off + h.bytes - row ..][0..row], log[in..][0..row]);
            in += row;
        }
    }

    /// An FP32 recurrence: every token rounds, so both the order and the starting state show in the bits.
    fn fold(r: *const Rig, fixed: []u8, log: []const u8) void {
        for (r.m.held) |h| {
            if (h.growth != .fold) continue;
            for (0..h.bytes / 4) |i| {
                const cell = fixed[h.off + 4 * i ..][0..4];
                const was: f32 = @bitCast(std.mem.readInt(u32, cell, .little));
                const in: f32 = @floatFromInt(log[i % log.len]);
                std.mem.writeInt(u32, cell, @bitCast(was * 0.7 + in), .little);
            }
        }
    }

    /// `tokens` one by one, each committed as it runs: the reference every other path must equal.
    pub fn serial(r: *Rig, s: *Stream, tokens: []const u32) !void {
        for (tokens) |t| {
            try r.pool.cover(&s.lease, r.m.pages(s.length + 1), null);
            r.run(s, s.fixed, t, if (s.length > 0) s.length - 1 else null, s.length, r.log[0..r.m.inputs]);
            s.length += 1;
        }
    }

    /// A verify window of `tokens`, row i after row `parents[i]` (null: the committed state), then `path` kept.
    pub fn verify(r: *Rig, s: *Stream, tokens: []const u32, parents: []const ?u32, path: []const u32) !void {
        const n: u32 = @intCast(tokens.len);
        const each = r.m.inputs;
        try r.pool.cover(&s.lease, r.m.pages(s.length + n), null);
        for (tokens, parents, 0..) |t, parent, i| {
            const own = r.work[i * r.m.fixed ..][0..r.m.fixed];
            @memcpy(own, if (parent) |p| r.work[p * r.m.fixed ..][0..r.m.fixed] else s.fixed);
            const prev: ?u32 = if (parent) |p| s.length + p else if (s.length > 0) s.length - 1 else null;
            r.run(s, own, t, prev, s.length + @as(u32, @intCast(i)), r.log[i * each ..][0..each]);
        }
        try r.m.rollback(r.mem(), s, .{ .rows = n, .log = r.log[0 .. n * each] }, path);
        for (path) |p| r.fold(s.fixed, r.log[p * each ..][0..each]);
    }

    pub fn kept(r: *Rig, s: *const Stream) ![]u8 {
        const out = try gpa.alloc(u8, r.m.size(s.length));
        errdefer gpa.free(out);
        try r.m.freeze(r.mem(), s, out);
        return out;
    }

    pub fn same(r: *Rig, want: *const Stream, got: *const Stream) !void {
        const a = try r.kept(want);
        defer gpa.free(a);
        const b = try r.kept(got);
        defer gpa.free(b);
        try std.testing.expectEqualSlices(u8, a, b);
    }

    /// `got` against a stream that ran `tokens` one by one and did nothing else.
    pub fn matches(r: *Rig, got: *const Stream, tokens: []const []const u32) !void {
        var s = try r.open(got.length);
        defer r.close(&s);
        for (tokens) |part| try r.serial(&s, part);
        try std.testing.expectEqual(s.length, got.length);
        try r.same(&s, got);
    }

    /// Index keys for `n` tokens, near one centre a block, so the blocks' best scores lie well apart.
    pub fn plant(r: *Rig, s: *Stream, rnd: std.Random, n: u32) !skip.Keys {
        try r.pool.cover(&s.lease, r.m.pages(n), null);
        const keys: skip.Keys = .{ .map = &r.m, .mem = r.mem(), .stream = s, .strip = r.m.find(.index_key, 1).? };
        var center: [index.dim]f32 = undefined;
        for (0..n) |at| {
            if (at % index.block == 0) {
                for (&center) |*c| c.* = 4 * rnd.floatNorm(f32);
            }
            for (center, 0..) |c, i| put(keys, @intCast(at), i, c + 0.1 * rnd.floatNorm(f32));
        }
        s.length = n;
        return keys;
    }
};

pub fn bf16(x: f32) u16 {
    return @intCast(@as(u32, @bitCast(x)) >> 16);
}

/// Element `i` of token `at`'s stored key.
pub fn put(keys: skip.Keys, at: u32, i: usize, v: f32) void {
    std.mem.writeInt(u16, keys.map.rowAt(keys.mem, keys.stream, keys.strip, at)[2 * i ..][0..2], bf16(v), .little);
}
