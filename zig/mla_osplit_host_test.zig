//! tf_mla_chunks_osplit_r32 against tf_mla_chunks_r16, their real CUDA text run on the host simulator, bit for bit.
const std = @import("std");
const source = @import("src/cuda/mla_osplit_source.zig");

const Launch = extern struct {
    qa: [*]const u16,
    lc: [*]const u16,
    pos: [*]const c_int,
    tok: ?[*]const c_int,
    cnt: ?[*]const c_int,
    po: [*]f32,
    pm: [*]f32,
    pl: [*]f32,
    rows: i64,
    heads: i64,
    w: i64,
    scale: f32,
    sparse: c_int,
    pt: ?[*]const c_int,
    pstep: i64,
    z0: c_int,
    z1: c_int,
};
extern fn tf_mla_host_run(form: c_int, l: *const Launch) void;
extern fn tf_mla_host_isolated(form: c_int, l: *const Launch) c_int;
extern fn tf_mla_host_faults() c_int;
extern fn tf_mla_host_shared(bytes: usize) ?*anyopaque;
extern fn tf_mla_host_guarded(bytes: usize) ?*anyopaque;

const kw = 576;
const lw = 512;
const chunk = 512;
const r16 = 0;
const osplit = 1;
const scale: f32 = 0x1.2p-4;

/// One launch: dense keys 0 to pos + r (in order, or chunk z on page pt[z]) or each row's own token list.
const Case = struct {
    rows: usize,
    heads: usize,
    pos: usize,
    chunks: usize,
    z0: usize = 0,
    z1: ?usize = null,
    paged: bool = false,
    counts: ?[]const usize = null,
    seed: u64 = 1,
};

fn guarded(comptime T: type, n: usize) []T {
    const p: [*]T = @ptrCast(@alignCast(tf_mla_host_guarded(n * @sizeOf(T)).?));
    return p[0..n];
}

fn bf16(x: f32) u16 {
    const u: u32 = @bitCast(x);
    return @intCast((u +% 0x7fff +% ((u >> 16) & 1)) >> 16);
}

fn value(h: u16) f64 {
    return @as(f32, @bitCast(@as(u32, h) << 16));
}

const Run = struct {
    c: Case,
    l: Launch,
    q: []u16,
    keys: []u16, // in key order, whatever the cache's layout
    tok: []c_int,
    w: usize,
    outs: [2][]f32,

    fn init(c: Case) Run {
        var prng = std.Random.DefaultPrng.init(c.seed);
        const r = prng.random();
        const count = c.pos + c.rows;
        const q = guarded(u16, c.rows * c.heads * kw);
        for (q) |*x| x.* = bf16((r.float(f32) * 2 - 1) * 1.5);
        const slots = if (c.paged) c.chunks * chunk else count;
        const keys = guarded(u16, slots * kw);
        for (keys) |*x| x.* = bf16(r.float(f32) * 2 - 1);
        const pt = guarded(c_int, c.chunks);
        for (pt, 0..) |*p, i| p.* = @intCast(c.chunks - 1 - i);
        var cache = keys;
        if (c.paged) {
            cache = guarded(u16, slots * kw);
            for (0..c.chunks) |z| @memcpy(cache[@as(usize, @intCast(pt[z])) * chunk * kw ..][0 .. chunk * kw], keys[z * chunk * kw ..][0 .. chunk * kw]);
        }
        const w = if (c.counts) |n| std.mem.max(usize, n) + 9 else 1;
        const tok = guarded(c_int, c.rows * w);
        const cnt = guarded(c_int, c.rows);
        for (0..c.rows) |row| {
            const n = if (c.counts) |k| k[row] else 0;
            cnt[row] = @intCast(n);
            for (0..w) |i| tok[row * w + i] = if (i < n) @intCast(r.uintLessThan(usize, count)) else -1;
        }
        const pos = guarded(c_int, 1);
        pos[0] = @intCast(c.pos);
        const parts = c.chunks * c.rows * c.heads * (lw + 2);
        var outs: [2][]f32 = undefined;
        for (&outs) |*o| {
            const p: [*]f32 = @ptrCast(@alignCast(tf_mla_host_shared(parts * 4).?));
            o.* = p[0..parts];
        }
        return .{ .c = c, .q = q, .keys = keys, .tok = tok, .w = w, .outs = outs, .l = .{
            .qa = q.ptr,
            .lc = cache.ptr,
            .pos = pos.ptr,
            .tok = if (c.counts != null) tok.ptr else null,
            .cnt = if (c.counts != null) cnt.ptr else null,
            .po = undefined,
            .pm = undefined,
            .pl = undefined,
            .rows = @intCast(c.rows),
            .heads = @intCast(c.heads),
            .w = @intCast(w),
            .scale = scale,
            .sparse = @intFromBool(c.counts != null),
            .pt = if (c.paged) pt.ptr else null,
            .pstep = if (c.paged) chunk * kw * 2 else 0,
            .z0 = @intCast(c.z0),
            .z1 = @intCast(c.z1 orelse c.chunks),
        } };
    }

    /// Form `form` into output set `slot` (every byte first set to 0xa5), in a child process when `isolated`.
    fn go(x: *Run, form: c_int, slot: usize, isolated: bool) c_int {
        const o = x.outs[slot];
        @memset(std.mem.sliceAsBytes(o), 0xa5);
        const parts = o.len / (lw + 2);
        x.l.po = o.ptr;
        x.l.pm = o[parts * lw ..].ptr;
        x.l.pl = o[parts * (lw + 1) ..].ptr;
        if (isolated) return tf_mla_host_isolated(form, &x.l);
        tf_mla_host_run(form, &x.l);
        return 0;
    }

    fn same(x: *const Run) bool {
        return std.mem.eql(u8, std.mem.sliceAsBytes(x.outs[0]), std.mem.sliceAsBytes(x.outs[1]));
    }

    /// Exact attention in f64 over every key row r sees, against slot 0's chunk partials merged in f64.
    fn reference(x: *const Run) !void {
        const c = x.c;
        const parts = c.chunks * c.rows * c.heads;
        const o = x.outs[0];
        for (0..c.rows) |r| for (0..c.heads) |h| {
            var top: f64 = -std.math.inf(f64);
            for (0..c.chunks) |z| top = @max(top, o[parts * lw + (z * c.rows + r) * c.heads + h]);
            var num: [lw]f64 = @splat(0);
            var den: f64 = 0;
            for (0..c.chunks) |z| {
                const base = (z * c.rows + r) * c.heads + h;
                const m = o[parts * lw + base];
                if (m == -std.math.inf(f32)) continue;
                const k = @exp(@as(f64, m) - top);
                den += k * o[parts * (lw + 1) + base];
                for (&num, 0..) |*n, j| n.* += k * o[base * lw + j];
            }
            const list: []const c_int = if (c.counts) |n| x.tok[r * x.w ..][0..n[r]] else &.{};
            const seen = if (c.counts != null) list.len else c.pos + r + 1;
            var logits = try std.testing.allocator.alloc(f64, seen);
            defer std.testing.allocator.free(logits);
            var best: f64 = -std.math.inf(f64);
            for (0..seen) |i| {
                const key: usize = if (c.counts != null) @intCast(list[i]) else i;
                var dot: f64 = 0;
                for (0..kw) |d| dot += value(x.q[(r * c.heads + h) * kw + d]) * value(x.keys[key * kw + d]);
                logits[i] = dot * scale;
                best = @max(best, logits[i]);
            }
            var want: [lw]f64 = @splat(0);
            var mass: f64 = 0;
            for (0..seen) |i| {
                const key: usize = if (c.counts != null) @intCast(list[i]) else i;
                const p = @exp(logits[i] - best);
                mass += p;
                for (&want, 0..) |*v, j| v.* += p * value(x.keys[key * kw + j]);
            }
            for (0..lw) |j| try std.testing.expectApproxEqAbs(want[j] / mass, num[j] / den, 1.5e-2);
        };
    }
};

fn parity(c: Case) !void {
    var x = Run.init(c);
    _ = x.go(r16, 0, false);
    _ = x.go(osplit, 1, false);
    if (!x.same()) {
        std.debug.print("osplit differs from r16 at rows {d} heads {d} pos {d} chunks {d}\n", .{ c.rows, c.heads, c.pos, c.chunks });
        return error.TestUnexpectedResult;
    }
}

test {
    _ = source;
}

test "d512 osplit host: the simulated r16 tiles compute attention (f64 softmax within 1.5e-2), so parity means something" {
    var x = Run.init(.{ .rows = 2, .heads = 16, .pos = 600, .chunks = 2 });
    _ = x.go(r16, 0, false);
    try x.reference();
    var y = Run.init(.{ .rows = 2, .heads = 16, .pos = 900, .chunks = 3, .counts = &.{ 37, 700 }, .seed = 3 });
    _ = y.go(r16, 0, false);
    try y.reference();
}

test "d512 osplit host: dense causal rows match r16 bit for bit, head counts 16 to 128 with padded head tiles" {
    for ([_]usize{ 16, 32, 48, 64, 128 }, 0..) |heads, i| try parity(.{ .rows = 3, .heads = heads, .pos = 509, .chunks = 2, .seed = 10 + i });
}

test "d512 osplit host: masked tails, the diagonal at a chunk's first key and dead chunks match bit for bit" {
    try parity(.{ .rows = 2, .heads = 32, .pos = 511, .chunks = 3, .seed = 21 }); // diagonal opens chunk 1, 2 dead
    try parity(.{ .rows = 4, .heads = 48, .pos = 13, .chunks = 1, .seed = 22 });
    try parity(.{ .rows = 1, .heads = 32, .pos = 1000, .chunks = 2, .seed = 23 }); // tail mid tile
}

test "d512 osplit host: paged chunks over a reversed page table and sparse token lists match bit for bit" {
    try parity(.{ .rows = 2, .heads = 32, .pos = 700, .chunks = 2, .paged = true, .seed = 31 });
    try parity(.{ .rows = 3, .heads = 64, .pos = 1500, .chunks = 3, .counts = &.{ 1, 513, 1100 }, .seed = 32 });
    try parity(.{ .rows = 2, .heads = 48, .pos = 300, .chunks = 1, .counts = &.{ 0, 31 }, .seed = 33 });
}

test "d512 osplit host: 8K, 32K and 64K prompts match bit for bit on their first, diagonal and dead chunks" {
    for ([_]usize{ 8192, 32768, 65536 }, 0..) |ctx, i| {
        const pos = ctx - 3;
        const chunks = ctx / chunk + 1;
        for ([_][2]usize{ .{ 0, 1 }, .{ chunks - 2, chunks } }) |z| try parity(.{ .rows = 4, .heads = 32, .pos = pos, .chunks = chunks, .z0 = z[0], .z1 = z[1], .seed = 40 + i });
    }
}

test "d512 osplit host: every planted fault in the 32-head source is caught by a mismatch or a fault" {
    try std.testing.expectEqual(@as(c_int, source.faults.len), tf_mla_host_faults());
    const cases = [_]Case{
        .{ .rows = 3, .heads = 48, .pos = 510, .chunks = 2, .seed = 51 },
        .{ .rows = 2, .heads = 64, .pos = 700, .chunks = 2, .paged = true, .seed = 52 },
        .{ .rows = 2, .heads = 32, .pos = 900, .chunks = 2, .counts = &.{ 77, 600 }, .seed = 53 },
    };
    var runs: [cases.len]Run = undefined;
    for (&runs, cases) |*x, c| {
        x.* = Run.init(c);
        _ = x.go(osplit, 0, false);
    }
    var missed: usize = 0;
    for (source.faults, 0..) |f, k| {
        const caught = for (&runs) |*x| {
            const crashed = x.go(@intCast(2 + k), 1, true);
            if (crashed != 0 or !x.same()) break true;
        } else false;
        if (!caught) {
            std.debug.print("planted fault not caught: {s}\n", .{f.name});
            missed += 1;
        }
    }
    try std.testing.expectEqual(@as(usize, 0), missed);
}
