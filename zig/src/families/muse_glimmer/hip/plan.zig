//! Muse Glimmer HIP's device plan: the scratch, the bytes streams and the shared pages take, and rounds split by rows.
const std = @import("std");
const hip = @import("hip");
const c = @import("muse_glimmer_config");
const kv = @import("kv.zig");
const round_rows = @import("engine.zig").round_rows;

const DeviceBuffer = hip.DeviceBuffer;
const attn = hip.mg_attention;
const pre = hip.mg_prefill;

/// Scratch buffers, one allocation, sized to `chunk` rows and the attention partials of a round at `window`.
pub const Scratch = struct {
    buffer: DeviceBuffer,
    h: u64,
    x: u64,
    o: u64,
    q: u64,
    g: u64,
    qn: u64,
    att: u64,
    k: u64,
    v: u64,
    act: u64,
    part_o: u64,
    part_ml: u64,
    logits: u64,
    ids: u64,
    pos: u64,
    slot: u64,
    meta: u64,
    rmeta: u64,
    groups: u64,
    post_ticket: u64,

    /// Contiguous decode/verify metadata offsets (round_rows=256 -> every section 1024-byte aligned).
    pub const round_meta_pos: usize = round_rows * 4;
    pub const round_meta_slot: usize = round_rows * 8;
    pub const round_meta_rows: usize = round_rows * 12;
    pub const round_meta_groups: usize = round_rows * 20;
    pub const round_meta_bytes: usize = round_meta_groups + round_rows * @sizeOf(attn.Group);

    pub const MetaAddrs = struct { ids: u64, pos: u64, slot: u64, meta: u64, groups: u64 };

    /// Active metadata device addresses: contiguous `rmeta` block for decode/verify, chunk-sized arrays for prompts.
    pub fn metaAddrs(s: Scratch, prompt: bool) MetaAddrs {
        if (prompt) return .{ .ids = s.ids, .pos = s.pos, .slot = s.slot, .meta = s.meta, .groups = s.groups };
        return .{
            .ids = s.rmeta,
            .pos = s.rmeta + round_meta_pos,
            .slot = s.rmeta + round_meta_slot,
            .meta = s.rmeta + round_meta_rows,
            .groups = s.rmeta + round_meta_groups,
        };
    }

    pub fn bytes(chunk: usize, window: usize) usize {
        return plan(chunk, window, null) catch unreachable;
    }

    /// The chunk stride of the partials: the most chunks a row splits into on either layer kind.
    pub fn chunks(window: usize) usize {
        return @max(kv.mostChunks(window, .ring), kv.mostChunks(window, .full));
    }

    /// Rows times chunk stride the partials hold: a whole round to 128 chunks a row; past that, rounds split by rows.
    pub fn units(window: usize) usize {
        return @min(round_rows * chunks(window), @max(group_units * chunks(window), round_rows * 128));
    }

    pub fn plan(chunk: usize, window: usize, out: ?*Scratch) !usize {
        var at: usize = 0;
        const Take = struct {
            fn f(cursor: *usize, n: usize) usize {
                const here = std.mem.alignForward(usize, cursor.*, 256);
                cursor.* = here + n;
                return here;
            }
        };
        const r = chunk;
        const offs = [_]usize{
            Take.f(&at, r * c.hidden * 2),
            Take.f(&at, r * c.hidden * 2),
            Take.f(&at, r * c.hidden * 2),
            Take.f(&at, r * c.q_width * 2),
            Take.f(&at, r * c.q_width * 2),
            Take.f(&at, r * c.q_width * 2),
            Take.f(&at, r * c.q_width * 2),
            Take.f(&at, r * c.kv_width * 2),
            Take.f(&at, r * c.kv_width * 2),
            Take.f(&at, r * c.intermediate * 2),
            Take.f(&at, attn.partOBytes(units(window), 1)),
            Take.f(&at, attn.partMlBytes(units(window), 1)),
            Take.f(&at, round_rows * c.vocab * 4),
            Take.f(&at, r * 4),
            Take.f(&at, r * 4),
            Take.f(&at, r * 4),
            Take.f(&at, r * @sizeOf(attn.RowMeta)),
            Take.f(&at, round_meta_bytes),
            Take.f(&at, 2 * @sizeOf(u32)),
        };
        if (out) |s| {
            const b = s.buffer.base();
            s.h = b + offs[0];
            s.x = b + offs[1];
            s.o = b + offs[2];
            s.q = b + offs[3];
            s.g = b + offs[4];
            s.qn = b + offs[5];
            s.att = b + offs[6];
            s.k = b + offs[7];
            s.v = b + offs[8];
            s.act = b + offs[9];
            s.part_o = b + offs[10];
            s.part_ml = b + offs[11];
            s.logits = b + offs[12];
            s.ids = b + offs[13];
            s.pos = b + offs[14];
            s.slot = b + offs[15];
            s.meta = b + offs[16];
            s.rmeta = b + offs[17];
            s.groups = s.rmeta + round_meta_groups;
            s.post_ticket = b + offs[18];
        }
        return at;
    }
};

/// A verify or decode round's plan: its verify groups and, per layer kind (ring, full), the chunk stride and blocks.
pub const Round = struct {
    groups: u32 = 0,
    max_group: u32 = attn.group_rows,
    verify: bool = false,
    distinct_seqs: bool = false,
    chunks: [2]u32 = .{ 1, 1 },
    supers: [2]u32 = .{ 1, 1 },
    /// Past the partials: the rows run as `parts[0..subs]` (not graphed); each part's groups' first rows are its own.
    split: bool = false,
    subs: usize = 0,
    parts: [round_rows]Part = undefined,
};

/// Rows [r0, r1) and verify groups [g0, g1) of a round, with their chunk strides and verify blocks per layer kind.
pub const Part = struct { r0: u32, r1: u32, g0: u32, g1: u32, max_group: u32, chunks: [2]u32, supers: [2]u32 };

/// Rows a verify group holds at most: a part keeps whole groups, so the partials hold at least one at any window.
const group_units = 32;

/// The chunk strides and verify blocks of `meta` per layer kind (ring, full).
pub fn plans(meta: []const attn.RowMeta) struct { [2]u32, [2]u32 } {
    var chunks: [2]u32 = undefined;
    var supers: [2]u32 = undefined;
    inline for (.{ kv.Kind.ring, kv.Kind.full }, 0..) |kind, i| {
        chunks[i] = attn.maxChunks(meta, kv.windowOf(kind));
        supers[i] = attn.verifySupers(meta, kv.windowOf(kind));
    }
    return .{ chunks, supers };
}

/// Exact chunk strides, verify super-blocks, and max group size for `groups` (each `first` relative to `meta`).
pub fn plansFor(meta: []const attn.RowMeta, groups: []const attn.Group) struct { [2]u32, [2]u32, u32 } {
    var chunks: [2]u32 = undefined;
    var supers: [2]u32 = undefined;
    inline for (.{ kv.Kind.ring, kv.Kind.full }, 0..) |kind, i| {
        const w = kv.windowOf(kind);
        chunks[i] = attn.maxChunks(meta, w);
        supers[i] = attn.verifySupersForGroups(meta, groups, w);
    }
    return .{ chunks, supers, attn.maxGroupRows(groups) };
}

/// Whole groups into parts whose rows times chunk stride fit `units`; each group's first row made its part's own.
pub fn splitRound(meta: []const attn.RowMeta, groups: []attn.Group, units: usize, out: []Part) !usize {
    var n: usize = 0;
    var g0: usize = 0;
    while (g0 < groups.len) {
        var g1 = g0 + 1;
        const r0: usize = @intCast(groups[g0].first);
        while (g1 < groups.len) : (g1 += 1) {
            const r1: usize = @intCast(groups[g1].first + groups[g1].rows);
            const ch, _ = plans(meta[r0..r1]);
            if ((r1 - r0) * @max(ch[0], ch[1]) > units) break;
        }
        const r1: usize = @intCast(groups[g1 - 1].first + groups[g1 - 1].rows);
        for (groups[g0..g1]) |*g| g.first -= @intCast(r0);
        const ch, const sup, const mg = plansFor(meta[r0..r1], groups[g0..g1]);
        if ((r1 - r0) * @max(ch[0], ch[1]) > units) return error.Invalid;
        if (n == out.len) return error.Invalid;
        out[n] = .{ .r0 = @intCast(r0), .r1 = @intCast(r1), .g0 = @intCast(g0), .g1 = @intCast(g1), .max_group = mg, .chunks = ch, .supers = sup };
        n += 1;
        g0 = g1;
    }
    return n;
}

/// Most shared global pages: page ids stay well inside the kernels' 32-bit page arithmetic.
pub const max_pages: usize = 1 << 20;

/// Global pages the pool holds at least: one prompt chunk and a round past it.
pub fn minPages(chunk: usize) usize {
    return kv.pagesFor(chunk + round_rows);
}

/// Device bytes past the shared pages: `chunk`'s scratch, the wide ring, the tables, and `streams` rings and spares.
pub fn fixedBytes(window: usize, streams: usize, chunk: usize, spare: usize) usize {
    const p = kv.Plan.of(window, chunk, round_rows, streams, 0);
    return Scratch.bytes(chunk, window) + p.fixedBytes() + streams * (p.streamBytes() + spare);
}

/// Streams whose rings and spares fit in `free` beside `chunk`'s fixed bytes and the least pool, at most `streams`.
pub fn fitStreams(free: usize, window: usize, streams: usize, chunk: usize, spare: usize) usize {
    var n = streams;
    while (n > 0 and fixedBytes(window, n, chunk, spare) + minPages(chunk) * kv.fullPageBytes() > free) n -= 1;
    return n;
}

/// Largest prompt chunk (halving down to 1024 when `narrow`) that does not sacrifice admitted streams.
pub fn pickChunk(free: usize, window: usize, streams: usize, want: usize, narrow: bool, spare: usize) usize {
    var chunk = want;
    if (!narrow) return chunk;
    while (chunk > 1024 and chunk % 2 == 0) {
        const next = chunk / 2;
        if (fitStreams(free, window, streams, next, spare) > fitStreams(free, window, streams, chunk, spare)) chunk = next else break;
    }
    return chunk;
}

/// Host bytes of a forward's metadata: ids, positions, slots [chunk] i32, row metas [chunk], groups [round_rows].
pub fn metaBytes(chunk: usize) usize {
    return chunk * 20 + round_rows * @sizeOf(attn.Group);
}

pub const Meta = struct { ids: []i32, pos: []i32, slot: []i32, rows: []attn.RowMeta, groups: []attn.Group };

pub fn metaViews(host: []u8, chunk: usize) Meta {
    return .{
        .ids = @alignCast(std.mem.bytesAsSlice(i32, host[0 .. chunk * 4])),
        .pos = @alignCast(std.mem.bytesAsSlice(i32, host[chunk * 4 ..][0 .. chunk * 4])),
        .slot = @alignCast(std.mem.bytesAsSlice(i32, host[chunk * 8 ..][0 .. chunk * 4])),
        .rows = @alignCast(std.mem.bytesAsSlice(attn.RowMeta, host[chunk * 12 ..][0 .. chunk * 8])),
        .groups = @alignCast(std.mem.bytesAsSlice(attn.Group, host[chunk * 20 ..][0 .. round_rows * 8])),
    };
}

/// The prompt GEMM's launch over the projections' records: contiguous segments, or SwiGLU's gate and up pair.
pub fn gemmArgs(x: u64, parts: []const hip.nvfp4_wmma.Part, k: usize, rows: usize, epi: hip.nvfp4_wmma.Epi) !pre.Args {
    if (epi == .f32 or parts.len == 0 or parts.len > 4) return error.Invalid;
    if (epi == .swiglu and parts.len != 2) return error.Invalid;
    const ki: c_int = @intCast(k);
    var a: pre.Args = .{ .x = x, .seg = undefined, .ldx = ki, .m = @intCast(rows), .n = 0, .k = ki, .nseg = @intCast(parts.len), .rec = 1 };
    for (&a.seg) |*g| g.* = .{ .w = 0, .y = 0, .s2 = 0, .ldy = 0, .n0 = 0, .n = 0 };
    for (parts, 0..) |p, i| {
        const n: c_int = @intCast(p.n);
        a.seg[i] = .{ .w = p.pack, .y = p.out, .s2 = p.global, .ldy = @intCast(p.ldo), .n0 = if (epi == .swiglu) 0 else a.n, .n = n };
        a.n += n;
    }
    return a;
}

test "muse_glimmer hip plan: a long round splits into parts of whole groups inside the partials" {
    var meta: [48]attn.RowMeta = undefined;
    for (&meta, 0..) |*m, i| m.* = .{ .pos = @intCast(if (i < 16) 900_000 + i else 1000 + i % 16), .seq = @intCast(i / 16) };
    var groups: [48]attn.Group = undefined;
    const n = try attn.buildGroups(&meta, &groups);
    try std.testing.expectEqual(@as(usize, 3), n);
    var parts: [8]Part = undefined;
    const units = 32 * 1024;
    const got = try splitRound(&meta, groups[0..n], units, &parts);
    try std.testing.expect(got >= 2);
    var rows: u32 = 0;
    for (parts[0..got]) |p| {
        try std.testing.expectEqual(rows, p.r0);
        try std.testing.expect((p.r1 - p.r0) * @max(p.chunks[0], p.chunks[1]) <= units);
        for (groups[p.g0..p.g1]) |g| try std.testing.expect(g.first >= 0 and @as(u32, @intCast(g.first + g.rows)) <= p.r1 - p.r0);
        rows = p.r1;
    }
    try std.testing.expectEqual(@as(u32, 48), rows);
    try std.testing.expect(Scratch.units(1 << 20) >= 16 * Scratch.chunks(1 << 20));
    try std.testing.expectEqual(round_rows * Scratch.chunks(32768), Scratch.units(32768));
}

test "muse_glimmer hip plan: scratch planning grows with the chunk" {
    try std.testing.expect(Scratch.bytes(4096, 32768) > Scratch.bytes(2048, 32768));
    try std.testing.expect(Scratch.bytes(32, 32768) < Scratch.bytes(2048, 32768));
    try std.testing.expect(Scratch.bytes(2048, 1 << 20) >= Scratch.bytes(2048, 32768));
    try std.testing.expectEqual(@as(usize, 512 << 20), attn.partOBytes(Scratch.units(1 << 20), 1));
}

test "muse_glimmer hip plan: pickChunk keeps 4096 when streams fit and narrows only to admit more" {
    const window: usize = 131072;
    const least4 = minPages(4096) * kv.fullPageBytes();
    const least2 = minPages(2048) * kv.fullPageBytes();
    try std.testing.expectEqual(@as(usize, 4096), pickChunk(fixedBytes(window, 4, 4096, 0) + least4, window, 4, 4096, true, 0));
    const tight = fixedBytes(window, 2, 2048, 0) + least2;
    try std.testing.expect(fitStreams(tight, window, 4, 4096, 0) < fitStreams(tight, window, 4, 2048, 0));
    const picked = pickChunk(tight, window, 4, 4096, true, 0);
    try std.testing.expect(picked < 4096 and fitStreams(tight, window, 4, picked, 0) >= 2);
    try std.testing.expect(picked == 1024 or fitStreams(tight, window, 4, picked / 2, 0) <= fitStreams(tight, window, 4, picked, 0));
    try std.testing.expectEqual(@as(usize, 4096), pickChunk(tight, window, 4, 4096, false, 0));
}

test "muse_glimmer hip plan: a stream's fixed bytes are its ring, not its window's global pages" {
    const one = fixedBytes(1 << 20, 1, 4096, 0);
    const sixteen = fixedBytes(1 << 20, 16, 4096, 0);
    const p = kv.Plan.of(1 << 20, 4096, round_rows, 1, 0);
    const ring = p.streamBytes();
    try std.testing.expectEqual(15 * (ring + (p.wrap + p.full) * 4), sixteen - one);
    try std.testing.expect(ring < 100 << 20);
    try std.testing.expectEqual(@as(usize, 16), fitStreams(sixteen + minPages(4096) * kv.fullPageBytes(), 1 << 20, 16, 4096, 0));
    try std.testing.expectEqual(@as(usize, 15), fitStreams(sixteen + minPages(4096) * kv.fullPageBytes() - 1, 1 << 20, 16, 4096, 0));
}

test "prompt GEMM args pack projections as contiguous segments and SwiGLU as a pair" {
    const P = hip.nvfp4_wmma.Part;
    const qkvg = [_]P{
        .{ .pack = 16, .out = 32, .global = 1, .n = 4096, .ldo = 4096 },
        .{ .pack = 48, .out = 64, .global = 2, .n = 256, .ldo = 256 },
        .{ .pack = 80, .out = 96, .global = 3, .n = 256, .ldo = 256 },
        .{ .pack = 112, .out = 128, .global = 4, .n = 4096, .ldo = 4096 },
    };
    const a = try gemmArgs(256, &qkvg, 6656, 2048, .bf16);
    try pre.validate(a, .{});
    try std.testing.expectEqual(@as(c_int, 4608), a.seg[3].n0);
    try std.testing.expectEqual(@as(c_int, 1), a.rec);
    const gu = [_]P{ .{ .pack = 16, .out = 32, .global = 1, .n = 19968, .ldo = 19968 }, .{ .pack = 48, .out = 32, .global = 2, .n = 19968, .ldo = 19968 } };
    try pre.validate(try gemmArgs(256, &gu, 6656, 300, .swiglu), .{ .pair = true });
    try std.testing.expectError(error.Invalid, gemmArgs(256, &gu, 6656, 300, .f32));
}
