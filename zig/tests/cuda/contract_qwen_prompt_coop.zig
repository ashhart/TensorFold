//! TF_QWEN_PROMPT_COOP's four shapes against hpattn8(_whole)_kernel<256, 8, 2, 2>: every byte equal; red controls.
const std = @import("std");
const cuda = @import("cuda");
const check = @import("check.zig");
const rig_ = @import("contract_rig.zig");
const qp = @import("contract_qwen_pages.zig");

const hd = qp.hd;
const q_heads = qp.q_heads;
const kv_heads = qp.kv_heads;
const group = q_heads / kv_heads;
const f8: qp.Format = .fp8;
const layer = 1; // the second of the fixture's two attention layers, as qwen-pages runs
const tile_shared = 98304; // cuda_prompt.zig's smem

/// cuda_prompt_coop.zig's block shapes: warps a chain, chains a block, and the shared bytes the kernel asks for.
const Shape = struct {
    p: u32,
    ch: u32,

    fn shared(c: Shape) u32 {
        return (2 * 32 * 32 + c.ch * 16 * 32) * 16 + (c.ch * 8 * 2 * 32 + c.ch * 8 * 16 + c.ch * c.p * 16) * 4;
    }
};
const shapes = [_]Shape{ .{ .p = 4, .ch = 2 }, .{ .p = 4, .ch = 3 }, .{ .p = 2, .ch = 4 }, .{ .p = 2, .ch = 6 } };

fn coopSymbol(comptime c: Shape, comptime paged: usize) [:0]const u8 {
    return std.fmt.comptimePrint("_ZN25tf_prefill_attention_coop11coop_kernelILi{d}ELi{d}ELb{d}EEEvPK13__nv_bfloat16PKhS5_PKfS7_PS1_iiiiifiPKixi", .{ c.p, c.ch, paged });
}

const sym = struct {
    const tile = [2][:0]const u8{ "_ZN20tf_prefill_attention20hpattn8_whole_kernelILi256ELi8ELi2ELi2EEEvPK13__nv_bfloat16PKhS5_PKfS7_PS1_iiiiifi", "_ZN20tf_prefill_attention14hpattn8_kernelILi256ELi8ELi2ELi2EEEvPK13__nv_bfloat16PKhS5_PKfS7_PS1_iiiiifiPKixi" };
    const diff = "_ZN16tf_prefill_split11diff_kernelEPKtS1_iPj";
};
/// The tile kernel twice, each shape twice and the diff kernel: over a whole window (0) and over pages (1).
const Fns = struct { tile: [2]cuda.Function, coop: [shapes.len][2]cuda.Function, diff: cuda.Function };

const Mode = enum { random, nonfinite };
/// Cached positions, positions a page, and the chunk sizes run over that cache.
const Case = struct { len: usize, ptok: usize, rows: []const usize, mode: Mode = .random };
/// Chunk sizes on both sides of each shape's served range and of the 16-row groups and 64-row blocks, over caches.
const cases = [_]Case{
    .{ .len = 0, .ptok = 16, .rows = &.{ 48, 49, 63, 64, 65 } },
    .{ .len = 37, .ptok = 48, .rows = &.{ 129, 224, 225 } },
    .{ .len = 4095, .ptok = 256, .rows = &.{ 49, 100, 255, 256, 257, 320 } },
    .{ .len = 5568, .ptok = 512, .rows = &.{ 351, 352, 448, 479, 480, 640 } },
    .{ .len = 8191, .ptok = 128, .rows = &.{ 704, 896, 959, 960, 961 } },
    .{ .len = 1000, .ptok = 48, .rows = &.{ 1024, 1344, 1345, 1408, 1536 } },
    .{ .len = 300, .ptok = 16, .rows = &.{ 49, 130 }, .mode = .nonfinite },
};

/// What a run leaves out or changes: nothing, the last row, or the softmax scale.
const Plant = enum { none, short, scale };

/// One case's device data: queries, the cache as one window and as shuffled pages, and the outputs' scratch.
const Staged = struct {
    c: Case,
    cap: usize,
    q: u64,
    kv: [2]u64,
    pt: u64,
    planted: u64,
    bad: u64,
    most: usize,

    fn pageBytes(s: Staged) usize {
        return qp.blockBytes(f8, s.c.ptok, qp.attentions);
    }
};

/// Infinities and NaN among layer 1's key and value scales and the first row's queries.
fn plantNonFinite(c: Case, cap: usize, cache: []u8, q: []u16) void {
    const inf = std.math.inf(f32);
    const at = [_]struct { s: usize, h: usize, pos: usize, v: f32 }{
        .{ .s = 0, .h = 0, .pos = c.len / 2, .v = inf },
        .{ .s = 0, .h = 1, .pos = 0, .v = std.math.nan(f32) },
        .{ .s = 0, .h = 2, .pos = c.len + 1, .v = -inf },
        .{ .s = 1, .h = 3, .pos = 1, .v = std.math.nan(f32) },
        .{ .s = 1, .h = 2, .pos = c.len - 1, .v = inf },
    };
    for (at) |p| @memcpy(cache[qp.spans(f8, cap, layer, p.s, p.h, p.pos)[1].off..][0..4], std.mem.asBytes(&p.v));
    q[5 * hd + 3] = 0x7fc0; // head 5: NaN
    q[11 * hd + 7] = 0x7f80; // head 11: +Inf
    q[17 * hd + 9] = 0xff80; // head 17: -Inf
}

fn stage(rig: *rig_.Rig, a: std.mem.Allocator, c: Case, seed: u64) !Staged {
    var prng = std.Random.DefaultPrng.init(seed);
    const rng = prng.random();
    const most = std.mem.max(usize, c.rows);
    const cap = (c.len + most + c.ptok - 1) / c.ptok * c.ptok;
    const cache = try a.alloc(u8, qp.blockBytes(f8, cap, qp.attentions));
    for (0..qp.attentions) |at| for (0..2) |s| for (0..kv_heads) |h| for (0..cap) |pos| qp.Fixture.fill(f8, rng, cache, qp.spans(f8, cap, at, s, h, pos));
    const q = try qp.randoms(a, rng, most * q_heads * hd);
    if (c.mode == .nonfinite) plantNonFinite(c, cap, cache, q);
    // the same cache in pages of ptok positions, shuffled among two spare pages of random bytes
    const n = cap / c.ptok;
    const ids = try a.alloc(u32, n + 2);
    for (ids, 0..) |*x, i| x.* = @intCast(i);
    rng.shuffle(u32, ids);
    const page = qp.blockBytes(f8, c.ptok, qp.attentions);
    const arena = try a.alloc(u8, (n + 2) * page);
    rng.bytes(arena);
    for (0..qp.attentions) |at| for (0..2) |s| for (0..kv_heads) |h| for (0..cap) |pos| {
        const from = qp.spans(f8, cap, at, s, h, pos);
        const to = qp.spans(f8, c.ptok, at, s, h, pos % c.ptok);
        for (from, to) |x, y| @memcpy(arena[ids[pos / c.ptok] * page + y.off ..][0..y.len], cache[x.off..][0..x.len]);
    };
    return .{
        .c = c,
        .cap = cap,
        .q = try rig.input(std.mem.sliceAsBytes(q)),
        .kv = .{ try rig.input(cache), try rig.input(arena) },
        .pt = try rig.input(std.mem.sliceAsBytes(ids[0..n])),
        .planted = try rig.scratch(most * q_heads * hd * 2),
        .bad = try rig.scratch(4),
        .most = most,
    };
}

/// The arguments both kernels open with: queries, layer 1's keys, values and scales (a window's, or a page's).
fn cacheArgs(a: *cuda.Args, st: Staged, paged: bool) void {
    const n: u64 = if (paged) st.c.ptok else st.cap;
    const keys = st.kv[@intFromBool(paged)] + qp.blockBytes(f8, @intCast(n), layer);
    const values = keys + kv_heads * n * hd;
    const kscale = values + kv_heads * n * hd;
    inline for (.{ st.q, keys, values, kscale, kscale + kv_heads * n * 4 }) |x| a.add(x);
}

fn chunkArgs(a: *cuda.Args, st: Staged, rows: usize, scale: f32) void {
    inline for (.{ st.c.len, rows, q_heads, kv_heads, group }) |v| a.add(@as(c_int, @intCast(v)));
    a.add(scale);
    a.add(@as(c_int, @intCast(st.cap)));
}

/// cuda_prompt.zig's launch of the tile kernel over `rows` rows into `out`.
fn tile(s: cuda.Stream, fns: Fns, st: Staged, paged: bool, rows: usize, out: u64) !void {
    var a: cuda.Args = .{};
    cacheArgs(&a, st, paged);
    a.add(out);
    chunkArgs(&a, st, rows, 1.0 / 16.0);
    if (paged) {
        a.add(st.pt);
        a.add(@as(i64, @intCast(st.pageBytes())));
        a.add(@as(c_int, @intCast(st.c.ptok)));
    }
    const grid: cuda.launch.Dim3 = .{ .x = @intCast((rows + 63) / 64), .y = kv_heads * (group / 2) };
    try cuda.launch.launch(fns.tile[@intFromBool(paged)], .{ .grid = grid, .block = .{ .x = 256 }, .shared = tile_shared }, s, &a);
}

/// cuda_prompt_coop.zig's launch of shape `si` over `rows` rows into `out`, with `plant` applied.
fn coop(rig: *rig_.Rig, s: cuda.Stream, fns: Fns, st: Staged, si: usize, paged: bool, rows: usize, out: u64, plant: Plant) !void {
    const c = shapes[si];
    const n = if (plant == .short) rows - 1 else rows;
    try rig.zero(out, st.most * q_heads * hd * 2);
    var a: cuda.Args = .{};
    cacheArgs(&a, st, paged);
    a.add(out);
    chunkArgs(&a, st, n, if (plant == .scale) 1.0 / 8.0 else 1.0 / 16.0);
    a.add(@as(u64, if (paged) st.pt else 0));
    a.add(@as(i64, if (paged) @intCast(st.pageBytes()) else 0));
    a.add(@as(c_int, if (paged) @intCast(st.c.ptok) else 1));
    const grid: cuda.launch.Dim3 = .{ .x = @intCast((n + 63) / 64 * (24 / c.ch)), .y = kv_heads };
    try cuda.launch.launch(fns.coop[si][@intFromBool(paged)], .{ .grid = grid, .block = .{ .x = 32 * c.p * c.ch }, .shared = c.shared() }, s, &a);
}

/// cuda_prompt_split.zig's `same` launch: how many of the `words` bf16 words at `x` and `y` differ.
fn diffCount(rig: *rig_.Rig, s: cuda.Stream, fns: Fns, st: Staged, x: u64, y: u64, words: usize) !u32 {
    try rig.zero(st.bad, 4);
    var a: cuda.Args = .{};
    inline for (.{ x, y }) |v| a.add(v);
    a.add(@as(c_int, @intCast(words)));
    a.add(st.bad);
    try cuda.launch.launch(fns.diff, .{ .grid = .{ .x = @intCast((words + 255) / 256) }, .block = .{ .x = 256 } }, s, &a);
    return std.mem.readInt(u32, (try rig.bytes(st.bad, 4))[0..4], .little);
}

/// The bf16 words of `x` and `y` that differ, counted on the host.
fn hostDiff(x: []const u8, y: []const u8) u32 {
    var bad: u32 = 0;
    for (std.mem.bytesAsSlice(u16, x), std.mem.bytesAsSlice(u16, y)) |p, q| bad += @intFromBool(p != q);
    return bad;
}

/// `old` with `rows + 2` words changed: a sign bit (so +0 and -0 count), low bits, and the last word of the grid.
fn plantDiff(a: std.mem.Allocator, old: []const u8, rows: usize) !struct { bytes: []u8, count: u32 } {
    const out = try a.dupe(u8, old);
    const w = std.mem.bytesAsSlice(u16, out);
    const k = rows + 2;
    const step = (w.len - 1) / k;
    for (0..k - 1) |i| w[i * step] ^= if (i == 0) 0x8000 else @as(u16, @intCast(1 + i % 0x7f));
    w[w.len - 1] ^= 0x0001;
    return .{ .bytes = out, .count = @intCast(k) };
}

pub fn run(gpu: check.Gpu) !void {
    var s = try cuda.Stream.init(gpu.d, false);
    defer s.deinit();
    var mod = try cuda.Module.load(gpu.d, cuda.kernels.prefill_attention);
    defer mod.unload();
    var fns: Fns = undefined;
    for (0..2) |i| {
        fns.tile[i] = try mod.function(sym.tile[i]);
        try fns.tile[i].allowDynamicShared(tile_shared);
    }
    inline for (shapes, 0..) |c, si| inline for (0..2) |pg| {
        fns.coop[si][pg] = try mod.function(comptime coopSymbol(c, pg));
        try fns.coop[si][pg].allowDynamicShared(c.shared());
    };
    fns.diff = try mod.function(sym.diff);
    var red_short = false;
    var red_scale = false;
    var red_diff = false;
    for (cases, 0..) |c, ci| {
        var arena = std.heap.ArenaAllocator.init(gpu.gpa);
        defer arena.deinit();
        const a = arena.allocator();
        var rig = rig_.Rig{ .gpu = gpu, .s = s };
        defer rig.deinit();
        const st = try stage(&rig, a, c, 0xc00b + ci);
        const bytes = st.most * q_heads * hd * 2;
        const want = try rig.output(bytes);
        const got = try rig.output(bytes);
        const before = try a.dupe(u8, try rig.inputBytes());
        for (c.rows) |rows| {
            const n = rows * q_heads * hd * 2;
            var whole: []u8 = &.{};
            for ([_]bool{ false, true }) |paged| {
                try tile(s, fns, st, paged, rows, want);
                const old = try a.dupe(u8, try rig.bytes(want, n));
                for (0..shapes.len) |si| {
                    for (0..3) |_| {
                        try coop(&rig, s, fns, st, si, paged, rows, got, .none);
                        try check.sameBytes("qwen35 prompt coop: rows against the tile kernel", try rig.bytes(got, n), old);
                        const zero = try diffCount(&rig, s, fns, st, got, want, n / 2);
                        try check.expect(zero == 0, "qwen35 prompt coop: diff_kernel counted {d} words on equal rows at {d} keys, {d} rows", .{ zero, c.len, rows });
                    }
                    if (c.mode != .random) continue;
                    // red controls: the last row never launched; the scores taken at twice the scale
                    for ([_]Plant{ .short, .scale }) |plant| {
                        try coop(&rig, s, fns, st, si, paged, rows, got, plant);
                        const differs = !std.mem.eql(u8, try rig.bytes(got, n), old);
                        const host = hostDiff(try rig.bytes(got, n), old);
                        const counted = try diffCount(&rig, s, fns, st, got, want, n / 2);
                        try check.expect(counted == host, "qwen35 prompt coop: diff_kernel counted {d} words, the host {d}", .{ counted, host });
                        try check.expect(differs, "qwen35 prompt coop: a planted {t} still gave the rows (control missed) at {d} keys, {d} rows, shape {d}", .{ plant, c.len, rows, si });
                        red_short = red_short or (plant == .short and differs);
                        red_scale = red_scale or (plant == .scale and differs);
                    }
                }
                // planted unequal input: the diff kernel counts exactly the words changed, in either order
                const p = try plantDiff(a, old, rows);
                const pb: cuda.DeviceBuffer = .{ .d = gpu.d, .ptr = st.planted, .len = n };
                try pb.upload(0, p.bytes);
                for ([2][2]u64{ .{ st.planted, want }, .{ want, st.planted } }) |xy| {
                    const counted = try diffCount(&rig, s, fns, st, xy[0], xy[1], n / 2);
                    try check.expect(counted == p.count, "qwen35 prompt coop: diff_kernel counted {d} of {d} planted words at {d} keys, {d} rows", .{ counted, p.count, c.len, rows });
                    red_diff = red_diff or counted != 0;
                }
                if (!paged) whole = old else try check.sameBytes("qwen35 prompt coop: paged against whole", old, whole);
            }
        }
        try check.expect(try rig.intact() and !rig.overlap() and std.mem.eql(u8, before, try rig.inputBytes()), "qwen35 prompt coop: a launch changed an input or guard", .{});
        std.debug.print("PASS qwen35 prompt coop {t}: {d} keys, rows {any}, {d}-position pages: bytes of hpattn8 whole and paged from all four shapes, three repeats, diff_kernel zero on equal rows and exact on planted words, guards\n", .{ c.mode, c.len, c.rows, c.ptok });
    }
    try check.expect(red_short and red_scale and red_diff, "qwen35 prompt coop: a control never fired", .{});
    std.debug.print("PASS qwen35 prompt coop: controls RED as planted (missing last row, doubled scale, diff_kernel on planted words)\n", .{});
}
