//! Paged MT2 through the engine's dispatch (useTiles, hasPages, rows8): rows and partials == the four-tile kernel's.
const std = @import("std");
const cuda = @import("cuda");
const qwen35 = @import("qwen35");
const check = @import("check.zig");
const rig_ = @import("contract_rig.zig");
const qp = @import("contract_qwen_pages.zig");

const hd = qp.hd;
const q_heads = qp.q_heads;
const kv_heads = qp.kv_heads;
const group = q_heads / kv_heads;
const max_chunks = qp.max_chunks;
const f8: qp.Format = .fp8;
const layer: c_int = 1; // the second of a page's two attention layers, as qwen-pages runs
const scale: f32 = 1.0 / 16.0;
const geo: qp.Geo = .{ .hid = 0, .nk = 0, .nv = 0, .qh = q_heads, .kvh = kv_heads, .nl = 0 };
const attention = qwen35.attention;
const Shape = qwen35.shapes.Shape;

/// A window's parents (-1: the cache): each row sees its own and its ancestors' window keys.
const Window = union(enum) { chain, tree: []const i8 };
/// One stream's cached positions, live rows, positions a page, whether pages take MT2 (`wholeMt2`: the whole cache).
const Case = struct { len: usize, rows: usize, ptok: usize, window: Window = .chain, mt2: bool = true };
const tree6 = [_]i8{ -1, 0, 0, 1, 2, 3 };
const cases = [_]Case{
    .{ .len = 8192, .rows = 1, .ptok = 256 },
    .{ .len = 122779, .rows = 1, .ptok = 48 },
    .{ .len = 9000, .rows = 3, .ptok = 48 },
    .{ .len = 32768, .rows = 5, .ptok = 256 },
    .{ .len = 40000, .rows = 6, .ptok = 512, .window = .{ .tree = &tree6 } },
    .{ .len = 65535, .rows = 16, .ptok = 256 },
    .{ .len = 131071, .rows = 2, .ptok = 16 },
    .{ .len = 131071, .rows = 11, .ptok = 256 },
    // the envelope's edges: the engine keeps the four-tile kernel
    .{ .len = 8191, .rows = 1, .ptok = 256, .mt2 = false },
    .{ .len = 131072, .rows = 2, .ptok = 256, .mt2 = false },
    .{ .len = 9000, .rows = 17, .ptok = 256, .mt2 = false },
    // past 131,071 pages keep the four-tile kernel; a whole cache takes MT2 where rowsThrough says
    .{ .len = 147456, .rows = 2, .ptok = 256, .mt2 = false },
    .{ .len = 147456, .rows = 8, .ptok = 256, .mt2 = false },
    .{ .len = 147456, .rows = 16, .ptok = 256, .mt2 = false },
    .{ .len = 262128, .rows = 2, .ptok = 256, .mt2 = false },
    .{ .len = 262128, .rows = 8, .ptok = 256, .mt2 = false },
    .{ .len = 262128, .rows = 16, .ptok = 256, .mt2 = false },
};

/// Whether the engine must take MT2 over the case's whole cache: as over pages, but 2-16 rows go through `many`.
fn wholeMt2(c: Case, many: usize) bool {
    if (c.rows < 2 or c.rows > 16 or c.len <= qwen35.shapes.mt2_rows_through) return c.mt2;
    return c.len <= many;
}

/// A planted fault: a spare page in the table, MT2 on the four-tile kernel's rows a block, the paged flag dropped.
const Plant = enum { none, page, tile, flat };

const Fns = struct {
    mt2: qwen35.mt2.Mt2,
    partial: cuda.Function, // e.fp8.attn_partial
    partial_whole: cuda.Function, // e.fp8.attn_partial8_whole
    rows: cuda.Function, // e.fp8.attn_rows
    rows_join: cuda.Function,
    rows_whole: cuda.Function, // e.fp8.attn_rows8_whole
    merge: cuda.Function, // e.fns.attn_merge
};

fn sees(c: Case, r: usize) u64 {
    return switch (c.window) {
        .chain => 0,
        .tree => |p| blk: {
            var bits: u64 = 0;
            var j: i8 = @intCast(r);
            while (j >= 0) : (j = p[@intCast(j)]) bits |= @as(u64, 1) << @intCast(j);
            break :blk bits;
        },
    };
}

fn ancestor(c: Case, r: usize) qp.Ancestor {
    return switch (c.window) {
        .chain => .{ .bits = 0, .depth = @intCast(r), .chain = 1 },
        .tree => .{ .bits = sees(c, r), .depth = 0, .chain = 0 },
    };
}

/// Row r's logical keys and the chunks the decode kernels split them into (qwen35.cuh's chunk_keys).
fn chunks(c: Case, r: usize) usize {
    const keys = c.len + (if (c.window == .chain) r + 1 else @popCount(sees(c, r)));
    const ck = @max(128, (keys + max_chunks * 128 - 1) / (max_chunks * 128) * 128);
    return (keys + ck - 1) / ck;
}

/// One case's device data: the cache once whole and once in shuffled pages among two random spares, the window.
const Staged = struct {
    c: Case,
    cap: usize,
    whole: u64,
    arena: u64,
    table: u64,
    planted: u64, // the table with page 0 on a spare
    q: u64,
    rowseg: u64,
    rowanc: u64,
    params: u64,
    total: usize, // the launch's rows: the window's bucket (Shape.init on a recorded window)
    segs: [3]qp.Seg, // the stream over its pages, over pages with the planted table, over the whole cache
    segs_d: [3]u64,
};

/// The one stream's segment: the whole cache, or its pages under `table`.
fn segment(c: Case, cap: usize, kv: u64, table: u64) qp.Seg {
    var seg: qp.Seg = .{ .kv = kv, .cap = @intCast(cap), .len = @intCast(c.len), .row0 = 0, .rows = @intCast(c.rows) };
    if (table != 0) {
        seg.pt = table;
        seg.ps = qp.blockBytes(f8, c.ptok, qp.attentions);
        seg.ptok = @intCast(c.ptok);
    }
    return seg;
}

fn stage(rig: *rig_.Rig, a: std.mem.Allocator, c: Case, total: usize, seed: u64) !Staged {
    var prng = std.Random.DefaultPrng.init(seed);
    const rng = prng.random();
    const cap = (c.len + c.rows + c.ptok - 1) / c.ptok * c.ptok;
    const cache = try a.alloc(u8, qp.blockBytes(f8, cap, qp.attentions));
    for (0..qp.attentions) |at| for (0..2) |s| for (0..kv_heads) |h| for (0..cap) |pos| qp.Fixture.fill(f8, rng, cache, qp.spans(f8, cap, at, s, h, pos));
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
    const planted = try a.dupe(u32, ids[0..n]);
    planted[0] = ids[n]; // a spare page's random bytes in place of keys 0 .. ptok - 1
    const q = try qp.randoms(a, rng, total * q_heads * hd);
    const rowseg = try a.alloc(i32, total);
    const rowanc = try a.alloc(qp.Ancestor, total);
    for (0..total) |r| {
        rowseg[r] = 0;
        rowanc[r] = ancestor(c, @min(r, c.rows - 1));
    }
    var params: [8]i32 = @splat(0);
    params[2] = @intCast(c.rows); // P[2]: the live rows (past_rows), P[3]: the windows, P[4]: recorded
    params[3] = 1;
    params[4] = 1;
    var st: Staged = .{
        .c = c,
        .cap = cap,
        .whole = try rig.input(cache),
        .arena = try rig.input(arena),
        .table = try rig.input(std.mem.sliceAsBytes(ids[0..n])),
        .planted = try rig.input(std.mem.sliceAsBytes(planted)),
        .q = try rig.input(std.mem.sliceAsBytes(q)),
        .rowseg = try rig.input(std.mem.sliceAsBytes(rowseg)),
        .rowanc = try rig.input(std.mem.sliceAsBytes(rowanc)),
        .params = try rig.input(std.mem.sliceAsBytes(&params)),
        .total = total,
        .segs = undefined,
        .segs_d = undefined,
    };
    st.segs = .{ segment(c, cap, st.arena, st.table), segment(c, cap, st.arena, st.planted), segment(c, cap, st.whole, 0) };
    for (st.segs, &st.segs_d) |sg, *d| d.* = try rig.input(std.mem.asBytes(&sg));
    return st;
}

/// A run's results: the merged rows of the live window and each live row's partials over its own chunks.
const Got = struct { out: []u8, pm: []u8, pl: []u8, po: []u8, mt2: bool, paged: bool };

/// The engine's decode attention for one window: its shape decisions, then cuda_forward.zig's three launches.
fn dispatch(rig: *rig_.Rig, a: std.mem.Allocator, s: cuda.Stream, fns: Fns, st: Staged, qualified: bool, paged: bool, plant: Plant, pm: u64, pl: u64, po: u64, out: u64) !Got {
    const c = st.c;
    const which: usize = if (!paged) 2 else if (plant == .page) 1 else 0;
    const segs = [_]qp.Seg{st.segs[which]};
    // cuda_engine.zig's forward: a recorded window of one stream, then its paged and tile decisions
    var shape = Shape.init(c.rows, 1, true, false, 1);
    shape.paged = attention.hasPages(&segs);
    shape.join = false; // one stream shares no pages
    var mt2 = fns.mt2;
    mt2.enabled = qualified;
    qwen35.shapes.useTiles(&shape, mt2, true, shape.prompt, c.rows, segs.len, c.len);
    try check.expect(@as(usize, shape.total) == st.total, "qwen35 mt2 paged: the engine launches {d} rows, the fixture staged {d}", .{ shape.total, st.total });
    var launched = shape;
    if (plant == .flat) launched.paged = false;
    var tiled = launched;
    if (plant == .tile) tiled.mt2 = false;
    const segs_d = st.segs_d[which];
    const total = st.total;
    const slots = total * q_heads * max_chunks;
    try rig.zero(pm, slots * 4);
    try rig.zero(pl, slots * 4);
    try rig.zero(po, slots * hd * 4);
    var args: cuda.Args = .{};
    inline for (.{ geo, st.q, segs_d, st.rowseg, st.rowanc, layer, st.params, scale, pm, pl, po }) |x| args.add(x);
    const partial_fn = attention.partial8(launched, .{ .paged = fns.partial, .whole = fns.partial_whole });
    try cuda.launch.launch(partial_fn, .{ .grid = .{ .x = @intCast(total), .y = max_chunks, .z = kv_heads }, .block = .{ .x = 128 } }, s, &args);
    const tile_rows = attention.tileRows(tiled, group);
    const groups = (total + tile_rows - 1) / tile_rows;
    var rows_args: cuda.Args = .{};
    inline for (.{ geo, st.q, segs_d, st.rowseg, st.rowanc, layer, st.params, scale, @as(c_int, @intCast(total)), pm, pl, po }) |x| rows_args.add(x);
    const rows_fn = attention.rows8(launched, .{ .w2whole = fns.mt2.w2whole, .mt2_paged = fns.mt2.paged, .mt2_whole = fns.mt2.whole, .join = fns.rows_join, .paged = fns.rows, .whole = fns.rows_whole });
    try cuda.launch.launch(rows_fn, .{ .grid = .{ .x = @intCast(groups), .y = max_chunks, .z = kv_heads }, .block = .{ .x = @intCast(attention.rows8Threads(launched)) } }, s, &rows_args);
    var merge_args: cuda.Args = .{};
    inline for (.{ geo, pm, pl, po, segs_d, st.rowseg, st.rowanc, st.params, out }) |x| merge_args.add(x);
    try cuda.launch.launch(fns.merge, .{ .grid = .{ .x = q_heads, .y = @intCast(total) }, .block = .{ .x = 32 } }, s, &merge_args);
    // the live rows' partials over their own chunks (the merge reads no other slot)
    var got: Got = .{ .out = try a.dupe(u8, try rig.bytes(out, c.rows * q_heads * hd * 2)), .pm = &.{}, .pl = &.{}, .po = &.{}, .mt2 = shape.mt2, .paged = shape.paged };
    const all_m = try a.dupe(u8, try rig.bytes(pm, slots * 4));
    const all_l = try a.dupe(u8, try rig.bytes(pl, slots * 4));
    const all_o = try a.dupe(u8, try rig.bytes(po, slots * hd * 4));
    var m: std.ArrayList(u8) = .empty;
    var l: std.ArrayList(u8) = .empty;
    var o: std.ArrayList(u8) = .empty;
    for (0..c.rows) |r| for (0..q_heads) |h| for (0..chunks(c, r)) |ch| {
        const sl = (r * q_heads + h) * max_chunks + ch;
        try m.appendSlice(a, all_m[sl * 4 ..][0..4]);
        try l.appendSlice(a, all_l[sl * 4 ..][0..4]);
        try o.appendSlice(a, all_o[sl * hd * 4 ..][0 .. hd * 4]);
    };
    got.pm = m.items;
    got.pl = l.items;
    got.po = o.items;
    return got;
}

fn same(x: Got, y: Got) bool {
    return std.mem.eql(u8, x.out, y.out) and std.mem.eql(u8, x.pm, y.pm) and std.mem.eql(u8, x.pl, y.pl) and std.mem.eql(u8, x.po, y.po);
}

fn sameAll(what: []const u8, got: Got, want: Got) !void {
    try check.sameBytes(what, got.out, want.out);
    try check.sameBytes(what, got.pm, want.pm);
    try check.sameBytes(what, got.pl, want.pl);
    try check.sameBytes(what, got.po, want.po);
}

pub fn run(gpu: check.Gpu) !void {
    const major = try gpu.ctx.attribute(.compute_capability_major);
    const minor = try gpu.ctx.attribute(.compute_capability_minor);
    const sm: u32 = @intCast(10 * major + minor);
    const sms: usize = @intCast(try gpu.ctx.attribute(.multiprocessor_count));
    // the engine's MT2 qualification on this device, with the existing test override's "1" (TF_CUDA_TEST_ATTN_MT2)
    if (!cuda.sm120_test_override.enabled(sm, sms, "1")) {
        std.debug.print("SKIP qwen35 mt2 paged: sm_{d} never takes MT2\n", .{sm});
        return;
    }
    var s = try cuda.Stream.init(gpu.d, false);
    defer s.deinit();
    var q35 = try cuda.Module.load(gpu.d, cuda.kernels.qwen35);
    defer q35.unload();
    var kv8 = try cuda.Module.load(gpu.d, cuda.kernels.qwen35_kv8);
    defer kv8.unload();
    // cuda_engine.zig's tables: Mt2.resolve on the 27B's geometry, e.fp8's rows and partials, e.fns' merge
    const fns: Fns = .{
        .mt2 = try qwen35.mt2.Mt2.resolve(kv8, sm, sms, true),
        .partial = try kv8.function("tf_q35_attn_partial8"),
        .partial_whole = try kv8.function("tf_q35_attn_partial8_whole"),
        .rows = try kv8.function("tf_q35_attn_rows8"),
        .rows_join = try kv8.function("tf_q35_attn_rows8_join"),
        .rows_whole = try kv8.function("tf_q35_attn_rows8_whole"),
        .merge = try q35.function("tf_q35_attn_merge"),
    };
    var red = std.enums.EnumArray(Plant, usize).initFill(0);
    var paged_mt2: usize = 0;
    var whole_only: usize = 0; // windows that take MT2 over the whole cache but the four-tile kernel over pages
    const many = qwen35.mt2.rowsThrough(sms, fns.mt2.w2);
    for (cases, 0..) |c, ci| {
        var arena = std.heap.ArenaAllocator.init(gpu.gpa);
        defer arena.deinit();
        const a = arena.allocator();
        var rig = rig_.Rig{ .gpu = gpu, .s = s };
        defer rig.deinit();
        const total: usize = Shape.init(c.rows, 1, true, false, 1).total;
        const st = try stage(&rig, a, c, total, 0x3d72 + ci);
        const slots = total * q_heads * max_chunks;
        const pm = try rig.scratch(slots * 4);
        const pl = try rig.scratch(slots * 4);
        const po = try rig.scratch(slots * hd * 4);
        const out = try rig.output(total * q_heads * hd * 2);
        const before = try a.dupe(u8, try rig.inputBytes());
        // the default path on this card (MT2 not qualified): the four-tile kernel over pages
        const want = try dispatch(&rig, a, s, fns, st, false, true, .none, pm, pl, po, out);
        try check.expect(!want.mt2 and want.paged, "qwen35 mt2 paged: the unqualified engine took MT2 at {d} keys, {d} rows", .{ c.len, c.rows });
        const got = try dispatch(&rig, a, s, fns, st, true, true, .none, pm, pl, po, out);
        try check.expect(got.mt2 == c.mt2 and got.paged, "qwen35 mt2 paged: the engine chose mt2={} at {d} keys, {d} rows, expected {}", .{ got.mt2, c.len, c.rows, c.mt2 });
        try sameAll("qwen35 mt2 paged: engine dispatch over pages against the four-tile kernel", got, want);
        for (0..2) |_| try sameAll("qwen35 mt2 paged: a repeat", try dispatch(&rig, a, s, fns, st, true, true, .none, pm, pl, po, out), got);
        const flat = try dispatch(&rig, a, s, fns, st, true, false, .none, pm, pl, po, out);
        const whole_mt2 = wholeMt2(c, many);
        try check.expect(flat.mt2 == whole_mt2 and !flat.paged, "qwen35 mt2 paged: the whole cache's dispatch chose mt2={} at {d} keys, {d} rows, expected {}", .{ flat.mt2, c.len, c.rows, whole_mt2 });
        try sameAll("qwen35 mt2 paged: pages against the whole cache", got, flat);
        if (whole_mt2 and !c.mt2) {
            whole_only += 1;
            for (0..2) |_| try sameAll("qwen35 mt2 paged: a whole-cache repeat", try dispatch(&rig, a, s, fns, st, true, false, .none, pm, pl, po, out), flat);
        }
        if (c.mt2) {
            paged_mt2 += 1;
            // red controls: each must change what the engine's paged MT2 call returns
            for ([_]Plant{ .page, .tile, .flat }) |p| {
                if (p == .tile and c.rows <= 32 / group) continue; // one block holds every row either way
                const bad = try dispatch(&rig, a, s, fns, st, true, true, p, pm, pl, po, out);
                const differs = !same(bad, want);
                try check.expect(differs, "qwen35 mt2 paged: control {t} still matched (control missed) at {d} keys, {d} rows", .{ p, c.len, c.rows });
                red.getPtr(p).* += 1;
            }
        }
        try check.expect(try rig.intact() and !rig.overlap() and std.mem.eql(u8, before, try rig.inputBytes()), "qwen35 mt2 paged: a launch changed an input or guard", .{});
        std.debug.print("PASS qwen35 mt2 paged {d} keys, {d} rows ({d} launched), {d}-position pages, {t}: engine chose {s} over pages, {s} over the whole cache; merged rows and partials == the four-tile kernel's and the whole cache's, three repeats, guards\n", .{ c.len, c.rows, total, c.ptok, std.meta.activeTag(c.window), if (got.mt2) "MT2" else "the four-tile kernel", if (flat.mt2) "MT2" else "the four-tile kernel" });
    }
    try check.expect(paged_mt2 > 0 and red.get(.page) == paged_mt2 and red.get(.flat) == paged_mt2 and red.get(.tile) > 0, "qwen35 mt2 paged: a control never fired", .{});
    try check.expect(many == qwen35.shapes.mt2_rows_through or whole_only > 0, "qwen35 mt2 paged: 2-16 rows go through {d} on this card, but no whole-cache case took MT2 past 131,071", .{many});
    std.debug.print("PASS qwen35 mt2 paged: {d} paged MT2 windows, {d} whole-cache MT2 windows past 131,071 (2-16 rows through {d} on this card); controls RED as planted (spare page in the table {d}x, four-tile rows a block {d}x, paged flag dropped {d}x)\n", .{ paged_mt2, whole_only, many, red.get(.page), red.get(.tile), red.get(.flat) });
}
