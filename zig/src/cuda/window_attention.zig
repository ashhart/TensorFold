//! window_attention.cu's sliding-window attention for every CUDA family: decode rows over a ring of keys.
const std = @import("std");
const kernels = @import("kernels.zig");
const module = @import("module.zig");
const launch_ = @import("launch.zig");
const stream_ = @import("stream.zig");

const Driver = @import("driver.zig").Driver;
const Module = module.Module;
const Function = module.Function;
const Stream = stream_.Stream;

/// A Window's `pg` (win 0, 128's prompt, 256, 512): caches name a layer in page 0, `table` rows of ids a slot.
pub const Pages = struct { table: u64, page_elems: usize, tokens: usize, stride: usize = 0 };

/// A row's heads and keys (pos - win, pos] (win 0: all) at cache row slot * ring + key % ring; p32: wide P in halves.
pub const Window = struct { h: usize, hk: usize, d: usize, win: usize, ring: usize, scale: f32, p32: bool = false, pg: ?Pages = null };

/// Positions a head dim 256 page holds (a multiple of): the decode chunk, so a chunk and a prompt tile stay in a page.
pub const page_unit = chunk_keys;

/// Keys a prompt tile (window_rows.cuh's BN): a paged tile takes one page base, so prompt pages hold whole tiles.
pub const prompt_tile = 32;

/// Pages any paged kernel reads or `put` writes: a wide head dim, a position count, i64 steps; a window at 256 only.
fn pageShape(w: Window) bool {
    const p = w.pg orelse return true;
    return wide(w.d) and (w.win == 0 or w.d == 256) and p.tokens > 0 and p.page_elems <= std.math.maxInt(i63);
}

/// Head dim 256 decode pages hold whole chunks; 512's decode looks up each key's page (prompt rows: promptShape).
fn pagedShape(w: Window) bool {
    const p = w.pg orelse return true;
    return pageShape(w) and (w.d != 256 or p.tokens % page_unit == 0);
}

/// Prompt rows at either head dim: a 32-key tile takes one page base, so pages hold whole tiles (prompt_tile).
fn promptShape(w: Window) bool {
    const p = w.pg orelse return true;
    return pageShape(w) and p.tokens % prompt_tile == 0;
}

/// Head dims window_rows.cu serves, with any query heads a key head up to 16.
pub fn wide(d: usize) bool {
    return d == 256 or d == 512;
}

fn wideShape(w: Window) bool {
    return wide(w.d) and w.h > 0 and w.hk > 0 and w.h % w.hk == 0 and w.h / w.hk <= 16;
}

/// window_rows.cu's decode chunk: keys [c * chunk_keys, (c + 1) * chunk_keys), merged in chunk order.
pub const chunk_keys = 256;
/// The head dim 512 decode partials' staged K and V tiles: two of 32 keys.
pub const staged_smem: u32 = 2 * 32 * 512 * 2;
/// The partial blocks a decode launch aims for (rows x key heads x grid z): every SM a few blocks.
const part_target = 1024;
/// Prompt rows' dynamic shared bytes at 256 and 512: 4 or 2 slots of 32 keys, then the warps' partial scores.
const rows_smem = [_]u32{ 4 * 32 * 32 * 16 + 8 * 16 * 32 * 4, 2 * 32 * 64 * 16 + 8 * 16 * 32 * 4 };

/// The prompt kernel's instances: head dim 128, 8 warps, 4 or 8 query heads a block (`hpc`), 8 staging slots.
const prompt_name = "_ZN16tf_window_prompt12wattn_kernelILi128ELi8ELi{d}ELi8EEEvPK13__nv_bfloat16S3_S3_PS1_iiiiifii";
const prompt_smem: u32 = 8 * 32 * 16 * 16; // NS * HALF * (D / 8) uint4
/// tf_window_decode_tc: four warps' K and V slots of 32 keys (64 KiB), reused for the warps' partials.
const tc_smem: u32 = 4 * 2 * 32 * 16 * 16;

pub const WindowAttention = struct {
    /// Launch each attention kernel as a dependent launch (TF_GEMMA4_PDL; Gemma 4 sets it for prompt and decode).
    pdl: bool = false,

    mod: Module,
    part_fn: Function,
    merge_fn: Function,
    tc_fn: Function,
    prompt_fns: [2]Function, // 4, then 8 query heads a block
    prompt_pg_fns: [2]Function, // the same over a stream's pages (tf_window_prompt_h4_pg, _h8_pg)
    rows: Module, // window_rows.cu
    pages: ?Module = null, // window_pages.cu (loadPages): window_rows.cuh over paged caches
    put_fn: ?Function = null, // tf_wrows_put: rows into paged caches
    wide_fns: [rows_smem.len]Wide,

    /// window_rows.cu's kernels at one head dim: decode partials and merge, prompt rows (bf16 P, then P32).
    pub const Wide = struct { part: Function, merge: Function, prompt: [2]Function, paged: ?Paged = null };

    /// The kernels over paged caches: decode partials, their merge, prompt rows (P as bf16, then P32; null: none).
    pub const Paged = struct { part: Function, merge: Function, prompt: [2]?Function = .{ null, null } };

    pub fn load(d: *const Driver) !WindowAttention {
        if (!kernels.available) return error.BuiltWithoutKernels;
        var mod = try Module.load(d, kernels.window_attention);
        errdefer mod.unload();
        var p: [2]Function = undefined;
        var pp: [2]Function = undefined;
        inline for (.{ 4, 8 }, 0..) |hpc, i| {
            p[i] = try mod.function(std.fmt.comptimePrint(prompt_name, .{hpc}));
            try p[i].allowDynamicShared(prompt_smem);
            pp[i] = try mod.function(std.fmt.comptimePrint("tf_window_prompt_h{d}_pg", .{hpc}));
            try pp[i].allowDynamicShared(prompt_smem);
        }
        var rows = try Module.load(d, kernels.window_rows);
        errdefer rows.unload();
        var wf: [rows_smem.len]Wide = undefined;
        inline for (.{ 256, 512 }, &wf, rows_smem) |dim, *f, smem| {
            f.* = .{ .part = try rows.function(std.fmt.comptimePrint("tf_wrows_part_{d}", .{dim})), .merge = try rows.function(std.fmt.comptimePrint("tf_wrows_merge_{d}", .{dim})), .prompt = .{ try rows.function(std.fmt.comptimePrint("tf_wrows_prompt_{d}", .{dim})), try rows.function(std.fmt.comptimePrint("tf_wrows_prompt_{d}_p32", .{dim})) } };
            for (f.prompt) |pf| try pf.allowDynamicShared(smem);
            if (dim == 512) try f.part.allowDynamicShared(staged_smem);
        }
        return .{ .mod = mod, .part_fn = try mod.function("tf_window_part"), .merge_fn = try mod.function("tf_window_merge"), .tc_fn = tc: {
            const f = try mod.function("tf_window_decode_tc");
            try f.allowDynamicShared(tc_smem);
            break :tc f;
        }, .prompt_fns = p, .prompt_pg_fns = pp, .rows = rows, .wide_fns = wf };
    }

    /// Loads window_pages.cu: decode, prompt rows (bf16 P and P32) and `put` over caches in pages (head dims 256, 512).
    pub fn loadPages(g: *WindowAttention, d: *const Driver) !void {
        if (g.pages != null) return;
        var pages = try Module.load(d, kernels.window_pages);
        errdefer pages.unload();
        const p: Paged = .{ .part = try pages.function("tf_wrows_part_256_pg"), .merge = try pages.function("tf_wrows_merge_256_pg"), .prompt = .{ try pages.function("tf_wrows_prompt_256_pg"), try pages.function("tf_wrows_prompt_256_p32_pg") } };
        for (p.prompt) |pf| try pf.?.allowDynamicShared(rows_smem[0]);
        const p512: Paged = .{ .part = try pages.function("tf_wrows_part_512_pg"), .merge = try pages.function("tf_wrows_merge_512_pg"), .prompt = .{ try pages.function("tf_wrows_prompt_512_pg"), try pages.function("tf_wrows_prompt_512_p32_pg") } };
        try p512.part.allowDynamicShared(staged_smem);
        for (p512.prompt) |pf| try pf.?.allowDynamicShared(rows_smem[1]);
        g.put_fn = try pages.function("tf_wrows_put");
        g.wide_fns[0].paged = p;
        g.wide_fns[1].paged = p512;
        g.pages = pages;
    }

    pub fn unload(g: *WindowAttention) void {
        if (g.pages) |*p| p.unload();
        g.rows.unload();
        g.mod.unload();
    }

    /// The dynamic shared bytes window_rows.cu's prompt rows take at head dim d.
    pub fn promptShared(d: usize) u32 {
        return rows_smem[@intFromBool(d == 512)];
    }

    pub fn wideFns(g: *const WindowAttention, d: usize) *const Wide {
        return &g.wide_fns[@intFromBool(d == 512)];
    }

    /// Chunks a wide decode row's keys can touch: the window's, or (win 0) the ring's or linear cache's positions.
    pub fn chunks(w: Window) usize {
        return if (w.win > 0) (w.win + chunk_keys - 2) / chunk_keys + 1 else (w.ring + chunk_keys - 1) / chunk_keys;
    }

    /// Chunks a row at `p` has partials in (window_rows_fault.cuh's liveChunks): no window, up to its own; else all.
    pub fn liveChunks(w: Window, p: usize) usize {
        return if (w.win > 0) chunks(w) else @min(chunks(w), p / chunk_keys + 1);
    }

    /// Grid z of a decode's partials: from the rows alone, so a graph keeps its launch (window_rows_part.cuh's stride).
    pub fn partBlocks(rows: usize, groups: usize, all: usize) usize {
        return std.math.clamp((part_target + rows * groups - 1) / (rows * groups), 1, all);
    }

    /// Key tiles a decode row's window can touch (its partials a key head).
    pub fn tiles(w: Window) usize {
        return if (w.win > 0) (w.win + 62) / 64 + 1 else (w.ring + 63) / 64 + 1;
    }

    /// The fp32 partials `decode` writes for up to `rows` rows: o, then m and l.
    pub fn scratchBytes(w: Window, rows: usize) usize {
        if (wide(w.d)) {
            const parts = rows * w.hk * chunks(w) * (w.h / w.hk);
            return parts * w.d * 4 + 2 * parts * 4;
        }
        if (w.d == 128) return 16; // the tensor-core form keeps its partials in shared memory
        const parts = rows * w.hk * tiles(w) * (w.h / w.hk);
        return parts * w.d * 4 + 2 * parts * 4;
    }

    /// n rows q [n, h, d] at pos/slot (int32 [n]) -> out [n, h, d]; `scratch`: scratchBytes(w, n) (d != 128).
    pub fn decode(g: *const WindowAttention, s: Stream, q: u64, kc: u64, vc: u64, out: u64, pos: u64, slot: ?u64, w: Window, scratch: u64, n: usize) !void {
        if (wide(w.d)) return decodeWith(g.wideFns(w.d), s, q, kc, vc, out, pos, slot, w, scratch, n, g.pdl);
        if (w.hk == 0 or w.h % w.hk != 0 or w.h / w.hk > 16 or w.d > 128 or w.ring == 0 or w.pg != null) return error.WindowShape;
        if (w.win == 0 and w.ring > 4096) return error.WindowShape; // an unwindowed row's tiles come from the ring
        if (n == 0) return;
        if (w.d == 128) { // tensor cores; the heads of a row are one mma tile
            var c: launch_.Args = .{};
            for ([_]u64{ q, kc, vc, out, pos, slot orelse 0 }) |v| c.add(v);
            c.add(@as(i32, @intCast(w.h)));
            c.add(@as(i32, @intCast(w.hk)));
            c.add(@as(i32, @intCast(w.win)));
            c.add(@as(i64, @intCast(w.ring)));
            c.add(w.scale);
            return launch_.launch(g.tc_fn, .{ .grid = .{ .x = @intCast(n), .y = @intCast(w.hk), .z = 1 }, .block = .{ .x = 128 }, .shared = tc_smem, .pdl = g.pdl }, s, &c);
        }
        const t = tiles(w);
        const parts = n * w.hk * t * (w.h / w.hk);
        const po = scratch;
        const pm = po + parts * w.d * 4;
        const pl = pm + parts * 4;
        var a: launch_.Args = .{};
        for ([_]u64{ q, kc, vc, pos, slot orelse 0, po, pm, pl }) |v| a.add(v);
        a.add(@as(i32, @intCast(w.h)));
        a.add(@as(i32, @intCast(w.hk)));
        a.add(@as(i32, @intCast(w.d)));
        a.add(@as(i32, @intCast(w.win)));
        a.add(@as(i64, @intCast(w.ring)));
        a.add(w.scale);
        try launch_.launch(g.part_fn, .{ .grid = .{ .x = @intCast(n), .y = @intCast(w.hk), .z = @intCast(t) }, .block = .{ .x = 256 }, .pdl = g.pdl }, s, &a);
        var b: launch_.Args = .{};
        for ([_]u64{ po, pm, pl, out }) |v| b.add(v);
        b.add(@as(i32, @intCast(w.h)));
        b.add(@as(i32, @intCast(w.hk)));
        b.add(@as(i32, @intCast(w.d)));
        b.add(@as(i32, @intCast(t)));
        try launch_.launch(g.merge_fn, .{ .grid = .{ .x = @intCast(n), .y = @intCast(w.hk), .z = 1 }, .block = .{ .x = 256 }, .pdl = g.pdl }, s, &b);
    }

    /// Wide decode rows by `f` (wideFns, or the contract's controls): chunk partials (scratchBytes), their merge.
    pub fn decodeWith(f: *const Wide, s: Stream, q: u64, kc: u64, vc: u64, out: u64, pos: u64, slot: ?u64, w: Window, scratch: u64, n: usize, pdl: bool) !void {
        if (!wideShape(w) or w.ring == 0 or w.ring > std.math.maxInt(i32) or !pagedShape(w)) return error.WindowShape;
        const pf = if (w.pg != null) f.paged orelse return error.WindowShape else null;
        if (n == 0) return;
        const t = chunks(w);
        const parts = n * w.hk * t * (w.h / w.hk);
        const po = scratch;
        const pm = po + parts * w.d * 4;
        const pl = pm + parts * 4;
        var a: launch_.Args = .{};
        for ([_]u64{ q, kc, vc, pos, slot orelse 0, po, pm, pl }) |v| a.add(v);
        a.add(@as(i32, @intCast(w.h)));
        a.add(@as(i32, @intCast(w.hk)));
        a.add(@as(i32, @intCast(w.win)));
        a.add(@as(i64, @intCast(w.ring)));
        a.add(w.scale);
        a.add(@as(i32, @intCast(t))); // the partials' chunks a row: grid z no longer counts them
        if (w.pg) |p| addPages(&a, p, true);
        const pairs = if (w.d == 512) (w.h / w.hk + 3) / 4 else 1; // head dim 512: a block 4 query heads
        const z = partBlocks(n, w.hk * pairs, t);
        try launch_.launch(if (pf) |x| x.part else f.part, .{ .grid = .{ .x = @intCast(n), .y = @intCast(w.hk * pairs), .z = @intCast(z) }, .block = .{ .x = 256 }, .shared = if (w.d == 512) staged_smem else 0, .pdl = pdl }, s, &a);
        var b: launch_.Args = .{};
        for ([_]u64{ po, pm, pl, out }) |v| b.add(v);
        b.add(@as(i32, @intCast(w.h)));
        b.add(@as(i32, @intCast(w.hk)));
        b.add(@as(i32, @intCast(t)));
        for ([_]u64{ q, kc, vc, pos, slot orelse 0 }) |v| b.add(v);
        b.add(@as(i32, @intCast(w.win)));
        b.add(@as(i64, @intCast(w.ring)));
        b.add(w.scale);
        if (w.pg) |p| addPages(&b, p, true);
        try launch_.launch(if (pf) |x| x.merge else f.merge, .{ .grid = .{ .x = @intCast(n), .y = @intCast(w.hk), .z = @intCast(w.h / w.hk * w.d / 256) }, .block = .{ .x = 256 }, .pdl = pdl }, s, &b);
    }

    /// A paged kernel's trailing arguments: the table, elements a page, positions a page, and (decode) entries a slot.
    fn addPages(a: *launch_.Args, p: Pages, strided: bool) void {
        a.add(p.table);
        a.add(@as(i64, @intCast(p.page_elems)));
        a.add(@as(i32, @intCast(p.tokens)));
        if (strided) a.add(@as(i32, @intCast(p.stride)));
    }

    /// n rows k, v [n, hk * d] bf16 into the paged caches kc/vc (a layer's part of page 0) at pos/slot (int32 [n]).
    pub fn put(g: *const WindowAttention, s: Stream, k: u64, v: u64, kc: u64, vc: u64, pos: u64, slot: u64, w: Window, n: usize) !void {
        const p = w.pg orelse return error.WindowShape;
        if (p.tokens == 0 or p.page_elems > std.math.maxInt(i63)) return error.WindowShape; // any position count and window
        if ((w.hk * w.d) % 8 != 0) return error.WindowShape; // 16-byte rows at any head dim (Kolibri's 128 too)
        if (n == 0) return;
        var a: launch_.Args = .{};
        for ([_]u64{ k, v, kc, vc, pos, slot, p.table }) |x| a.add(x);
        a.add(@as(i64, @intCast(p.page_elems)));
        a.add(@as(i32, @intCast(p.tokens)));
        a.add(@as(i32, @intCast(p.stride)));
        a.add(@as(i32, @intCast(w.hk * w.d)));
        try launch_.launch(g.put_fn orelse return error.WindowShape, .{ .grid = .{ .x = @intCast(n) }, .block = .{ .x = 128 }, .pdl = g.pdl }, s, &a);
    }

    /// n prompt rows of one stream at p0, p0 + 1, ... (d 128): kc/vc its ring, key p at row p % ring, or (pg) pages.
    pub fn prompt(g: *const WindowAttention, s: Stream, q: u64, kc: u64, vc: u64, out: u64, p0: usize, n: usize, w: Window) !void {
        if (wide(w.d)) return g.promptRows(s, q, kc, vc, out, p0, n, w, null);
        const grp = w.h / w.hk;
        if (w.d != 128 or w.hk == 0 or w.h % w.hk != 0 or grp % 4 != 0) return error.WindowShape;
        if (w.pg) |pg| if (w.win != 0 or pg.tokens == 0 or pg.page_elems > std.math.maxInt(i63)) return error.WindowShape;
        if (n == 0) return;
        const hpc: usize = if (grp % 8 == 0) 8 else 4;
        var a: launch_.Args = .{};
        for ([_]u64{ q, kc, vc, out }) |v| a.add(v);
        for ([_]usize{ p0, n, w.h, w.hk, grp }) |v| a.add(@as(i32, @intCast(v)));
        a.add(w.scale);
        a.add(@as(i32, @intCast(w.win)));
        a.add(@as(i32, @intCast(w.ring)));
        if (w.pg) |pg| addPages(&a, pg, false);
        const rows = 16 * (8 / hpc);
        const cfg: launch_.Config = .{ .grid = .{ .x = @intCast((n + rows - 1) / rows), .y = @intCast(w.hk * (grp / hpc)), .z = 1 }, .block = .{ .x = 256 }, .shared = prompt_smem, .pdl = g.pdl };
        try launch_.launch((if (w.pg != null) g.prompt_pg_fns else g.prompt_fns)[if (hpc == 8) 1 else 0], cfg, s, &a);
    }

    /// Wide prompt rows, G up to 16; row i's last key hi[i] (int32, in [p0 + i, p0 + n)) or its position (null).
    pub fn promptRows(g: *const WindowAttention, s: Stream, q: u64, kc: u64, vc: u64, out: u64, p0: usize, n: usize, w: Window, hi: ?u64) !void {
        if (!wide(w.d)) return error.WindowShape;
        return promptWith(g.wideFns(w.d), s, q, kc, vc, out, p0, n, w, hi, g.pdl);
    }

    /// promptRows by `f` (wideFns, or the contract's controls).
    pub fn promptWith(f: *const Wide, s: Stream, q: u64, kc: u64, vc: u64, out: u64, p0: usize, n: usize, w: Window, hi: ?u64, pdl: bool) !void {
        const grp = if (w.hk > 0) w.h / w.hk else 0;
        if (!wideShape(w) or p0 + n > std.math.maxInt(i32) or !promptShape(w)) return error.WindowShape;
        var paged: ?Function = null;
        if (w.pg != null) { // the head dim has this P's paged twin
            paged = (f.paged orelse return error.WindowShape).prompt[@intFromBool(w.p32)] orelse return error.WindowShape;
        }
        if (n == 0) return;
        const ng = 1024 / w.d; // 16-row groups a block: 8 warps, a 128-dim slice each
        const hb = if (grp % ng == 0) ng else 1;
        const rows = 16 * (ng / hb);
        var a: launch_.Args = .{};
        for ([_]u64{ q, kc, vc, out, hi orelse 0 }) |v| a.add(v);
        for ([_]usize{ p0, n, w.h, w.hk, grp }) |v| a.add(@as(i32, @intCast(v)));
        a.add(w.scale);
        a.add(@as(i32, @intCast(w.win)));
        a.add(@as(i32, @intCast(w.ring)));
        if (w.pg) |p| addPages(&a, p, false);
        const cfg: launch_.Config = .{ .grid = .{ .x = @intCast((n + rows - 1) / rows), .y = @intCast(w.hk * (grp / hb)), .z = 1 }, .block = .{ .x = 256 }, .shared = promptShared(w.d), .pdl = pdl };
        try launch_.launch(paged orelse f.prompt[@intFromBool(w.p32)], cfg, s, &a);
    }
};

test "paged shapes: head dim 256 pages hold whole chunks, with or without a window; 512's any count, no window" {
    var w: Window = .{ .h = 16, .hk = 1, .d = 512, .win = 0, .ring = 4096, .scale = 1, .pg = .{ .table = 0, .page_elems = 37 * 512, .tokens = 37 } };
    try std.testing.expect(pagedShape(w));
    w.win = 1024;
    try std.testing.expect(!pagedShape(w));
    w.win = 0;
    w.d = 256;
    try std.testing.expect(!pagedShape(w));
    w.pg.?.tokens = 512;
    try std.testing.expect(pagedShape(w));
    w.win = 1024; // a sliding layer on pages
    try std.testing.expect(pagedShape(w));
    w.win = 0;
    w.d = 128;
    try std.testing.expect(!pagedShape(w));
    w.d = 512;
    w.pg.?.tokens = 0;
    try std.testing.expect(!pagedShape(w));
}

test "paged prompt rows: pages of whole 32-key tiles at head dims 256 (a window too) and 512 (no window)" {
    var w: Window = .{ .h = 16, .hk = 4, .d = 256, .win = 0, .ring = 0, .scale = 1, .pg = .{ .table = 0, .page_elems = 32 * 1024, .tokens = 32 } };
    try std.testing.expect(promptShape(w) and !pagedShape(w));
    w.win = 1024;
    try std.testing.expect(promptShape(w));
    w.win = 0;
    w.pg.?.tokens = 48;
    try std.testing.expect(!promptShape(w) and pageShape(w)); // `put` places rows in pages of any count
    w.pg.?.tokens = 64;
    w.d = 512;
    try std.testing.expect(promptShape(w));
    w.win = 1024;
    try std.testing.expect(!promptShape(w));
    w.win = 0;
    w.d = 128;
    try std.testing.expect(!promptShape(w));
}

test "wide geometry rejects empty heads and preserves all sixteen GQA ratios" {
    for ([_]usize{ 256, 512 }) |d| for (0..18) |ratio| {
        const w: Window = .{ .h = 2 * ratio, .hk = 2, .d = d, .win = 0, .ring = 4096, .scale = 1 };
        try std.testing.expectEqual(ratio > 0 and ratio <= 16, wideShape(w));
    };
    var w: Window = .{ .h = 3, .hk = 2, .d = 256, .win = 0, .ring = 4096, .scale = 1 };
    try std.testing.expect(!wideShape(w));
    w.hk = 0;
    try std.testing.expect(!wideShape(w));
    w.hk = 1;
    w.d = 0;
    try std.testing.expect(!wideShape(w));
}

test "a row's live chunks: no window, only its own position's (positions 0, 255, 256, 1000, 32767); a window, every one" {
    const WA = WindowAttention;
    for ([_]usize{ 32768, 131072 }) |context| {
        const w: Window = .{ .h = 16, .hk = 1, .d = 512, .win = 0, .ring = context, .scale = 1 };
        try std.testing.expectEqual(context / chunk_keys, WA.chunks(w)); // 128 or 512 chunks a row's merge looped over
        for ([_]usize{ 0, 255, 256, 1000, 32767 }, [_]usize{ 1, 1, 2, 4, 128 }) |p, live| try std.testing.expectEqual(live, WA.liveChunks(w, p));
    }
    const windowed: Window = .{ .h = 16, .hk = 8, .d = 256, .win = 1024, .ring = 1536, .scale = 1 };
    try std.testing.expectEqual(WA.chunks(windowed), WA.liveChunks(windowed, 0));
    try std.testing.expectEqual(WA.chunks(windowed), WA.liveChunks(windowed, 100000));
}

test "a decode launch's partial blocks: from the row count alone, never past the chunks or below one" {
    const WA = WindowAttention;
    try std.testing.expectEqual(@as(usize, 128), WA.partBlocks(1, 1, 128)); // one row: every chunk its own block
    try std.testing.expectEqual(@as(usize, 16), WA.partBlocks(16, 4, 128));
    try std.testing.expectEqual(@as(usize, 4), WA.partBlocks(64, 4, 128));
    try std.testing.expectEqual(@as(usize, 256), WA.partBlocks(4, 1, 512));
    try std.testing.expectEqual(@as(usize, 1), WA.partBlocks(2048, 8, 128));
    try std.testing.expectEqual(@as(usize, 6), WA.partBlocks(1, 8, 6)); // a window's few chunks: all of them
}
