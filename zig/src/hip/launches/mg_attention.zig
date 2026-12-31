//! Muse Glimmer verbatim BF16 GQA-16 attention on gfx12 (muse_glimmer/attention.hip): 32 Q heads over 2 KV heads.

const std = @import("std");
const caps = @import("../caps.zig");
const kernels = @import("../kernels.zig");
const Launcher = @import("../launches.zig").Launcher;
const Module = @import("../module.zig").Module;
const Function = @import("../module.zig").Function;
const util = @import("util.zig");
const qk_mod = @import("mg_attention_qk.zig");
const S = util.S;
const Args = util.Args;
const Error = util.Error;
const dim = util.dim;
const invalid = util.invalid;

pub const QkParams = qk_mod.QkParams;
pub const decodeQk = qk_mod.decodeQk;
pub const decodeQkWith = qk_mod.decodeQkWith;
pub const verifyForQk = qk_mod.verifyForQk;
pub const verifyQkWith = qk_mod.verifyQkWith;

pub const heads = 32;
pub const kv_heads = 2;
pub const d = 128;
/// Keys a page. Pages hold WMMA fragments in order (attention.hpp's k_at / v_at): see kAt and vAt.
pub const page = 64;
/// Bf16 elements of one page of one KV head, K or V.
pub const page_elems = page * d;

/// Element of a K page at key `key` (0..63), dim `e`: fragment 8 (key / 16) + e / 16, lane key % 16 + 16 (e bit 3).
pub fn kAt(key: usize, e: usize) usize {
    return (((key >> 4) * 8 + (e >> 4)) * 32 + ((e >> 3) & 1) * 16 + (key & 15)) * 8 + (e & 7);
}

/// Element of a V page holding key `key`, dim `e`: fragment 4 (e / 16) + key / 16, lane e % 16 + 16 (key bit 3).
pub fn vAt(key: usize, e: usize) usize {
    return (((e >> 4) * 4 + (key >> 4)) * 32 + ((key >> 3) & 1) * 16 + (e & 15)) * 8 + (key & 7);
}

/// A q, gate or out row's least stride: head h at h * 128 bf16 (k and v rows: KV head h at h * 128).
pub const q_width = heads * d;
pub const kv_width = kv_heads * d;
/// Rows a verify group holds at most: consecutive rows of one sequence.
pub const group_rows = 16;
const long_pos = 65536;

/// attention_abi.hpp's PrefillArgs: one sequence's rows at positions p0 .. p0 + rows - 1 over its page table.
pub const PrefillArgs = extern struct {
    q: u64,
    kpool: u64,
    vpool: u64,
    table: u64,
    gate: u64 = 0,
    out: u64,
    q_ld: c_int,
    g_ld: c_int,
    o_ld: c_int,
    wrap: c_int,
    count: c_uint,
    rows: c_int,
    p0: c_int,
    window: c_int,
    sm_scale: f32,
    pad: c_int = 0,
    p0_dev: u64 = 0,
};

/// A decode or verify row: its position and the row of `tables` its sequence's pages are in.
pub const RowMeta = extern struct { pos: c_int, seq: c_int };

/// A verify group: `rows` consecutive rows of one sequence from `first`, at most group_rows.
pub const Group = extern struct { first: c_int, rows: c_int };

/// attention_abi.hpp's DecodeArgs, for decode and verify: partials of each row's chunks into part_o and part_ml.
pub const DecodeArgs = extern struct {
    q: u64,
    kpool: u64,
    vpool: u64,
    tables: u64,
    meta: u64,
    groups: u64 = 0,
    part_o: u64,
    part_ml: u64,
    q_ld: c_int,
    table_ld: c_int,
    wrap: c_int,
    count: c_uint,
    window: c_int,
    max_chunks: c_int,
    sm_scale: f32,
    pad: c_int = 0,
};

/// attention_abi.hpp's MergeArgs: each row's chunks in order, then out = o / l (x sigmoid(gate)).
pub const MergeArgs = extern struct {
    part_o: u64,
    part_ml: u64,
    meta: u64,
    gate: u64 = 0,
    out: u64,
    g_ld: c_int,
    o_ld: c_int,
    window: c_int,
    max_chunks: c_int,
};

/// attention_abi.hpp's KvWriteArgs: row r's K and V at meta[r].pos into its sequence's pages (kAt, vAt).
pub const KvWriteArgs = extern struct {
    k: u64,
    v: u64,
    meta: u64,
    tables: u64,
    kpool: u64,
    vpool: u64,
    ld: c_int,
    table_ld: c_int,
    wrap: c_int,
    count: c_uint,
    rows: c_int,
    pad: c_int = 0,
};

comptime {
    std.debug.assert(@sizeOf(PrefillArgs) == 96);
    std.debug.assert(@sizeOf(DecodeArgs) == 96);
    std.debug.assert(@sizeOf(MergeArgs) == 56);
    std.debug.assert(@sizeOf(KvWriteArgs) == 72);
    std.debug.assert(@sizeOf(RowMeta) == 8 and @sizeOf(Group) == 8);
    std.debug.assert(@offsetOf(PrefillArgs, "q_ld") == 48 and @offsetOf(PrefillArgs, "sm_scale") == 80 and @offsetOf(PrefillArgs, "p0_dev") == 88);
    std.debug.assert(@offsetOf(DecodeArgs, "q_ld") == 64 and @offsetOf(DecodeArgs, "sm_scale") == 88);
    std.debug.assert(@offsetOf(KvWriteArgs, "ld") == 48 and @offsetOf(KvWriteArgs, "rows") == 64);
}

/// The verbatim BF16 entries; `served` is false off gfx12, whose WMMA bodies are empty, and every launch refuses.
pub const Kernels = struct {
    prefill: Function,
    decode: Function,
    decode_max: Function,
    verify: Function,
    verify_8w: Function,
    verify_max: Function,
    verify_max_8w: Function,
    prefix_max: Function,
    merge: Function,
    merge128: Function,
    kv_write: Function,
    qk: qk_mod.QkKernels,
    served: bool,

    pub fn load(m: Module) Error!Kernels {
        return .{
            .prefill = try m.function("tf_mg_attn_prefill_bf16"),
            .decode = try m.function("tf_mg_attn_decode_bf16"),
            .decode_max = try m.function("tf_mg_attn_decode_max_bf16"),
            .verify = try m.function("tf_mg_attn_verify_bf16"),
            .verify_8w = try m.function("tf_mg_attn_verify_bf16_8w"),
            .verify_max = try m.function("tf_mg_attn_verify_max_bf16"),
            .verify_max_8w = try m.function("tf_mg_attn_verify_max_bf16_8w"),
            .prefix_max = try m.function("tf_mg_attn_prefix_max"),
            .merge = try m.function("tf_mg_attn_merge"),
            .merge128 = try m.function("tf_mg_attn_merge128"),
            .kv_write = try m.function("tf_mg_kv_write_bf16"),
            .qk = try qk_mod.QkKernels.load(m),
            .served = if (caps.Caps.of(kernels.arch)) |c| c.matrix == .wmma12 else false,
        };
    }
};

/// Verbatim BF16 pools [2 KV heads][count][page] for K and V; p's page is table[p / 64], or table[(p / 64) % wrap].
pub const Pool = struct {
    k: u64,
    v: u64,
    count: u32,
    wrap: u32 = 0,
};

/// One BF16 pool's bytes (K or V): 16 KiB a page and KV head.
pub fn poolBytes(count: usize) usize {
    return kv_heads * count * page_elems * 2;
}

/// The keys a row at `pos` sees: from rowLo(pos, window) to pos (window 0: every key from 0).
pub fn rowLo(pos: u32, window: u32) u32 {
    return if (window > 0 and pos + 1 > window) pos + 1 - window else 0;
}

/// A row's chunk: 1,024 keys on full layers from position 65,536, else 256.
pub fn chunkKeys(pos: u32, window: u32) u32 {
    return if (window == 0 and pos >= long_pos) 1024 else 256;
}

/// The keys a verify block covers: matches chunkKeys of the group's last row (1024 on full layers from 64K, else 256).
pub fn superKeysFor(window: u32, plast: u32) u32 {
    return if (window == 0 and plast >= long_pos) 1024 else 256;
}

/// The keys a verify block covers: a whole number of chunks.
pub fn superKeys(window: u32) u32 {
    return if (window == 0) 1024 else 256;
}

/// The chunks a row at `pos` splits into, each at fixed absolute positions.
pub fn rowChunks(pos: u32, window: u32) u32 {
    const c = chunkKeys(pos, window);
    return pos / c - rowLo(pos, window) / c + 1;
}

/// The workspace's chunk stride: the most chunks of any row; decode, verify and merge take the same value.
pub fn maxChunks(meta: []const RowMeta, window: u32) u32 {
    var most: u32 = 0;
    for (meta) |m| most = @max(most, rowChunks(@intCast(m.pos), window));
    return most;
}

/// part_o's bytes: [rows][32][max_chunks][128] f32.
pub fn partOBytes(rows: usize, max_chunks: usize) usize {
    return rows * heads * max_chunks * d * 4;
}

/// part_ml's bytes: [rows][32][max_chunks][2] f32 (the scaled max, then the sum).
pub fn partMlBytes(rows: usize, max_chunks: usize) usize {
    return rows * heads * max_chunks * 2 * 4;
}

/// Verify's grid x upper bound from rows alone (prefer `verifySupersForGroups` when groups are built).
pub fn verifySupers(meta: []const RowMeta, window: u32) u32 {
    var most: u32 = 0;
    for (meta) |m| {
        const p: u32 = @intCast(m.pos);
        const sk = superKeysFor(window, p);
        most = @max(most, p / sk - rowLo(p, window) / sk + 1);
    }
    return most + 1;
}

/// Exact verify grid x for `groups` (each group's `first` is an index into `meta`).
pub fn verifySupersForGroups(meta: []const RowMeta, groups: []const Group, window: u32) u32 {
    var most: u32 = 0;
    for (groups) |g| {
        const first: u32 = @intCast(meta[@intCast(g.first)].pos);
        const last: u32 = @intCast(meta[@intCast(g.first + g.rows - 1)].pos);
        const sk = superKeysFor(window, last);
        most = @max(most, last / sk - rowLo(first, window) / sk + 1);
    }
    return most;
}

/// Largest group size across `groups` (1..group_rows).
pub fn maxGroupRows(groups: []const Group) u32 {
    var most: u32 = 0;
    for (groups) |g| most = @max(most, @as(u32, @intCast(g.rows)));
    return most;
}

/// Splits rows into verify groups (consecutive rows of one sequence, at most 16 each) and returns how many.
pub fn buildGroups(meta: []const RowMeta, out: []Group) error{NoSpaceLeft}!usize {
    var n: usize = 0;
    var r: usize = 0;
    while (r < meta.len) {
        var k: usize = 1;
        while (r + k < meta.len and k < group_rows and meta[r + k].seq == meta[r].seq and
            meta[r + k].pos == meta[r + k - 1].pos + 1) k += 1;
        if (n == out.len) return error.NoSpaceLeft;
        out[n] = .{ .first = @intCast(r), .rows = @intCast(k) };
        n += 1;
        r += k;
    }
    return n;
}

/// Ring pages a launch needs when its rows span `rows` consecutive positions: every visible key on its own page.
pub fn ringPages(window: u32, rows: u32) u32 {
    return (window + rows - 2) / page + 2;
}

fn aligned(p: u64, by: u64) bool {
    return p != 0 and p % by == 0;
}

fn rowsOk(p: u64, ld: u32, width: u32) bool {
    return aligned(p, 16) and ld >= width and ld % 8 == 0 and ld <= std.math.maxInt(c_int);
}

pub fn poolOk(pool: Pool, window: u32, rows: u32) bool {
    if (!aligned(pool.k, 16) or !aligned(pool.v, 16) or pool.count == 0) return false;
    if (@as(u64, pool.count) * kv_heads * page_elems > std.math.maxInt(i64) / 2) return false;
    return pool.wrap == 0 or (window > 0 and pool.wrap >= ringPages(window, rows) and pool.wrap <= std.math.maxInt(c_int));
}

/// A prompt chunk of one sequence: q rows at positions p0 .. p0 + rows - 1, out = attention (x sigmoid(gate)).
pub const Chunk = struct {
    q: u64,
    gate: u64 = 0,
    out: u64,
    q_ld: u32 = q_width,
    g_ld: u32 = q_width,
    o_ld: u32 = q_width,
    table: u64,
    rows: u32,
    p0: u32,
    p0_dev: u64 = 0,
    window: u32 = 0,
};

/// Pages a chunk at `p0..p0 + rows - 1` and its sliding window read or write: none alias when `wrap >= spanPages`.
pub fn spanPages(p0: u32, rows: u32, window: u32) u32 {
    if (rows == 0 or window == 0) return 0;
    const first = (p0 -| (window - 1)) / page;
    const last = (p0 + rows - 1) / page;
    return last - first + 1;
}

fn chunkOk(pool: Pool, c: Chunk) bool {
    if (c.rows == 0 or @as(u64, c.p0) + c.rows > std.math.maxInt(c_int) or c.window > std.math.maxInt(c_int)) return false;
    if (!rowsOk(c.q, c.q_ld, q_width) or !rowsOk(c.out, c.o_ld, q_width) or c.table == 0 or c.table % 4 != 0) return false;
    if (c.p0_dev != 0 and !aligned(c.p0_dev, 4)) return false;
    if (c.gate != 0 and !rowsOk(c.gate, c.g_ld, q_width)) return false;
    if (!aligned(pool.k, 16) or !aligned(pool.v, 16) or pool.count == 0) return false;
    if (@as(u64, pool.count) * kv_heads * page_elems > std.math.maxInt(i64) / 2) return false;
    return pool.wrap == 0 or (c.window > 0 and pool.wrap >= spanPages(c.p0, c.rows, c.window) and pool.wrap <= std.math.maxInt(c_int));
}

/// Prefill of one sequence's chunk with its keys already in the pool: grid (ceil(rows / 16), 2), 512 threads.
pub fn prefill(l: *const Launcher, pool: Pool, c: Chunk, scale: f32, s: S) Error!void {
    if (!l.mg_attention.served or !chunkOk(pool, c)) return invalid("mg_attention prefill");
    try prefillWith(l, l.mg_attention.prefill, pool, c, scale, s);
}

/// `prefill` on another kernel of the same ABI (the contract's planted controls).
pub fn prefillWith(l: *const Launcher, f: Function, pool: Pool, c: Chunk, scale: f32, s: S) Error!void {
    if (!chunkOk(pool, c)) return invalid("mg_attention prefill");
    var a: Args = .{};
    try a.add(PrefillArgs{
        .q = c.q,
        .kpool = pool.k,
        .vpool = pool.v,
        .table = c.table,
        .gate = c.gate,
        .out = c.out,
        .q_ld = @intCast(c.q_ld),
        .g_ld = @intCast(c.g_ld),
        .o_ld = @intCast(c.o_ld),
        .wrap = @intCast(pool.wrap),
        .count = pool.count,
        .rows = @intCast(c.rows),
        .p0 = @intCast(c.p0),
        .window = @intCast(c.window),
        .sm_scale = scale,
        .p0_dev = c.p0_dev,
    });
    try l.go(f, dim(util.cdiv(c.rows, 16), kv_heads, 1), dim(512, 1, 1), 0, s, &a);
}

/// Decode or verify rows: meta [rows] on the device, `tables` [seqs][table_ld] u32, partials into part_o and part_ml.
pub const Rows = struct {
    q: u64,
    q_ld: u32 = q_width,
    meta: u64,
    tables: u64,
    table_ld: u32,
    rows: u32,
    window: u32 = 0,
    max_chunks: u32,
    part_o: u64,
    part_ml: u64,
};

pub fn decodeOk(pool: Pool, r: Rows, span: u32) bool {
    if (r.rows == 0 or r.rows > 65535 or r.max_chunks == 0 or r.max_chunks > std.math.maxInt(c_int)) return false;
    if (r.window > std.math.maxInt(c_int) or r.table_ld == 0 or r.table_ld > std.math.maxInt(c_int)) return false;
    if (!rowsOk(r.q, r.q_ld, q_width) or !aligned(r.meta, 8) or !aligned(r.tables, 4)) return false;
    return aligned(r.part_o, 32) and aligned(r.part_ml, 8) and poolOk(pool, r.window, span);
}

pub fn decodeArgs(pool: Pool, r: Rows, groups: u64, scale: f32) DecodeArgs {
    return .{
        .q = r.q,
        .kpool = pool.k,
        .vpool = pool.v,
        .tables = r.tables,
        .meta = r.meta,
        .groups = groups,
        .part_o = r.part_o,
        .part_ml = r.part_ml,
        .q_ld = @intCast(r.q_ld),
        .table_ld = @intCast(r.table_ld),
        .wrap = @intCast(pool.wrap),
        .count = pool.count,
        .window = @intCast(r.window),
        .max_chunks = @intCast(r.max_chunks),
        .sm_scale = scale,
    };
}

/// Exclusive prefix max over per-chunk maxima in part_ml: grid (rows, 1, 1), 32 threads.
pub fn launchPrefixMax(l: *const Launcher, dargs: DecodeArgs, rows: u32, s: S) Error!void {
    var a: Args = .{};
    try a.add(dargs);
    try l.go(l.mg_attention.prefix_max, dim(rows, 1, 1), dim(32, 1, 1), 0, s, &a);
}

/// Each row's chunks straight from the pages: grid (ceil(max_chunks / 4), 2, rows), 128 threads; then `merge`.
pub fn decode(l: *const Launcher, pool: Pool, r: Rows, scale: f32, s: S) Error!void {
    if (!l.mg_attention.served) return invalid("mg_attention decode");
    try decodeWith(l, l.mg_attention.decode, pool, r, scale, s);
}

/// `decode` on another kernel of the same ABI.
pub fn decodeWith(l: *const Launcher, f: Function, pool: Pool, r: Rows, scale: f32, s: S) Error!void {
    if (!decodeOk(pool, r, 1)) return invalid("mg_attention decode");
    const dargs = decodeArgs(pool, r, 0, scale);
    const grid = dim(util.cdiv(r.max_chunks, 4), kv_heads, r.rows);
    const block = dim(128, 1, 1);
    if (r.max_chunks > 1) {
        var amax: Args = .{};
        try amax.add(dargs);
        try l.go(l.mg_attention.decode_max, grid, block, 0, s, &amax);
        try launchPrefixMax(l, dargs, r.rows, s);
    }
    var a: Args = .{};
    try a.add(dargs);
    try l.go(f, grid, block, 0, s, &a);
}

/// Groups of draft rows (buildGroups) on one read of their keys: grid (supers, 2, groups), 512 threads; then `merge`.
pub fn verify(l: *const Launcher, pool: Pool, r: Rows, groups: u64, group_count: u32, supers: u32, scale: f32, s: S) Error!void {
    try verifyFor(l, pool, r, groups, group_count, supers, group_rows, scale, s);
}

/// `verify` picking the wave count (8 or 16) that fits `max_group` rows per group.
pub fn verifyFor(l: *const Launcher, pool: Pool, r: Rows, groups: u64, group_count: u32, supers: u32, max_group: u32, scale: f32, s: S) Error!void {
    if (!l.mg_attention.served or max_group == 0 or max_group > group_rows) return invalid("mg_attention verify");
    const k = l.mg_attention;
    const f, const blk: u32 = if (max_group <= 8 and supers <= 2) .{ k.verify_8w, 256 } else .{ k.verify, 512 };
    try verifyWithBlock(l, f, blk, pool, r, groups, group_count, supers, scale, s);
}

/// `verify` on another kernel of the same ABI (512-thread contract kernels); `supers` is verifySupers of the rows.
pub fn verifyWith(l: *const Launcher, f: Function, pool: Pool, r: Rows, groups: u64, group_count: u32, supers: u32, scale: f32, s: S) Error!void {
    try verifyWithBlock(l, f, 512, pool, r, groups, group_count, supers, scale, s);
}

fn verifyWithBlock(l: *const Launcher, f: Function, blk: u32, pool: Pool, r: Rows, groups: u64, group_count: u32, supers: u32, scale: f32, s: S) Error!void {
    if (!decodeOk(pool, r, group_rows) or !aligned(groups, 8) or group_count == 0 or group_count > r.rows or group_count > 65535)
        return invalid("mg_attention verify");
    if (supers == 0 or supers > std.math.maxInt(c_int)) return invalid("mg_attention verify");
    const dargs = decodeArgs(pool, r, groups, scale);
    const grid = dim(supers, kv_heads, group_count);
    const block = dim(blk, 1, 1);
    if (r.max_chunks > 1) {
        const k = l.mg_attention;
        const max_fn = if (blk == 256) k.verify_max_8w else k.verify_max;
        var amax: Args = .{};
        try amax.add(dargs);
        try l.go(max_fn, grid, block, 0, s, &amax);
        try launchPrefixMax(l, dargs, r.rows, s);
    }
    var a: Args = .{};
    try a.add(dargs);
    try l.go(f, grid, block, 0, s, &a);
}

/// The rows' partials merged in chunk order: out [rows][o_ld] bf16 (x sigmoid(gate)).
pub const Merge = struct { gate: u64 = 0, g_ld: u32 = q_width, out: u64, o_ld: u32 = q_width };

/// 512-thread merge (contract baseline).
pub fn merge(l: *const Launcher, r: Rows, m: Merge, s: S) Error!void {
    if (!l.mg_attention.served) return invalid("mg_attention merge");
    try mergeWith(l, l.mg_attention.merge, r, m, s);
}

/// 32-thread 0-LDS chunk merge (bit-exact with `merge`).
pub fn mergeFast(l: *const Launcher, r: Rows, m: Merge, s: S) Error!void {
    if (!l.mg_attention.served) return invalid("mg_attention merge");
    try mergeWithBlock(l, l.mg_attention.merge128, 32, r, m, s);
}

fn mergeRowsOk(r: Rows) bool {
    return r.rows > 0 and r.rows <= 65535 and r.max_chunks > 0 and r.max_chunks <= std.math.maxInt(c_int) and
        aligned(r.part_o, 32) and aligned(r.part_ml, 8) and aligned(r.meta, 8) and r.window <= std.math.maxInt(c_int);
}

/// `merge` on another kernel of the same ABI (512-thread contract kernels).
pub fn mergeWith(l: *const Launcher, f: Function, r: Rows, m: Merge, s: S) Error!void {
    try mergeWithBlock(l, f, 512, r, m, s);
}

/// `mergeFast` on another 32-thread kernel of the same ABI (contract planted controls).
pub fn mergeWithBlock32(l: *const Launcher, f: Function, r: Rows, m: Merge, s: S) Error!void {
    try mergeWithBlock(l, f, 32, r, m, s);
}

fn mergeWithBlock(l: *const Launcher, f: Function, blk: u32, r: Rows, m: Merge, s: S) Error!void {
    if (!mergeRowsOk(r) or !rowsOk(m.out, m.o_ld, q_width) or (m.gate != 0 and !rowsOk(m.gate, m.g_ld, q_width))) return invalid("mg_attention merge");
    var a: Args = .{};
    try a.add(MergeArgs{ .part_o = r.part_o, .part_ml = r.part_ml, .meta = r.meta, .gate = m.gate, .out = m.out, .g_ld = @intCast(m.g_ld), .o_ld = @intCast(m.o_ld), .window = @intCast(r.window), .max_chunks = @intCast(r.max_chunks) });
    try l.go(f, dim(heads, r.rows, 1), dim(blk, 1, 1), 0, s, &a);
}

/// New rows' keys and values [rows][ld] bf16 into their verbatim BF16 pages.
pub const Write = struct { k: u64, v: u64, ld: u32 = kv_width, meta: u64, tables: u64, table_ld: u32, rows: u32 };

pub fn kvWrite(l: *const Launcher, pool: Pool, w: Write, s: S) Error!void {
    if (!l.mg_attention.served) return invalid("mg_attention kv_write");
    try kvWriteWith(l, l.mg_attention.kv_write, pool, w, s);
}

/// `kvWrite` on another kernel of the same ABI.
pub fn kvWriteWith(l: *const Launcher, f: Function, pool: Pool, w: Write, s: S) Error!void {
    if (w.rows == 0 or w.rows > std.math.maxInt(c_int) / 32 or w.table_ld == 0 or w.table_ld > std.math.maxInt(c_int)) return invalid("mg_attention kv_write");
    if (!rowsOk(w.k, w.ld, kv_width) or !rowsOk(w.v, w.ld, kv_width) or !aligned(w.meta, 8) or !aligned(w.tables, 4)) return invalid("mg_attention kv_write");
    if (!aligned(pool.k, 16) or !aligned(pool.v, 16) or pool.count == 0 or pool.wrap > std.math.maxInt(c_int)) return invalid("mg_attention kv_write");
    var a: Args = .{};
    try a.add(KvWriteArgs{
        .k = w.k,
        .v = w.v,
        .meta = w.meta,
        .tables = w.tables,
        .kpool = pool.k,
        .vpool = pool.v,
        .ld = @intCast(w.ld),
        .table_ld = @intCast(w.table_ld),
        .wrap = @intCast(pool.wrap),
        .count = pool.count,
        .rows = @intCast(w.rows),
    });
    try l.go(f, dim(util.cdiv(@as(usize, w.rows) * 32, 256), 1, 1), dim(256, 1, 1), 0, s, &a);
}

test "mg attention workspace and ring sizes" {
    _ = qk_mod;
    try std.testing.expectEqual(@as(usize, 16 * 32 * 12 * 128 * 4), partOBytes(16, 12));
    try std.testing.expectEqual(@as(usize, 16 * 32 * 12 * 2 * 4), partMlBytes(16, 12));
    try std.testing.expectEqual(@as(u32, 33), ringPages(2048, 1));
    try std.testing.expectEqual(@as(u32, 34), ringPages(2048, 16));
    try std.testing.expectEqual(@as(u32, 8), spanPages(0, 512, 2048));
    try std.testing.expectEqual(@as(u32, 32), spanPages(0, 2048, 2048));
    try std.testing.expectEqual(@as(u32, 3), spanPages(168, 2, 2048));
    try std.testing.expectEqual(@as(u32, 37), spanPages(5000, 256, 2048));
    try std.testing.expectEqual(@as(usize, 2 * 10 * 16384), poolBytes(10));
    try std.testing.expect(poolOk(.{ .k = 256, .v = 512, .count = 1 }, 0, 1));
}

test "mg attention chunks: 256 keys at fixed positions, 1,024 on full layers from 64K" {
    try std.testing.expectEqual(@as(u32, 1), rowChunks(0, 0));
    try std.testing.expectEqual(@as(u32, 12), rowChunks(2999, 0));
    try std.testing.expectEqual(@as(u32, 65), rowChunks(65536, 0));
    try std.testing.expectEqual(@as(u32, 9), rowChunks(5000, 2048));
    try std.testing.expectEqual(@as(u32, 3), rowLo(2050, 2048));
    const meta = [_]RowMeta{ .{ .pos = 65530, .seq = 0 }, .{ .pos = 65545, .seq = 0 } };
    try std.testing.expectEqual(@as(u32, 256), maxChunks(&meta, 0));
    try std.testing.expectEqual(@as(u32, 257), verifySupers(&meta, 0));
    var g2: [2]Group = undefined;
    const gn2 = try buildGroups(&meta, &g2);
    try std.testing.expectEqual(@as(u32, 256), verifySupersForGroups(&meta, g2[0..gn2], 0));
    var consec: [13]RowMeta = undefined;
    for (&consec, 0..) |*m, i| m.* = .{ .pos = @intCast(65533 + i), .seq = 0 };
    var gc: [2]Group = undefined;
    const gnc = try buildGroups(&consec, &gc);
    try std.testing.expectEqual(@as(usize, 1), gnc);
    try std.testing.expectEqual(@as(u32, 65), verifySupersForGroups(&consec, gc[0..gnc], 0));
    try std.testing.expectEqual(@as(u32, 13), maxGroupRows(gc[0..gnc]));
}

test "mg attention groups: consecutive rows of one sequence, at most 16" {
    var meta: [40]RowMeta = undefined;
    for (&meta, 0..) |*m, i| m.* = .{ .pos = @intCast(100 + i), .seq = if (i < 20) 0 else if (i < 21) 1 else 2 };
    var out: [8]Group = undefined;
    const n = try buildGroups(&meta, &out);
    try std.testing.expectEqual(@as(usize, 5), n);
    try std.testing.expectEqual(Group{ .first = 0, .rows = 16 }, out[0]);
    try std.testing.expectEqual(Group{ .first = 16, .rows = 4 }, out[1]);
    try std.testing.expectEqual(Group{ .first = 20, .rows = 1 }, out[2]);
    try std.testing.expectEqual(Group{ .first = 21, .rows = 16 }, out[3]);
    try std.testing.expectEqual(Group{ .first = 37, .rows = 3 }, out[4]);
    try std.testing.expectError(error.NoSpaceLeft, buildGroups(&meta, out[0..2]));
}

test {
    _ = @import("mg_attention_qk.zig");
}
