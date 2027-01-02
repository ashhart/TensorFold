//! The n-gram tables in host memory (the checkpoint's mapped shards): a window's rows gathered for the device.
const std = @import("std");
const builtin = @import("builtin");
const core = @import("core");
const config = @import("../config.zig");
const tensors = @import("tensors.zig");
const ngram = @import("ngram.zig");
const host_pages = @import("../host_pages.zig");
const tables_fp8 = @import("tables_fp8.zig");
const tables_trellis = @import("tables_trellis.zig");
/// The parked workers a gather spreads over: no backend in them, so the CUDA n-gram reader shares them.
const pool = @import("../host_pool.zig");
/// One shard's packed rows and their group tables, as mapped.
pub const Shard = struct { words: []const u8, scales: []const u8, biases: []const u8 };

/// A gather copies the checkpoint's rows in id order: a staging too small, or a row past the last shard.
const Error = error{ StagingTooSmall, NgramRowOutOfRange };

/// Parts a gather spreads over at most (all the pool's: its page reads wait together), and rows a part takes first.
const max_parts = pool.max_parts;
const rows_per_part = 2;

fn orderUsize(x: usize, y: usize) std.math.Order {
    return std.math.order(x, y);
}

/// The shards' rows as mapped: what a gather reads, apart from the hasher that names the rows.
pub const Rows = struct {
    shards: []const Shard,
    /// The first row of each shard, and one past the last.
    starts: []const usize,
    /// The first `extra` shards hold `wide` rows and the rest `narrow`; `wide` is 0 when the sizes do not fit.
    wide: usize,
    narrow: usize,
    extra: usize,
    dims: usize,
    bits: u8,
    group: usize,
    /// Element type of each shard's scales and biases (`bf16` or `f16`).
    table_dtype: core.checkpoint.DType = .bf16,
    /// BF16 rows as the source stores them (`bits` 16): no scales or biases.
    raw: bool = false,
    trellis: ?tables_trellis.Trellis = null,
    /// Bytes of a row's packed words, and of its scales (as of its biases).
    pub fn wordBytes(r: *const Rows) usize {
        return r.dims * r.bits / 8;
    }

    pub fn tableBytes(r: *const Rows) usize {
        return if (r.raw) 0 else r.dims / r.group * r.table_dtype.size();
    }

    /// The shard sizes the reference splits rows into: `wide` rows for the first `extra` shards, then `narrow`.
    pub const Split = struct { wide: usize, narrow: usize, extra: usize };

    /// The sizes `starts` shows, or zeros when they follow no such run and a row must be searched for.
    pub fn split(starts: []const usize) Split {
        const n = starts.len - 1;
        if (n == 0 or starts[1] - starts[0] == 0) return .{ .wide = 0, .narrow = 0, .extra = 0 };
        const wide = starts[1] - starts[0];
        var extra: usize = 1;
        while (extra < n and starts[extra + 1] - starts[extra] == wide) extra += 1;
        const narrow = if (extra < n) starts[extra + 1] - starts[extra] else wide;
        if (narrow == 0) return .{ .wide = 0, .narrow = 0, .extra = 0 };
        for (extra..n) |i| {
            if (starts[i + 1] - starts[i] != narrow) return .{ .wide = 0, .narrow = 0, .extra = 0 };
        }
        return .{ .wide = wide, .narrow = narrow, .extra = extra };
    }

    /// Row `id`'s shard and its row in it: a shard's rows are a contiguous run, so the sizes need no search.
    pub fn locate(r: *const Rows, id: u32) Error!struct { shard: usize, row: usize } {
        const at: usize = id;
        if (at >= r.starts[r.shards.len]) return error.NgramRowOutOfRange;
        if (r.wide != 0) {
            const first = r.wide * r.extra;
            if (at < first) return .{ .shard = at / r.wide, .row = at % r.wide };
            return .{ .shard = r.extra + (at - first) / r.narrow, .row = (at - first) % r.narrow };
        }
        const s = std.sort.upperBound(usize, r.starts, at, orderUsize) - 1;
        return .{ .shard = s, .row = at - r.starts[s] };
    }

    /// Every byte a gather reads (a shard's three arrays): the pages a checkpoint release over the weights keeps.
    pub fn spans(r: *const Rows, a: std.mem.Allocator) ![]const []const u8 {
        const out = try a.alloc([]const u8, r.shards.len * 3);
        for (r.shards, 0..) |s, i| {
            out[i * 3] = s.words;
            out[i * 3 + 1] = s.scales;
            out[i * 3 + 2] = s.biases;
        }
        return out;
    }

    /// Each id's packed words, scales and biases into the staging slices in id order; `w`'s parts warm first.
    pub fn gather(r: *const Rows, w: *Workers, ids: []const u32, words: []u8, scales: []u8, biases: []u8) !void {
        const wb = r.wordBytes();
        const tb = r.tableBytes();
        if (words.len < ids.len * wb or scales.len < ids.len * tb or biases.len < ids.len * tb)
            return error.StagingTooSmall;
        const parts = @min(max_parts, @max(1, ids.len / rows_per_part));
        const call: Parts = .{
            .r = r,
            .w = w,
            .ids = ids,
            .words = words,
            .scales = scales,
            .biases = biases,
            .per = (ids.len + parts - 1) / parts,
        };
        // a gather of pages asked for before is a copy alone: the caller takes every part, waking no worker
        const p = if (w.cold(r, ids)) w.pool else null;
        const run = p orelse {
            for (0..parts) |i| try call.part(i);
            return;
        };
        try run.run(parts, .{ .ctx = &call, .run = Parts.task });
    }
};

/// The parked workers a gather spreads its page faults over (none: the caller gathers alone) and the pages it warms.
pub const Workers = struct {
    pool: ?*pool.Pool = null,
    warmer: host_pages.Warmer = .{},

    /// Whether a row of `ids` holds a page no gather asked for yet (a warm gather copies alone, waking no worker).
    pub fn cold(w: *Workers, r: *const Rows, ids: []const u32) bool {
        const wb = tables_trellis.srcBytes(r);
        const tb = r.tableBytes();
        for (ids) |id| {
            const at = r.locate(id) catch continue;
            const sh = r.shards[at.shard];
            const region = at.shard * 3;
            if (w.warmer.cold(region, sh.words[at.row * wb ..][0..wb])) return true;
            if (tb != 0 and (w.warmer.cold(region + 1, sh.scales[at.row * tb ..][0..tb]) or w.warmer.cold(region + 2, sh.biases[at.row * tb ..][0..tb]))) return true;
        }
        return false;
    }
};

/// One gather in parts of `per` ids: a part asks for its rows' pages, then copies them into its own staging rows.
const Parts = struct {
    r: *const Rows,
    w: *Workers,
    ids: []const u32,
    words: []u8,
    scales: []u8,
    biases: []u8,
    per: usize,

    fn task(ctx: *const anyopaque, i: usize) anyerror!void {
        return @as(*const Parts, @ptrCast(@alignCast(ctx))).part(i);
    }

    fn part(self: *const Parts, i: usize) Error!void {
        const first = @min(self.ids.len, i * self.per);
        const last = @min(self.ids.len, first + self.per);
        const wb = self.r.wordBytes();
        const src_wb = tables_trellis.srcBytes(self.r);
        const tb = self.r.tableBytes();
        for (self.ids[first..last]) |id| self.ask(id, src_wb, tb);
        for (self.ids[first..last], first..) |id, n| {
            if (n + 8 < last) if (self.r.locate(self.ids[n + 8])) |pf| {
                const psh = self.r.shards[pf.shard];
                @prefetch(psh.words.ptr + pf.row * src_wb, .{ .rw = .read, .locality = 1 });
                if (tb != 0) @prefetch(psh.scales.ptr + pf.row * tb, .{ .rw = .read, .locality = 1 });
            } else |_| {};
            const at = try self.r.locate(id);
            const sh = self.r.shards[at.shard];
            tables_trellis.copyRow(self.r, sh, at, id, self.words[n * wb ..][0..wb]);
            if (tb != 0) @memcpy(self.scales[n * tb ..][0..tb], sh.scales[at.row * tb ..][0..tb]);
            if (tb != 0) @memcpy(self.biases[n * tb ..][0..tb], sh.biases[at.row * tb ..][0..tb]);
        }
    }

    fn ask(self: *const Parts, id: u32, wb: usize, tb: usize) void {
        const at = self.r.locate(id) catch return;
        const sh = self.r.shards[at.shard];
        const region = at.shard * 3;
        self.w.warmer.warm(region, sh.words[at.row * wb ..][0..wb]);
        if (tb != 0) self.w.warmer.warm(region + 1, sh.scales[at.row * tb ..][0..tb]);
        if (tb != 0) self.w.warmer.warm(region + 2, sh.biases[at.row * tb ..][0..tb]);
    }
};

pub const Tables = struct {
    rows: Rows,
    /// Present when PLE n-gram tables are stored as FP8 E4M3 and decoded via a host BF16 LUT.
    fp8: ?tables_fp8.Rows = null,
    hasher: ngram.Hasher,
    /// The gather's parked workers and its pages' advice; freed on deinit.
    workers: Workers,
    /// The spans the warmer covers, on the arena `init` was given.
    live: []const []const u8,

    /// Whether the PLE n-gram tables are FP8 E4M3 decoded directly to BF16 on the host.
    pub fn isFp8(t: Tables) bool {
        return t.fp8 != null;
    }
    /// Per-head embedding width (`ple_dim / heads`) for both MLX and FP8 tables.
    pub fn rowDims(t: Tables) usize {
        return if (t.fp8) |f| f.dims else t.rows.dims;
    }
    pub fn wordBytes(t: Tables) usize {
        return if (t.fp8) |f| f.rowBytes() else t.rows.wordBytes();
    }
    pub fn tableBytes(t: Tables) usize {
        return if (t.fp8 != null) 0 else t.rows.tableBytes();
    }

    /// The tables over `rows` (or `fp8`) and their resident `live` spans: hasher, workers and page advice.
    pub fn finish(a: std.mem.Allocator, io: std.Io, c: *const config.Config, rows: Rows, fp8: ?tables_fp8.Rows, live: []const []const u8) !Tables {
        errdefer a.free(live);
        var t: Tables = .{ .rows = rows, .fp8 = fp8, .hasher = try ngram.Hasher.init(c), .workers = .{ .warmer = try host_pages.Warmer.init(a, live) }, .live = live };
        errdefer t.workers.warmer.deinit(a);
        t.workers.pool = try pool.Pool.create(a, io);
        return t;
    }

    /// Scale and bias dtype (`bf16` or `f16`), checked to match each other and any earlier shard.
    pub fn tableDType(expected: ?core.checkpoint.DType, scales: core.checkpoint.DType, biases: core.checkpoint.DType) !core.checkpoint.DType {
        if ((scales != .bf16 and scales != .f16) or scales != biases) return error.UnexpectedNgramTable;
        if (expected) |want| if (scales != want) return error.UnexpectedNgramTable;
        return scales;
    }

    /// Validates one n-gram shard's rank, dtypes, exact dimensions, and byte lengths before any worker runs.
    pub fn validateShard(w: core.checkpoint.Tensor, sc: core.checkpoint.Tensor, bi: core.checkpoint.Tensor, rows: usize, dims: usize, spec: @import("../spec.zig").Spec, expected_dtype: ?core.checkpoint.DType) !core.checkpoint.DType {
        const dtype = try tableDType(expected_dtype, sc.dtype, bi.dtype);
        if (dims % spec.group != 0 or (dims * spec.bits) % 32 != 0) return error.UnexpectedNgramTable;
        const w_cols = dims * spec.bits / 32;
        const t_cols = dims / spec.group;
        if ((w.dtype != .u32 and w.dtype != .i32) or w.rank != 2 or sc.rank != 2 or bi.rank != 2) return error.UnexpectedNgramTable;
        if (w.shape[0] != rows or sc.shape[0] != rows or bi.shape[0] != rows) return error.UnexpectedNgramTable;
        if (w.shape[1] != w_cols or sc.shape[1] != t_cols or bi.shape[1] != t_cols) return error.UnexpectedNgramTable;
        const t_bytes = rows * t_cols * dtype.size();
        if (w.bytes.len != rows * w_cols * 4 or sc.bytes.len != t_bytes or bi.bytes.len != t_bytes) return error.UnexpectedNgramTable;
        return dtype;
    }

    /// The tables of PLE layer `layer` (sharded or per-head), with the gather's workers and page advice.
    pub fn init(a: std.mem.Allocator, ck: *core.checkpoint.Checkpoint, io: std.Io, c: *const config.Config, layer: usize, spelling: []const u8, layout: @import("../index.zig").NgramLayout, act: @import("model.zig").Kind, allow_bf16: bool) !Tables {
        const heads = try c.ngramHeadCount();
        const dims = c.ple_dim / heads;
        const ref = try config.pleRef(c);
        var total: usize = 0;
        for (ref.sizes) |s| total += @intCast(s);
        const padded = try std.math.divCeil(usize, total, c.ngram_divisor) * c.ngram_divisor;
        const base = padded / c.ngram_shards;
        const extra = padded % c.ngram_shards;
        const count: usize = if (layout == .per_head) heads else c.ngram_shards;
        const shards = try a.alloc(Shard, count);
        const starts = try a.alloc(usize, count + 1);
        starts[0] = 0;
        const prefix = try tensors.Prefix.detect(ck);
        if (try tables_fp8.Rows.tryInit(a, ck, c, layer, prefix, spelling, layout, allow_bf16)) |fp8| {
            if (act != .bf16) return error.UnsupportedActivation;
            const empty_rows: Rows = .{ .shards = &.{}, .starts = &.{0}, .wide = 0, .narrow = 0, .extra = 0, .dims = fp8.dims, .bits = 8, .group = 1 };
            return finish(a, io, c, empty_rows, fp8, try fp8.spans(a));
        }
        var spec: ?@import("../spec.zig").Spec = null;
        var table_dtype: ?core.checkpoint.DType = null;
        for (shards, 0..) |*s, i| {
            var lb: [128]u8 = undefined;
            var nb: [256]u8 = undefined;
            const stem = try a.dupe(u8, try tensors.ple.table(&nb, try prefix.layerName(&lb, layer), spelling, i));
            const n: usize = if (layout == .per_head) @intCast(ref.sizes[i]) else base + @intFromBool(i < extra);
            if (layout == .per_head and starts[i] != @as(usize, @intCast(ref.offsets[i]))) return error.UnexpectedNgramTable;
            starts[i + 1] = starts[i] + n;
            const w = try ck.get(try std.fmt.allocPrint(a, "{s}.weight", .{stem}));
            const sc = try ck.get(try std.fmt.allocPrint(a, "{s}.scales", .{stem}));
            const bi = try ck.get(try std.fmt.allocPrint(a, "{s}.biases", .{stem}));
            const cur = (try c.declared(stem, core.quant.keys.canonical)) orelse return error.UnsupportedQuantization;
            if (spec) |want| {
                if (cur.bits != want.bits or cur.group != want.group) return error.UnexpectedNgramTable;
            } else spec = cur;
            table_dtype = try validateShard(w, sc, bi, n, dims, spec.?, table_dtype);
            // a gather reads these rows in no order: readahead per row would fetch a window for it
            for ([_][]const u8{ "weight", "scales", "biases" }) |part|
                try ck.adviseRandom(try std.fmt.allocPrint(a, "{s}.{s}", .{ stem, part }));
            s.* = .{ .words = w.bytes, .scales = sc.bytes, .biases = bi.bytes };
        }
        const sizes = Rows.split(starts);
        const r: Rows = .{ .shards = shards, .starts = starts, .wide = sizes.wide, .narrow = sizes.narrow, .extra = sizes.extra, .dims = dims, .bits = (spec orelse return error.UnexpectedNgramTable).bits, .group = spec.?.group, .table_dtype = table_dtype orelse return error.UnexpectedNgramTable };
        return finish(a, io, c, r, null, try r.spans(a));
    }

    /// The parked workers freed and the advice's pages forgotten.
    pub fn deinit(t: *Tables, a: std.mem.Allocator) void {
        if (t.workers.pool) |p| p.destroy();
        t.workers.warmer.deinit(a);
        a.free(t.live);
        t.* = undefined;
    }

    /// Each id's packed words, scales and biases (or decoded BF16 rows for FP8) copied into staging, in id order.
    pub fn gather(t: *Tables, ids: []const u32, words: []u8, scales: []u8, biases: []u8) !void {
        if (t.fp8) |*f| return f.gather(ids, words);
        return t.rows.gather(&t.workers, ids, words, scales, biases);
    }

    /// Every byte a gather reads at runtime: the pages a checkpoint release must leave mapped.
    pub fn spans(t: *const Tables, a: std.mem.Allocator) ![]const []const u8 {
        if (t.fp8) |*f| return f.spans(a);
        return t.rows.spans(a);
    }
};

/// The gather before the sizes were read off `starts`: one row at a time, its shard searched for.
fn searchedGather(r: *const Rows, ids: []const u32, words: []u8, scales: []u8, biases: []u8) !void {
    const wb = r.wordBytes();
    const tb = r.tableBytes();
    if (words.len < ids.len * wb or scales.len < ids.len * tb or biases.len < ids.len * tb)
        return error.StagingTooSmall;
    for (ids, 0..) |id, i| {
        const s = std.sort.upperBound(usize, r.starts, @as(usize, id), orderUsize) - 1;
        if (s >= r.shards.len) return error.NgramRowOutOfRange;
        const row = id - r.starts[s];
        const sh = r.shards[s];
        @memcpy(words[i * wb ..][0..wb], sh.words[row * wb ..][0..wb]);
        @memcpy(scales[i * tb ..][0..tb], sh.scales[row * tb ..][0..tb]);
        @memcpy(biases[i * tb ..][0..tb], sh.biases[row * tb ..][0..tb]);
    }
}

/// Synthetic shards of `sizes` rows (`dims` values a row at `bits`, groups of `group`): bytes hashed from their offset.
const Fake = struct {
    shards: []Shard,
    starts: []usize,
    arrays: [3][]u8,
    rows: Rows,
    /// The gather's parked workers (a pool over `io`) and the page advice over `spans`.
    workers: Workers,
    spans: []const []const u8,

    fn init(a: std.mem.Allocator, sizes: []const usize, dims: usize, bits: u8, group: usize) !Fake {
        return initOn(a, sizes, dims, bits, group, null);
    }

    /// The same shards gathered by `threads` parked workers (null: the caller alone, as without a pool).
    fn initOn(a: std.mem.Allocator, sizes: []const usize, dims: usize, bits: u8, group: usize, threads: ?std.Io) !Fake {
        var f: Fake = .{
            .shards = try a.alloc(Shard, sizes.len),
            .starts = try a.alloc(usize, sizes.len + 1),
            .arrays = .{ &.{}, &.{}, &.{} },
            .rows = undefined,
            .workers = undefined,
            .spans = &.{},
        };
        const wb = dims * bits / 8;
        const tb = dims / group * 2;
        f.starts[0] = 0;
        for (sizes, 0..) |n, i| f.starts[i + 1] = f.starts[i] + n;
        const total = f.starts[sizes.len];
        for (&f.arrays, [_]usize{ wb, tb, tb }, [_]u8{ 7, 3, 11 }) |*arr, width, step| {
            arr.* = try a.alloc(u8, total * width);
            for (arr.*, 0..) |*b, i| b.* = @truncate(i *% step +% width);
        }
        for (sizes, 0..) |n, i| {
            const from = f.starts[i];
            f.shards[i] = .{
                .words = f.arrays[0][from * wb ..][0 .. n * wb],
                .scales = f.arrays[1][from * tb ..][0 .. n * tb],
                .biases = f.arrays[2][from * tb ..][0 .. n * tb],
            };
        }
        const split = Rows.split(f.starts);
        f.rows = .{ .shards = f.shards, .starts = f.starts, .wide = split.wide, .narrow = split.narrow, .extra = split.extra, .dims = dims, .bits = bits, .group = group };
        f.spans = try f.rows.spans(a);
        f.workers = .{ .warmer = try host_pages.Warmer.init(a, f.spans) };
        if (threads) |io| f.workers.pool = try pool.Pool.create(a, io);
        return f;
    }

    fn deinit(f: *Fake, a: std.mem.Allocator) void {
        if (f.workers.pool) |p| p.destroy();
        f.workers.warmer.deinit(a);
        for (f.arrays) |arr| a.free(arr);
        a.free(f.spans);
        a.free(f.shards);
        a.free(f.starts);
    }

    fn gathered(f: *Fake, a: std.mem.Allocator, ids: []const u32) !Staging {
        const s = try Staging.alloc(a, &f.rows, ids.len);
        errdefer s.deinit(a);
        try f.rows.gather(&f.workers, ids, s.words, s.scales, s.biases);
        return s;
    }

    fn expected(f: *Fake, a: std.mem.Allocator, ids: []const u32) !Staging {
        const s = try Staging.alloc(a, &f.rows, ids.len);
        errdefer s.deinit(a);
        try searchedGather(&f.rows, ids, s.words, s.scales, s.biases);
        return s;
    }

    const Staging = struct {
        words: []u8,
        scales: []u8,
        biases: []u8,

        fn alloc(a: std.mem.Allocator, r: *const Rows, n: usize) !Staging {
            const words = try a.alloc(u8, n * r.wordBytes());
            errdefer a.free(words);
            const scales = try a.alloc(u8, n * r.tableBytes());
            errdefer a.free(scales);
            const biases = try a.alloc(u8, n * r.tableBytes());
            const s: Staging = .{ .words = words, .scales = scales, .biases = biases };
            for ([_][]u8{ s.words, s.scales, s.biases }) |b| @memset(b, 0);
            return s;
        }

        fn expectEqual(want: Staging, got: Staging) !void {
            try std.testing.expectEqualSlices(u8, want.words, got.words);
            try std.testing.expectEqualSlices(u8, want.scales, got.scales);
            try std.testing.expectEqualSlices(u8, want.biases, got.biases);
        }

        fn deinit(s: *const Staging, a: std.mem.Allocator) void {
            for ([_][]u8{ s.words, s.scales, s.biases }) |b| a.free(b);
        }
    };
};

test "a row's shard comes from the sizes alone: every id of a remainder split finds the searched shard" {
    const a = std.testing.allocator;
    // 128 shards of 250 rows with 3 of 251, as a checkpoint's padded row count splits
    var sizes: [128]usize = @splat(250);
    for (sizes[0..3]) |*n| n.* = 251;
    var f = try Fake.init(a, &sizes, 160, 4, 32);
    defer f.deinit(a);
    try std.testing.expectEqual(@as(usize, 251), f.rows.wide);
    try std.testing.expectEqual(@as(usize, 250), f.rows.narrow);
    try std.testing.expectEqual(@as(usize, 3), f.rows.extra);
    var shard: usize = 0;
    for (0..f.starts[128]) |id| {
        const at = try f.rows.locate(@intCast(id));
        if (id == f.starts[shard + 1]) shard += 1;
        try std.testing.expectEqual(shard, at.shard);
        try std.testing.expectEqual(id - f.starts[shard], at.row);
    }
    try std.testing.expectError(error.NgramRowOutOfRange, f.rows.locate(@intCast(f.starts[128])));
}

test "gather: the sizes' fast path copies the same bytes as a shard search for every id" {
    const a = std.testing.allocator;
    const cases = [_][]const usize{
        &.{},
        &.{97},
        &.{ 40, 40, 40, 40 },
        &.{ 41, 41, 40, 40 },
        &.{ 40, 39, 41, 40 },
        &.{ 250, 250, 250 },
    };
    for (cases) |sizes| {
        var ids: [256]u32 = undefined;
        var n: usize = 0;
        var total: usize = 0;
        for (sizes) |s| total += s;
        while (n < ids.len and n < total) : (n += 1) ids[n] = @intCast((n * 37) % total);
        var f = try Fake.init(a, sizes, 160, 4, 32);
        defer f.deinit(a);
        const want = try f.expected(a, ids[0..n]);
        defer want.deinit(a);
        const got = try f.gathered(a, ids[0..n]);
        defer got.deinit(a);
        try want.expectEqual(got);
    }
}

test "gather: rows copied by several threads equal one thread's, and a bad row or a short staging is refused" {
    const a = std.testing.allocator;
    var sizes: [64]usize = @splat(300);
    for (sizes[0..8]) |*s| s.* = 301;
    var total: usize = 0;
    for (sizes) |n| total += n;
    var ids: [8192]u32 = undefined;
    for (&ids, 0..) |*id, i| id.* = @intCast((i * 7919) % total);
    var f = try Fake.init(a, &sizes, 160, 4, 32);
    defer f.deinit(a);
    const want = try f.expected(a, &ids);
    defer want.deinit(a);
    const got = try f.gathered(a, &ids);
    defer got.deinit(a);
    try want.expectEqual(got);
    // an id past the last row, and staging that cannot hold the rows the ids ask for
    var past = ids;
    past[0] = @intCast(f.starts[sizes.len]);
    try std.testing.expectError(error.NgramRowOutOfRange, f.rows.gather(&f.workers, &past, got.words, want.scales, want.biases));
    try std.testing.expectError(error.StagingTooSmall, f.rows.gather(&f.workers, &ids, got.words[0 .. got.words.len - 1], want.scales, want.biases));
}

test "gather: the parked pool's parts copy the same bytes as one thread for every id count" {
    const a = std.testing.allocator;
    var sizes: [48]usize = @splat(120);
    for (sizes[0..4]) |*s| s.* = 121;
    var total: usize = 0;
    for (sizes) |n| total += n;
    var all: [8193]u32 = undefined;
    for (&all, 0..) |*id, i| id.* = @intCast((i * 7919) % total);
    var one = try Fake.init(a, &sizes, 160, 4, 32);
    defer one.deinit(a);
    var many = try Fake.initOn(a, &sizes, 160, 4, 32, std.testing.io);
    defer many.deinit(a);
    for ([_]usize{ 0, 1, 16, 17, 256, 4096, 8192 }) |n| {
        const ids = all[0..n];
        many.workers.warmer.deinit(a);
        many.workers.warmer = try host_pages.Warmer.init(a, many.spans);
        const got = try many.gathered(a, ids);
        defer got.deinit(a);
        const want = try one.expected(a, ids);
        defer want.deinit(a);
        try want.expectEqual(got);
    }
    if (builtin.os.tag == .linux) try std.testing.expectEqual(@as(usize, max_parts - 1), many.workers.pool.?.spawned);
}

test "gather: a cold call wakes the pool and the same ids gathered again stay on the caller" {
    if (builtin.os.tag != .linux) return error.SkipZigTest;
    const a = std.testing.allocator;
    var sizes: [4]usize = @splat(300);
    var ids: [64]u32 = undefined;
    for (&ids, 0..) |*id, i| id.* = @intCast(i * 7919 % 1200);
    var f = try Fake.initOn(a, &sizes, 160, 4, 32, std.testing.io);
    defer f.deinit(a);
    const got = try Fake.Staging.alloc(a, &f.rows, ids.len);
    defer got.deinit(a);
    const want = try f.expected(a, &ids);
    defer want.deinit(a);
    try std.testing.expect(f.workers.cold(&f.rows, &ids));
    try f.rows.gather(&f.workers, &ids, got.words, got.scales, got.biases);
    try std.testing.expect(!f.workers.cold(&f.rows, &ids));
    try want.expectEqual(got);
    const cold_calls = f.workers.pool.?.calls.load(.monotonic);
    try std.testing.expect(cold_calls >= 1);
    try f.rows.gather(&f.workers, &ids, got.words, got.scales, got.biases);
    try want.expectEqual(got);
    try std.testing.expectEqual(cold_calls, f.workers.pool.?.calls.load(.monotonic));
}

test "spans: one byte range for each of the three tensors of every shard" {
    const a = std.testing.allocator;
    var f = try Fake.init(a, &.{ 2, 2, 2 }, 160, 4, 32);
    defer f.deinit(a);
    const ranges = try f.rows.spans(a);
    defer a.free(ranges);
    try std.testing.expectEqual(@as(usize, 9), ranges.len);
    for (ranges, 0..) |r, i| {
        const shard = f.shards[i / 3];
        try std.testing.expectEqual(r.ptr, switch (i % 3) {
            0 => shard.words.ptr,
            1 => shard.scales.ptr,
            else => shard.biases.ptr,
        });
    }
}

test "per-head prime sizes locate via binary search and validateShard checks every tensor shape and length" {
    const a = std.testing.allocator;
    const primes = [_]usize{ 19, 23, 29, 31, 37, 41, 43, 47, 53, 59, 61, 67, 71, 73, 79, 83 };
    var f = try Fake.init(a, &primes, 128, 4, 64);
    defer f.deinit(a);
    try std.testing.expectEqual(@as(usize, 0), f.rows.wide);
    for (primes, 0..) |n, h| {
        const first = try f.rows.locate(@intCast(f.starts[h]));
        const last = try f.rows.locate(@intCast(f.starts[h] + n - 1));
        try std.testing.expectEqual(h, first.shard);
        try std.testing.expectEqual(@as(usize, 0), first.row);
        try std.testing.expectEqual(h, last.shard);
        try std.testing.expectEqual(n - 1, last.row);
    }
    try std.testing.expectError(error.NgramRowOutOfRange, f.rows.locate(@intCast(f.starts[16])));
    const spec = try @import("../spec.zig").Spec.init(4, 64);
    const wbuf: [3 * 16 * 4]u8 = @splat(0);
    const tbuf: [3 * 2 * 2]u8 = @splat(0);
    const w: core.checkpoint.Tensor = .{ .dtype = .u32, .rank = 2, .shape = .{ 3, 16, 1, 1, 1 }, .bytes = &wbuf };
    const sc: core.checkpoint.Tensor = .{ .dtype = .bf16, .rank = 2, .shape = .{ 3, 2, 1, 1, 1 }, .bytes = &tbuf };
    const bi: core.checkpoint.Tensor = .{ .dtype = .bf16, .rank = 2, .shape = .{ 3, 2, 1, 1, 1 }, .bytes = &tbuf };
    try std.testing.expectEqual(core.checkpoint.DType.bf16, try Tables.validateShard(w, sc, bi, 3, 128, spec, null));
    try std.testing.expectError(error.UnexpectedNgramTable, Tables.validateShard(w, sc, bi, 3, 128, spec, .f16));
    var bad_sc = sc;
    bad_sc.shape[1] = 1;
    try std.testing.expectError(error.UnexpectedNgramTable, Tables.validateShard(w, bad_sc, bi, 3, 128, spec, null));
    bad_sc = sc;
    bad_sc.bytes = tbuf[0 .. tbuf.len - 2];
    try std.testing.expectError(error.UnexpectedNgramTable, Tables.validateShard(w, bad_sc, bi, 3, 128, spec, null));
    var bad_w = w;
    bad_w.dtype = .i32;
    try std.testing.expectEqual(core.checkpoint.DType.bf16, try Tables.validateShard(bad_w, sc, bi, 3, 128, spec, null));
    bad_w.dtype = .f32;
    try std.testing.expectError(error.UnexpectedNgramTable, Tables.validateShard(bad_w, sc, bi, 3, 128, spec, null));
    bad_w = w;
    bad_w.shape[1] = 15;
    try std.testing.expectError(error.UnexpectedNgramTable, Tables.validateShard(bad_w, sc, bi, 3, 128, spec, null));
    try std.testing.expectEqual(core.checkpoint.DType.f16, try Tables.tableDType(null, .f16, .f16));
    try std.testing.expectError(error.UnexpectedNgramTable, Tables.tableDType(null, .f32, .f32));
    try std.testing.expectError(error.UnexpectedNgramTable, Tables.tableDType(null, .bf16, .f16));
}
