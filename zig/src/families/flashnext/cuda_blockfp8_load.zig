//! Block-FP8 projections (e4m3 codes, an fp32 scale per 128 x 128 block) read by name and packed for the fp8g lane.
const std = @import("std");
const builtin = @import("builtin");
const cuda = @import("cuda");
const core = @import("core");
const projection = @import("cuda_projection.zig");

const fp8 = core.quant.fp8;
const Why = core.modelopt.Why;

/// Parts a stitched projection holds at most, as `cuda_projection_load.readStitched` bounds them.
pub const max_parts = 6;

/// A projection read and packed on the host: the lane's code order and scale tiles, plus the BF16 tail as stored.
pub const Packed = struct {
    n: usize,
    k: usize,
    /// `cuda.fp8.packCodes` order, padded(n) * k bytes; the tail's rows are zero codes.
    codes: []u8,
    /// `cuda.fp8.packScales` tiles, padded(n) * (k / 64) values; the tail's and the padding's rows are 1.0.
    scales: []f32,
    /// The tail's BF16 rows [tail_rows, k], bytes unchanged from the checkpoint; empty without a tail.
    tail: []u8,
    tail_rows: usize,

    pub fn deinit(self: *Packed, a: std.mem.Allocator) void {
        a.free(self.codes);
        a.free(self.scales);
        a.free(self.tail);
        self.* = undefined;
    }

    /// The first output row the tail fills.
    pub fn tailFrom(self: Packed) usize {
        return self.n - self.tail_rows;
    }
};

/// Record a refusal naming its tensor and reason; with no `why` it is logged. Returns `e` for the caller to return.
fn fail(why: ?*Why, comptime e: anytype, comptime fmt: []const u8, args: anytype) @TypeOf(e) {
    var own: Why = .{};
    const w = why orelse &own;
    w.set(fmt, args);
    // a unit test's refusals are asserted on, so they log as warnings (a logged error fails the test)
    if (why == null) if (builtin.is_test) std.log.warn("block-FP8: {s}", .{w.text()}) else std.log.err("block-FP8: {s}", .{w.text()});
    return e;
}

fn nameOf(buf: []u8, prefix: []const u8, part: []const u8, tail: []const u8) ![]const u8 {
    return std.fmt.bufPrint(buf, "{s}{s}.{s}", .{ prefix, part, tail });
}

/// The store's index-only presence check; a store without one holds no block-FP8 projection.
fn has(store: anytype, name: []const u8) bool {
    const S = switch (@typeInfo(@TypeOf(store))) {
        .pointer => |p| p.child,
        else => @TypeOf(store),
    };
    if (!@hasDecl(S, "has")) return false;
    return store.has(name);
}

/// A projection is block-FP8 exactly when `{module}.weight_scale_inv` is in the index: no shard is opened.
pub fn isBlock(store: anytype, module: []const u8) bool {
    var buf: [512]u8 = undefined;
    const name = nameOf(&buf, module, "", fp8.scale_tail) catch return false;
    return has(store, name);
}

/// Any part of a stitched group stores block-FP8.
pub fn anyBlock(store: anytype, prefix: []const u8, names: []const []const u8) bool {
    var buf: [512]u8 = undefined;
    for (names) |part| {
        const name = nameOf(&buf, prefix, part, fp8.scale_tail) catch continue;
        if (has(store, name)) return true;
    }
    return false;
}

/// Block-FP8 refusals under a head split since boot: it tells the cut loaders' own refusal from their generic one.
pub var cut_refusals: std.atomic.Value(usize) = .init(0);

/// The rank-cut loaders do not cover block-FP8 mixers: a head split (world > 1) stops here, naming the tensor.
pub fn refuseCut(store: anytype, prefix: []const u8, names: []const []const u8, why: ?*Why) error{UnsupportedQuantization}!void {
    var buf: [512]u8 = undefined;
    for (names) |part| {
        const name = nameOf(&buf, prefix, part, fp8.scale_tail) catch continue;
        if (has(store, name)) {
            _ = cut_refusals.fetchAdd(1, .monotonic);
            return fail(why, error.UnsupportedQuantization, "{s}: block-FP8 mixer under a head split (world > 1); the rank cut does not cover it", .{name});
        }
    }
}

/// Read one projection's parts (appended to `prefix`) of `n` rows by `k` inputs, copying planes before the next shard.
pub fn read(a: std.mem.Allocator, store: anytype, prefix: []const u8, names: []const []const u8, n: usize, k: usize, why: ?*Why) !Packed {
    if (names.len == 0 or names.len > max_parts)
        return fail(why, error.UnexpectedTensor, "{s}: {d} parts, 1 to {d} expected", .{ prefix, names.len, max_parts });
    if (n == 0 or k == 0)
        return fail(why, error.UnexpectedTensor, "{s}: zero rows or inputs ({d} x {d})", .{ prefix, n, k });
    const nb = fp8.blocks(n);
    const kb = fp8.blocks(k);
    // codes past the block-FP8 rows stay zero and the grid past them stays 1.0: the tail's rows read as 0 * 1.0
    const full = try a.alloc(u8, try std.math.mul(usize, n, k));
    defer a.free(full);
    @memset(full, 0);
    const grid = try a.alloc(f32, try std.math.mul(usize, nb, kb));
    defer a.free(grid);
    @memset(grid, 1.0);
    var tail: std.ArrayList(u8) = .empty;
    errdefer tail.deinit(a);

    var rows: usize = 0; // block-FP8 rows read
    var tail_rows: usize = 0;
    var width: usize = 0;
    var buf: [512]u8 = undefined;
    for (names) |part| {
        const wname = try nameOf(&buf, prefix, part, "weight");
        const w = try store.tensor(wname);
        if (w.rank != 2 or w.dim(0) == 0 or w.dim(1) == 0)
            return fail(why, error.UnexpectedTensor, "{s}: rank {d} shape {d} x {d}, a matrix with rows and inputs expected", .{ wname, w.rank, w.dim(0), w.dim(1) });
        const pn = w.dim(0);
        const pk = w.dim(1);
        if (width != 0 and pk != width)
            return fail(why, error.UnexpectedTensor, "{s}: {d} inputs, the group has {d}", .{ wname, pk, width });
        width = pk;
        var nbuf: [512]u8 = undefined;
        const has_inv = has(store, try nameOf(&nbuf, prefix, part, fp8.scale_tail));
        var mbuf: [512]u8 = undefined;
        const has_mx = has(store, try nameOf(&mbuf, prefix, part, "weight_scale"));
        if (has_inv) {
            if (w.dtype != .f8_e4m3)
                return fail(why, error.UnsupportedQuantization, "{s}: {t} beside a {s}; a scale without FP8 codes", .{ wname, w.dtype, fp8.scale_tail });
            if (has_mx)
                return fail(why, error.UnsupportedQuantization, "{s}: both {s} and weight_scale are stored; ambiguous format", .{ wname, fp8.scale_tail });
            if (tail_rows != 0)
                return fail(why, error.UnexpectedTensor, "{s}: a block-FP8 part follows a BF16 part; block-FP8 parts must lead", .{wname});
            if (pn % fp8.block != 0 or pk % fp8.block != 0)
                return fail(why, error.UnexpectedTensor, "{s}: {d} x {d} is not a whole number of 128 x 128 blocks", .{ wname, pn, pk });
            if (w.bytes.len != pn * pk)
                return fail(why, error.UnexpectedTensor, "{s}: {d} bytes, {d} x {d} codes expected", .{ wname, w.bytes.len, pn, pk });
            if (rows + pn > n)
                return fail(why, error.UnexpectedTensor, "{s}: rows reach {d}, the projection has {d}", .{ wname, rows + pn, n });
            if (pk != k)
                return fail(why, error.UnexpectedTensor, "{s}: {d} inputs, {d} expected", .{ wname, pk, k });
            @memcpy(full[rows * k ..][0 .. pn * pk], w.bytes); // before the store moves on
            const sname = try nameOf(&nbuf, prefix, part, fp8.scale_tail);
            const s = try store.tensor(sname);
            if (s.dtype != .f32)
                return fail(why, error.UnexpectedTensor, "{s}: {t} scales; only f32 is admitted", .{ sname, s.dtype });
            const want: [2]usize = .{ pn / fp8.block, pk / fp8.block };
            if (!s.is(.f32, &want) or s.bytes.len != want[0] * want[1] * 4)
                return fail(why, error.UnexpectedTensor, "{s}: shape {d} x {d} ({d} bytes), {d} x {d} expected", .{ sname, s.dim(0), s.dim(1), s.bytes.len, want[0], want[1] });
            try fp8.widen(s, grid[rows / fp8.block * kb ..][0 .. want[0] * want[1]], false);
            rows += pn;
            continue;
        }
        // no scale_inv beside it: only a BF16 part, trailing, belongs to a block-FP8 group
        if (w.dtype != .bf16)
            return fail(why, error.UnsupportedQuantization, "{s}: {t} without {s} in a block-FP8 group; mixed format", .{ wname, w.dtype, fp8.scale_tail });
        if (pk != k)
            return fail(why, error.UnexpectedTensor, "{s}: {d} inputs, {d} expected", .{ wname, pk, k });
        if (w.bytes.len != pn * pk * 2)
            return fail(why, error.UnexpectedTensor, "{s}: {d} bytes, {d} x {d} BF16 expected", .{ wname, w.bytes.len, pn, pk });
        try tail.appendSlice(a, w.bytes);
        tail_rows += pn;
    }
    if (rows == 0)
        return fail(why, error.UnexpectedTensor, "{s}: no block-FP8 part", .{prefix});
    if (rows + tail_rows != n or width != k)
        return fail(why, error.UnexpectedTensor, "{s}: {d} rows of {d} inputs read, {d} x {d} expected", .{ prefix, rows + tail_rows, width, n, k });

    const npad = cuda.fp8.padded(n);
    const codes = try a.alloc(u8, npad * k);
    errdefer a.free(codes);
    cuda.fp8.packCodes(codes, full, n, k);
    const scales = try a.alloc(f32, npad * (k / cuda.fp8.group));
    errdefer a.free(scales);
    cuda.fp8.packScales(scales, grid, n, k);
    return .{ .n = n, .k = k, .codes = codes, .scales = scales, .tail = try tail.toOwnedSlice(a), .tail_rows = tail_rows };
}

var loaded_projections: std.atomic.Value(usize) = .init(0);
var loaded_tails: std.atomic.Value(usize) = .init(0);

/// The boot line's text for `projections` block-FP8 projections, `tails` of them with a BF16 tail (null: none loaded).
pub fn formatLine(buf: []u8, projections: usize, tails: usize) ?[]const u8 {
    if (projections == 0) return null;
    return std.fmt.bufPrint(buf, "block-FP8 mixers: {d} projections ({d} with a BF16 tail) on the fp8g lane", .{ projections, tails }) catch null;
}

/// The boot line (I6): how many projections took the block-FP8 path and how many keep a BF16 tail; null: none did.
pub fn bootLine(buf: []u8) ?[]const u8 {
    return formatLine(buf, loaded_projections.load(.monotonic), loaded_tails.load(.monotonic));
}

/// The widest BF16 tail among the layers' block-FP8 stitched projections (their scratch plane's width).
pub fn tailRows(layers: anytype) usize {
    var rows: usize = 0;
    for (layers) |l| if (l.proj.tail) |t| {
        rows = @max(rows, t.rows);
    };
    return rows;
}

/// Upload a packed projection: the lane's resident codes and scales, and the tail's own BF16 weight.
pub fn upload(a: std.mem.Allocator, d: *const cuda.Driver, value: Packed) !projection.Projection {
    var p = projection.Projection.empty(d);
    p.w = try cuda.DeviceBuffer.fromHost(d, value.codes);
    errdefer p.w.free();
    p.s = try cuda.DeviceBuffer.fromHost(d, std.mem.sliceAsBytes(value.scales));
    errdefer p.s.free();
    p.n = value.n;
    p.k = value.k;
    p.native = cuda.fp8.weight(p.w.ptr, p.s.ptr, value.n, value.k);
    if (value.tail_rows != 0) {
        const t = try projection.dense(a, d, .{ .dtype = .bf16, .rank = 2, .shape = .{ value.tail_rows, value.k, 1, 1, 1 }, .bytes = value.tail });
        p.tail = .{ .w = t.w, .native = t.native.?, .from = value.tailFrom(), .rows = value.tail_rows };
        _ = loaded_tails.fetchAdd(1, .monotonic);
    }
    _ = loaded_projections.fetchAdd(1, .monotonic);
    return p;
}

/// Read, pack and upload one block-FP8 projection; the packed host buffers live only for this call.
pub fn load(a: std.mem.Allocator, d: *const cuda.Driver, store: anytype, prefix: []const u8, names: []const []const u8, n: usize, k: usize) !projection.Projection {
    var value = try read(a, store, prefix, names, n, k, null);
    defer value.deinit(a);
    return upload(a, d, value);
}

/// Logs the block-FP8 boot summary once when any block-FP8 mixer/shared projection loaded.
pub fn logBoot() void {
    var line: [160]u8 = undefined;
    if (bootLine(&line)) |text| std.log.info("flashnext: {s}", .{text});
}
