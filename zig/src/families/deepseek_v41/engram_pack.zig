//! The release's FP8 Engram tables as the packed row shards `engram_rows` reads, streamed; and a read-back check.
const std = @import("std");
const er = @import("engram_rows.zig");
const Pack = @import("pack.zig").Pack;
const Info = @import("pack.zig").Info;
pub const Plan = @import("engram_tables.zig").Plan;
pub const Span = @import("engram_tables.zig").Span;

const Io = std.Io;

pub const default_chunk: u64 = 1 << 16;
const weight_suffix = ".engram.embed.weight";

/// The shard's file name for one rank of one world (`engram_rows` opens exactly this name).
pub fn shardName(buf: []u8, layer: u32, span: Span) ![]u8 {
    return std.fmt.bufPrint(buf, "engram-l{d}-r{d}of{d}.bin", .{ layer, span.rank, span.world });
}

/// The shard's header block: magic, layer, first row, end row, total rows, row bytes, then zeros to 4096.
pub fn header(layer: u32, span: Span) [er.header_bytes]u8 {
    var b: [er.header_bytes]u8 = @splat(0);
    for ([_]u64{ er.magic, layer, span.lo, span.hi, span.total, er.row_bytes }, 0..) |v, i| std.mem.writeInt(u64, b[8 * i ..][0..8], v, .little);
    return b;
}

/// The release's Engram layers, ascending: every `layers.N.engram.embed.weight` the pack holds.
pub fn layersOf(a: std.mem.Allocator, p: *const Pack) ![]u32 {
    var out: std.ArrayList(u32) = .empty;
    errdefer out.deinit(a);
    var it = p.names.iterator();
    while (it.next()) |e| {
        const n = e.key_ptr.*;
        if (!std.mem.startsWith(u8, n, "layers.") or !std.mem.endsWith(u8, n, weight_suffix)) continue;
        const id = n["layers.".len .. n.len - weight_suffix.len];
        try out.append(a, std.fmt.parseInt(u32, id, 10) catch continue);
    }
    std.mem.sort(u32, out.items, {}, std.sort.asc(u32));
    return out.toOwnedSlice(a);
}

/// The table of `layer`: its E4M3 codes [rows][256] and E8M0 scales [rows][8], shapes checked.
pub fn tableOf(p: *const Pack, layer: u32) !Plan {
    var buf: [96]u8 = undefined;
    const w = try p.need(try std.fmt.bufPrint(&buf, "layers.{d}{s}", .{ layer, weight_suffix }));
    if (w.rank != 2 or w.shape[0] == 0) return error.InvalidEngramTable;
    return Plan.fromPack(p, layer, w.shape[0]);
}

/// The manifest's row indices: up to `n` seeded random rows, plus the first and last, ascending.
pub fn samples(a: std.mem.Allocator, rows: u64, n: u64, seed: u64) ![]u64 {
    if (rows == 0) return error.NoEngramTableRows;
    const want: u64 = @min(n, rows);
    var out: std.ArrayList(u64) = .empty;
    errdefer out.deinit(a);
    var rng = std.Random.DefaultPrng.init(seed);
    var drawn: u64 = 0;
    while (drawn < want) {
        const x = rng.random().uintLessThan(u64, rows);
        if (std.mem.indexOfScalar(u64, out.items, x) == null) {
            drawn += 1;
            try out.append(a, x);
        }
    }
    for ([_]u64{ 0, rows - 1 }) |x| if (std.mem.indexOfScalar(u64, out.items, x) == null) try out.append(a, x);
    std.mem.sort(u64, out.items, {}, std.sort.asc(u64));
    return out.toOwnedSlice(a);
}

pub const Progress = *const fn (layer: u32, done: u64, total: u64) void;

/// Writes `span`'s rows of layer's table to its shard through a synced `.part` file, `chunk` rows at a time.
pub fn pack(a: std.mem.Allocator, io: Io, p: *const Pack, dir: Io.Dir, layer: u32, span: Span, chunk: u64, progress: ?Progress) !u64 {
    if (chunk == 0) return error.InvalidChunk;
    const t = try tableOf(p, layer);
    if (span.total != t.rows or span.lo > span.hi or span.hi > t.rows) return error.InvalidEngramSpan;
    var name_buf: [64]u8 = undefined;
    const name = try shardName(&name_buf, layer, span);
    var part_buf: [72]u8 = undefined;
    const part = try std.fmt.bufPrint(&part_buf, "{s}.part", .{name});
    const file = try dir.createFile(io, part, .{});
    var closed = false;
    errdefer {
        if (!closed) file.close(io);
        dir.deleteFile(io, part) catch {};
    }
    const head = header(layer, span);
    try file.writePositionalAll(io, &head, 0);
    const n: usize = @intCast(@max(1, @min(chunk, span.hi - span.lo)));
    const codes = try a.alloc(u8, n * er.values);
    defer a.free(codes);
    const scales = try a.alloc(u8, n * 8);
    defer a.free(scales);
    const out = try a.alloc(u8, n * er.row_bytes);
    defer a.free(out);
    var row: u64 = span.lo;
    while (row < span.hi) {
        const k: usize = @intCast(@min(n, span.hi - row));
        try p.read(io, t.weight, .{ .offset = row * er.values, .len = k * er.values }, codes[0 .. k * er.values]);
        try p.read(io, t.scale, .{ .offset = row * 8, .len = k * 8 }, scales[0 .. k * 8]);
        for (0..k) |i| {
            @memcpy(out[i * er.row_bytes ..][0..er.values], codes[i * er.values ..][0..er.values]);
            @memcpy(out[i * er.row_bytes + er.values ..][0..8], scales[i * 8 ..][0..8]);
        }
        try file.writePositionalAll(io, out[0 .. k * er.row_bytes], er.header_bytes + (row - span.lo) * er.row_bytes);
        row += k;
        if (progress) |f| f(layer, row - span.lo, span.hi - span.lo);
    }
    try file.sync(io);
    file.close(io);
    closed = true;
    try dir.rename(part, dir, name, io);
    return span.hi - span.lo;
}

pub const Verified = struct { rows: u64, bad: u64 };

pub const InplaceVerified = struct { rows: u64 = 0, bad: u64 = 0, reads: u64 = 0, bytes: u64 = 0, elapsed_ns: u64 = 0 };

fn addEdge(ids: *[18]i64, count: *usize, row: u64) void {
    const id: i64 = @intCast(row);
    if (std.mem.indexOfScalar(i64, ids[0..count.*], id) != null) return;
    ids[count.*] = id;
    count.* += 1;
}

/// Both sides of the first/last internal sector and page boundaries of either array's rank range.
fn edgeRows(plan: Plan, span: Span, ids: *[18]i64) usize {
    if (span.lo == span.hi) return 0;
    var n: usize = 0;
    addEdge(ids, &n, span.lo);
    addEdge(ids, &n, span.hi - 1);
    for ([_]Info{ plan.weight, plan.scale }, [_]u64{ er.values, 8 }) |info, width| {
        const begin = info.start + span.lo * width;
        const end = info.start + span.hi * width;
        for ([_]u64{ er.sector, er.page }) |align_bytes| {
            const first = std.mem.alignForward(u64, begin + 1, align_bytes);
            const last = std.mem.alignBackward(u64, end - 1, align_bytes);
            if (first > last) continue;
            for ([_]u64{ first, last }) |border| {
                addEdge(ids, &n, (border - 1 - info.start) / width);
                addEdge(ids, &n, (border - info.start) / width);
            }
        }
    }
    return n;
}

/// The server's reader, independently checked against release bytes, and optionally the packed reader.
pub fn verifyInplace(a: std.mem.Allocator, io: Io, p: *const Pack, packed_dir: ?[]const u8, layers: []const u32, spans: []const Span, n: u64, seed: u64) !InplaceVerified {
    if (comptime @import("builtin").os.tag != .linux) return error.EngramInplaceRequiresLinux;
    const nowNs = @import("engram_io.zig").nowNs;
    const started = nowNs();
    const rows = try er.openInplace(a, p, layers, spans, 4096);
    defer rows.close();
    const packed_rows = if (packed_dir) |dir| try er.Rows.open(a, dir, spans[0].rank, spans[0].world, layers, 4096) else null;
    defer if (packed_rows) |r| r.close();
    var rng = std.Random.DefaultPrng.init(seed);
    var v: InplaceVerified = .{};
    const batch = 64;
    var ids: [batch]i64 = undefined;
    var got: [batch * er.values]u16 = undefined;
    var actual: [batch * er.row_bytes]u8 = undefined;
    var packed_bf16: [batch * er.values]u16 = undefined;
    var packed_bytes: [batch * er.row_bytes]u8 = undefined;
    for (layers, spans, 0..) |layer, span, li| {
        const plan = try tableOf(p, layer);
        if (packed_rows) |r| if (!std.meta.eql(r.tables[li].h, rows.tables[li].h)) return error.InvalidEngramSpan;
        var edges: [18]i64 = undefined;
        const edge_count = edgeRows(plan, span, &edges);
        if (edge_count == 0) continue;
        const count = try std.math.add(u64, n, edge_count);
        var done: u64 = 0;
        while (done < count) {
            const k: usize = @intCast(@min(batch, count - done));
            for (ids[0..k], 0..) |*id, i| {
                const at = done + i;
                id.* = if (at < edge_count) edges[at] else @intCast(span.lo + rng.random().uintLessThan(u64, span.hi - span.lo));
            }
            try rows.rowsWithRecords(li, ids[0..k], got[0 .. k * er.values], actual[0 .. k * er.row_bytes]);
            if (packed_rows) |r| try r.rowsWithRecords(li, ids[0..k], packed_bf16[0 .. k * er.values], packed_bytes[0 .. k * er.row_bytes]);
            for (ids[0..k], 0..) |id, i| {
                const row: u64 = @intCast(id);
                var reference: [er.row_bytes]u8 = undefined;
                const weights = reference[0..er.values];
                const scales = reference[er.values..];
                try p.read(io, plan.weight, .{ .offset = row * weights.len, .len = weights.len }, weights);
                try p.read(io, plan.scale, .{ .offset = row * scales.len, .len = scales.len }, scales);
                var expected: [er.values]u16 = undefined;
                try (er.Table{ .weights = weights, .scales = scales, .rows = 1 }).row(0, &expected);
                const codes = actual[i * er.row_bytes ..][0..er.row_bytes];
                const bits = got[i * er.values ..][0..er.values];
                if (!std.mem.eql(u8, codes, &reference) or !std.mem.eql(u16, bits, &expected) or
                    (packed_rows != null and (!std.mem.eql(u8, codes, packed_bytes[i * er.row_bytes ..][0..er.row_bytes]) or
                        !std.mem.eql(u16, bits, packed_bf16[i * er.values ..][0..er.values])))) v.bad += 1;
            }
            v.rows += k;
            done += k;
        }
    }
    v.reads = rows.stats.reads;
    v.bytes = rows.stats.bytes;
    v.elapsed_ns = nowNs() - started;
    return v;
}

/// Reads rows of each layer's span through `engram_rows` and compares them with the release bytes decoded by `Table`.
pub fn verify(a: std.mem.Allocator, io: Io, p: *const Pack, dir_path: []const u8, layers: []const u32, spans: []const Span, n: u64, seed: u64) !Verified {
    if (spans.len != layers.len or layers.len == 0) return error.InvalidEngramSpan;
    for (spans) |sp| if (sp.rank != spans[0].rank or sp.world != spans[0].world) return error.InvalidEngramSpan;
    const rows = try er.Rows.open(a, dir_path, spans[0].rank, spans[0].world, layers, 4096);
    defer rows.close();
    var rng = std.Random.DefaultPrng.init(seed);
    var v: Verified = .{ .rows = 0, .bad = 0 };
    const batch = 64;
    var idx: [batch]i64 = undefined;
    var got: [batch * er.values]u16 = undefined;
    for (layers, spans, 0..) |layer, sp, li| {
        const t = try tableOf(p, layer);
        const len = sp.hi - sp.lo;
        if (len == 0) continue;
        const every = n >= len;
        const want = if (every) len else @min(len, n + 2);
        var done: u64 = 0;
        while (done < want) {
            const k: usize = @intCast(@min(batch, want - done));
            for (idx[0..k], 0..) |*x, i| {
                const at = done + i;
                x.* = @intCast(sp.lo + if (every) at else if (at == 0) 0 else if (at == 1) len - 1 else rng.random().uintLessThan(u64, len));
            }
            try rows.rows(li, idx[0..k], er.values, got[0 .. k * er.values]);
            for (idx[0..k], 0..) |x, i| {
                var codes: [er.values]u8 = undefined;
                var sc: [8]u8 = undefined;
                const r: u64 = @intCast(x);
                try p.read(io, t.weight, .{ .offset = r * er.values, .len = er.values }, &codes);
                try p.read(io, t.scale, .{ .offset = r * 8, .len = 8 }, &sc);
                var exp: [er.values]u16 = undefined;
                try (er.Table{ .weights = &codes, .scales = &sc, .rows = 1 }).row(0, &exp);
                v.rows += 1;
                if (!std.mem.eql(u16, &exp, got[i * er.values ..][0..er.values])) v.bad += 1;
            }
            done += k;
        }
    }
    return v;
}
