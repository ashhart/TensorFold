//! FITQ 2.0 projections and experts for the EXL3 kernels; from FITQ (github.com/Morrowmake/fitq, Apache-2.0).
const std = @import("std");
const core = @import("core");
const cuda = @import("cuda");
const exl3 = @import("cuda_exl3.zig");
const projection = @import("cuda_proj.zig");
pub const Span = @import("cuda_shard.zig").Span;
const v2 = core.fitq.v2;
const tables = cuda.exl3.fitq2_tiles;
pub const Record = std.meta.Elem(@FieldType(v2.Head, "records"));

const block = 128; // the rotation the kernels undo, and the unit a rank's share is cut in

/// A FITQ 2.0 folder's records (its manifest) and its shared input signs, whose names lie outside the model's prefix.
pub const Pack = struct {
    header: v2.Header,
    signs: core.Checkpoint,

    pub fn open(gpa: std.mem.Allocator, io: std.Io, dir: []const u8) !Pack {
        var header = try v2.readHeader(gpa, io, dir, null);
        errdefer header.deinit();
        return .{ .header = header, .signs = try core.Checkpoint.openModelPrefixes(gpa, io, dir, &.{ "L", "MTP.", "HEAD." }) };
    }

    pub fn close(p: *Pack) void {
        core.checkpoint.cache.close(&p.signs);
        p.header.deinit();
    }

    pub fn record(p: *const Pack, name: []const u8) !*const Record {
        const idx = p.header.index();
        if (idx.find(name)) |r| return r;
        if (idx.skip(name)) |s| {
            std.log.warn("{s}: the container skipped it, so no loader can read it: {s}", .{ name, s.why });
            return error.MissingTensor;
        }
        std.log.warn("{s}: not in {s}", .{ name, v2.manifest_filename });
        return error.MissingTensor;
    }

    pub fn inputSigns(p: *Pack, r: *const Record, k: usize) ![]const u8 {
        var buf: [256]u8 = undefined;
        const t = try p.signs.get(try std.fmt.bufPrint(&buf, "{s}.signs", .{r.sign_in orelse return error.BadScales}));
        if (t.dtype != .u32 or t.bytes.len != k / 8) return error.BadScales;
        return t.bytes;
    }
};

/// The kernels' width of `r`, which holds a K x N projection they take (fitq2_tiles.admit).
fn check(r: *const Record, k: usize, n: usize) !u32 {
    const h = tables.admit(r) catch |e| {
        std.log.warn("{s}: {t} {any}, rotated in {d} and {d}: {t}", .{ r.name, r.kind, r.shape[0..r.rank], r.rot_in, r.rot_out, e });
        return e;
    };
    if (r.shape[0] == n and r.shape[1] == k) return h;
    std.log.warn("{s}: {any}; GLM reads it as [{d}, {d}]", .{ r.name, r.shape[0..r.rank], n, k });
    return error.Exl3Shape;
}

/// Inputs' or outputs' share [s.lo, s.hi) of `k` in whole blocks.
fn whole(s: Span, k: usize) !void {
    if (s.lo % block != 0 or s.hi % block != 0 or s.lo >= s.hi or s.hi > k) return error.Exl3Shape;
}

/// The tiles of inputs `ks` and outputs `ns` onto the host bytes, K-major as stored, each one's words paired.
fn tiles(L: anytype, bytes: []const u8, h: u32, n: usize, ks: Span, ns: Span) !void {
    const words = cuda.exl3.tileWords(h);
    const row = n / 16 * words;
    const in = std.mem.bytesAsSlice(u32, bytes);
    const out = std.mem.bytesAsSlice(u32, try L.host.addManyAsSlice(L.gpa, ks.len() / 16 * (ns.len() / 16) * words * 4));
    var at: usize = 0;
    for (ks.lo / 16..ks.hi / 16) |kt| for (ns.lo / 16..ns.hi / 16) |nt| {
        tables.pairWords(h, out[at..][0..words], in[kt * row + nt * words ..][0..words]);
        at += words;
    };
}

/// plain8's rows [N, K] as tiles: output by output, its 16 inputs in order (fitq2_lane.cuh's Plain8).
fn plainTiles(L: anytype, bytes: []const u8, k: usize, ks: Span, ns: Span) !void {
    try L.host.ensureUnusedCapacity(L.gpa, ks.len() * ns.len());
    var kt = ks.lo;
    while (kt < ks.hi) : (kt += 16) for (ns.lo..ns.hi) |n| L.host.appendSliceAssumeCapacity(bytes[n * k + kt ..][0..16]);
}

/// Input signs [s.lo, s.hi) as the fp16 factors a rotation takes.
fn putSigns(L: anytype, bits: []const u8, s: Span) !void {
    for (s.lo..s.hi) |i| {
        const v: f16 = if (v2.codes.signBit(bits, i) == 1) -1 else 1;
        try L.host.appendSlice(L.gpa, std.mem.asBytes(&v));
    }
}

/// Outputs [s.lo, s.hi)'s s_row, each with its output's sign; the kernels apply the width's unit.
fn putScales(L: anytype, rows: []const u8, signs: ?[]const u8, s: Span) !void {
    for (s.lo..s.hi) |i| {
        const v: f32 = @bitCast(std.mem.readInt(u32, rows[4 * i ..][0..4], .little));
        const out = if (signs) |b| (if (v2.codes.signBit(b, i) == 1) -v else v) else v;
        try L.host.appendSlice(L.gpa, std.mem.asBytes(&out));
    }
}

/// The loader's staged bytes on the device, under `name`.
fn upload(L: anytype, comptime name: []const u8, args: anytype) !tables.Buffer {
    const bytes = L.host.items.len;
    return .{ .ptr = try L.put(name, args), .bytes = bytes };
}

/// A projection's parts, each checked against the shapes its record gives.
const Parts = struct { r: *const Record, h: u32, bytes: []const u8, s_row: []const u8, signs: ?[]const u8, in: []const u8 };

/// `name` is the record's: a tensor's with its ".weight", a routed expert's without.
fn parts(L: anytype, p: anytype, comptime name: []const u8, args: anytype, k: usize, n: usize) !Parts {
    if (k % block != 0 or n % block != 0) return error.Exl3Shape;
    const plain = try L.has(name ++ ".q", args);
    const t = if (plain) try L.get(name ++ ".q", args) else try L.get(name ++ ".streams", args);
    const r = try p.record(L.last[0 .. L.last.len - @as(usize, if (plain) ".q".len else ".streams".len)]);
    const h = try check(r, k, n);
    if (plain != (r.kind == .plain8)) return error.BadTrellis;
    if (t.bytes.len != k / 16 * (n / 16) * cuda.exl3.tileWords(h) * 4) return error.BadTrellis;
    const s = try L.get(name ++ ".s_row", args);
    if (!s.is(.f32, &.{n})) return error.BadScales;
    const signs: ?[]const u8 = if (plain) null else (try L.get(name ++ ".out_signs", args)).bytes;
    if (signs) |b| if (b.len != n / 8) return error.BadScales;
    return .{ .r = r, .h = h, .bytes = t.bytes, .s_row = s.bytes, .signs = signs, .in = try p.inputSigns(r, k) };
}

/// A rank's inputs `ks` and outputs `ns` of a stored K x N projection (cuda_mul1_load.cut's).
pub fn cut(L: anytype, p: anytype, comptime name: []const u8, args: anytype, k: usize, n: usize, ks: Span, ns: Span) !cuda.exl3.Weight {
    try whole(ks, k);
    try whole(ns, n);
    const w = try parts(L, p, name ++ ".weight", args, k, n);
    if (w.r.kind == .plain8) try plainTiles(L, w.bytes, k, ks, ns) else try tiles(L, w.bytes, w.h, n, ks, ns);
    const trellis = try upload(L, name ++ ".trellis", args);
    try putSigns(L, w.in, ks);
    const suh = try upload(L, name ++ ".suh", args);
    try putScales(L, w.s_row, w.signs, ns);
    const svh = try upload(L, name ++ ".svh", args);
    const out = try tables.weight(w.r, .{ .trellis = trellis, .suh = suh, .svh = svh, .k = ks.len(), .n = ns.len() });
    if (@hasField(@TypeOf(L.*), "tools")) try (L.tools.mul1 orelse return error.FormatNotLoaded).reserve(L.stream, out);
    return out;
}

/// `first` packed beside `second` in bf16, as released (GLM-5.4's q_a and kv_a).
pub fn beside(L: anytype, p: anytype, comptime first: []const u8, comptime second: []const u8, args: anytype, k: usize, n0: usize, n1: usize) !projection.Proj {
    const w = try cut(L, p, first, args, k, n0, .{ .lo = 0, .hi = k }, .{ .lo = 0, .hi = n0 });
    const t = try L.get(second ++ ".weight", args);
    if (!t.is(.bf16, &.{ n1, k })) return error.UnexpectedTensor;
    try L.host.appendSlice(L.gpa, t.bytes);
    return .{ .exl3_beside = .{ .first = w, .rest = try L.put(second, args) } };
}

/// A packed record's rows [lo..hi) as the original basis's bf16, staged like a plain tensor's rows.
/// The fitq-aware shape of the per-head kv_b absorb: fitq_decode's rows and its un-rotation, rounded
/// to bf16 once — the values the mul1 kernels dequantize in register, and the engine's exact weights
/// are the same basis. `lo` and `hi` are multiples of 16 and of the record's rot_out.
pub fn absorbRows(L: anytype, p: anytype, name: []const u8, lo: usize, hi: usize) !void {
    if (lo % 16 != 0 or hi % 16 != 0 or hi < lo) return error.BadRows;
    var pbuf: [256]u8 = undefined;
    var r = (try p.record(try std.fmt.bufPrint(&pbuf, "{s}{s}", .{ L.prefix, name }))).*;
    const d = r.shape[1];
    var part: [224]u8 = undefined;
    r.parts.streams = (try L.get("{s}", .{try std.fmt.bufPrint(&part, "{s}.streams", .{name})})).bytes;
    r.parts.s_row = (try L.get("{s}", .{try std.fmt.bufPrint(&part, "{s}.s_row", .{name})})).bytes;
    r.parts.out_signs = (try L.get("{s}", .{try std.fmt.bufPrint(&part, "{s}.out_signs", .{name})})).bytes;
    if (r.code2) |c2| {
        if (r.parts.streams.len != r.shape[0] / 16 * (d / 16) * @as(usize, c2.spec().W) * 4) return error.BadTrellis;
    }
    if (r.parts.s_row.len != r.shape[0] * 4 or r.parts.out_signs.len != r.shape[0] / 8) return error.BadScales;
    if (r.rot_out > 1 and (lo % r.rot_out != 0 or hi % r.rot_out != 0)) return error.BadRows;
    const n = hi - lo;
    const q = try L.gpa.alloc(u8, n * d);
    defer L.gpa.free(q);
    const wt = try L.gpa.alloc(f32, n * d);
    defer L.gpa.free(wt);
    const step = core.fitq.decode.rowStep(&r);
    var at = lo;
    while (at < hi) : (at += step) {
        const end = @min(at + step, hi);
        core.fitq.decode.rows(&r, at, end, q[(at - lo) * d ..], wt[(at - lo) * d ..]);
    }
    const signs = try p.inputSigns(&r, d);
    const scratch = try L.gpa.alloc(f64, n * d);
    defer L.gpa.free(scratch);
    const out = try L.gpa.alloc(f32, n * d);
    defer L.gpa.free(out);
    core.fitq.decode.original(&r, signs, lo, hi, wt, out, scratch);
    for (out) |v| try L.host.appendSlice(L.gpa, std.mem.asBytes(&core.bf16_round.bits(v)));
}

/// A record's whole `[rows, cols]` matrix as the original basis's bf16, staged in row chunks.
/// The fitq-aware shape of a plain `get` plus `whole`: the record stands beside the tensor it replaces.
pub fn stageWhole(L: anytype, p: anytype, name: []const u8, rows: usize, cols: usize) !void {
    var pbuf: [256]u8 = undefined;
    var r = (try p.record(try std.fmt.bufPrint(&pbuf, "{s}{s}", .{ L.prefix, name }))).*;
    if (r.shape[0] != rows or r.shape[1] != cols) return error.BadShape;
    const d = r.shape[1];
    var part: [256]u8 = undefined;
    switch (r.kind) {
        .@"packed" => {
            r.parts.streams = (try L.get("{s}", .{try std.fmt.bufPrint(&part, "{s}.streams", .{name})})).bytes;
            r.parts.s_row = (try L.get("{s}", .{try std.fmt.bufPrint(&part, "{s}.s_row", .{name})})).bytes;
            r.parts.out_signs = (try L.get("{s}", .{try std.fmt.bufPrint(&part, "{s}.out_signs", .{name})})).bytes;
        },
        .packedrow => {
            r.parts.streams = (try L.get("{s}", .{try std.fmt.bufPrint(&part, "{s}.streams", .{name})})).bytes;
            r.parts.scale = (try L.get("{s}", .{try std.fmt.bufPrint(&part, "{s}.scales", .{name})})).bytes;
        },
        .int8row, .plain8 => {
            r.parts.u8 = (try L.get("{s}", .{try std.fmt.bufPrint(&part, "{s}.q", .{name})})).bytes;
            r.parts.scale = (try L.get("{s}", .{try std.fmt.bufPrint(&part, "{s}.scales", .{name})})).bytes;
        },
        else => return error.BadShape,
    }
    const step = core.fitq.decode.rowStep(&r);
    const q = try L.gpa.alloc(u8, step * d);
    defer L.gpa.free(q);
    const wt = try L.gpa.alloc(f32, step * d);
    defer L.gpa.free(wt);
    const out = try L.gpa.alloc(f32, step * d);
    defer L.gpa.free(out);
    const scratch = try L.gpa.alloc(f64, step * d);
    defer L.gpa.free(scratch);
    const signs: ?[]const u8 = if (r.rot_in > 1) try p.inputSigns(&r, d) else null;
    const rotated = r.rot_in > 1 or r.rot_out > 1;
    var at: usize = 0;
    while (at < rows) : (at += step) {
        const end = @min(at + step, rows);
        const n = end - at;
        core.fitq.decode.rows(&r, at, end, q[0 .. n * d], wt[0 .. n * d]);
        if (rotated) {
            core.fitq.decode.original(&r, signs.?, at, end, wt[0 .. n * d], out[0 .. n * d], scratch[0 .. n * d]);
            for (out[0 .. n * d]) |v| try L.host.appendSlice(L.gpa, std.mem.asBytes(&core.bf16_round.bits(v)));
        } else for (wt[0 .. n * d]) |v| try L.host.appendSlice(L.gpa, std.mem.asBytes(&core.bf16_round.bits(v)));
    }
}

/// Layer `i`'s experts, each by its own cut of gate and up's columns and down's rows; scales in rows of the widest.
pub fn experts(L: anytype, p: anytype, i: u32, dims: usize, inter: usize, cuts: []const Span) !exl3.Experts {
    const count = cuts.len;
    var most: usize = 0;
    for (cuts) |c| {
        try whole(c, inter);
        most = @max(most, c.len());
    }
    const all: Span = .{ .lo = 0, .hi = dims };
    var out: exl3.Experts = undefined;
    out.codebook = .mul1;
    out.mixed_gu = 0;
    out.mixed_d = 0;
    out.shx = true;
    var widths: [3]u32 = undefined;
    var checked: [3]tables.Table = undefined;
    var shared: ?[]const u8 = null; // the name of the layer's one set of gate and up input signs
    inline for (.{ "gate_up", "gate_up", "down" }, .{ "gt", "ut", "dt" }, .{ "suh_g", "suh_u", "suh_d" }, .{ "svh_g", "svh_u", "svh_d" }, 0..) |proj, tw, su, sv, pi| {
        const by_cols = pi < 2;
        const k = if (by_cols) dims else inter;
        const n = if (by_cols) 2 * inter else dims;
        const from = if (pi == 1) inter else 0; // up's outputs follow gate's
        const name = "layers.{d}.mlp.experts.{d}." ++ proj;
        const held = try L.gpa.alloc(Parts, count);
        defer L.gpa.free(held);
        const shares = try L.gpa.alloc(tables.Share, count);
        defer L.gpa.free(shares);
        const records = try L.gpa.alloc(*const Record, count);
        defer L.gpa.free(records);
        for (held, 0..) |*w, e| {
            w.* = try parts(L, p, name, .{ i, e }, k, n);
            if (w.h != held[0].h) return error.UnsupportedExl3Width; // the kernels are built a width each
            if (by_cols) {
                const s = w.r.sign_in.?;
                if (!std.mem.eql(u8, shared orelse s, s)) out.shx = false;
                shared = shared orelse s;
            }
            const c = cuts[e];
            const from_byte = L.host.items.len;
            if (by_cols) try tiles(L, w.bytes, w.h, n, all, .{ .lo = from + c.lo, .hi = from + c.hi }) else try tiles(L, w.bytes, w.h, n, c, all);
            shares[e] = .{ .ptr = 0, .bytes = L.host.items.len - from_byte, .held = c.len() / block };
            records[e] = w.r;
        }
        widths[pi] = held[0].h;
        var ptr: u64 = try L.put("layers.{d}.moe.exl3." ++ tw, .{i});
        const side: tables.Side = .{ .halves = held[0].h, .blocks = most / block, .across = dims / block };
        for (shares) |*x| {
            x.ptr = ptr;
            ptr += x.bytes;
        }
        const Sink = struct {
            to: @TypeOf(L),
            layer: u32,
            pub fn put(sink: @This(), what: enum { ptrs, entries }, bytes: []const u8) !u64 {
                try sink.to.host.appendSlice(sink.to.gpa, bytes);
                return if (what == .ptrs) sink.to.put("layers.{d}.moe.exl3." ++ tw ++ "_ptrs", .{sink.layer}) else sink.to.put("layers.{d}.moe.exl3." ++ tw ++ "_k2", .{sink.layer});
            }
        };
        checked[pi] = try side.table(L.gpa, records, shares, Sink{ .to = L, .layer = i });
        @field(out, tw) = checked[pi].ptrs;
        for (held, cuts) |w, c| {
            try putSigns(L, w.in, if (by_cols) all else c);
            if (!by_cols) try L.host.appendNTimes(L.gpa, 0, (most - c.len()) * 2);
        }
        @field(out, su) = try L.put("layers.{d}.moe.exl3." ++ su, .{i});
        for (held, cuts) |w, c| {
            try putScales(L, w.s_row, w.signs, if (by_cols) .{ .lo = from + c.lo, .hi = from + c.hi } else all);
            if (by_cols) try L.host.appendNTimes(L.gpa, 0, (most - c.len()) * 4);
        }
        @field(out, sv) = try L.put("layers.{d}.moe.exl3." ++ sv, .{i});
    }
    if (widths[0] != widths[1]) return error.UnsupportedExl3Width;
    out.uniform_gu = widths[0];
    out.uniform_d = widths[2];
    out.fitq = .{ .gate = checked[0], .up = checked[1], .down = checked[2] };
    out.k2, out.k2_up, out.k2_down = .{ checked[0].entries, checked[1].entries, checked[2].entries };
    return out;
}

test {
    _ = @import("cuda_fitq_load_test.zig");
}
