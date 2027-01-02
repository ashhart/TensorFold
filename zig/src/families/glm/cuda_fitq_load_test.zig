//! The FITQ 2.0 loader's uploads against the records they come from: tiles, signs and scales, whole and cut.
const std = @import("std");
const core = @import("core");
const cuda = @import("cuda");
const load = @import("cuda_fitq_load.zig");
const exl3 = @import("cuda_exl3.zig");
const Mock = @import("cuda_exl3_test.zig").Mock;
const codes = core.fitq.v2.codes;
const testing = std.testing;

/// A folder of one record a projection, all sharing one set of input signs.
const Folder = struct {
    records: std.ArrayList(load.Record) = .empty,
    signs: []const u8 = &.{},

    pub fn record(f: *const Folder, name: []const u8) !*const load.Record {
        for (f.records.items) |*r| if (std.mem.eql(u8, r.name, name)) return r;
        return error.MissingTensor;
    }

    pub fn inputSigns(f: *Folder, _: *const load.Record, k: usize) ![]const u8 {
        return f.signs[0 .. k / 8];
    }

    /// K x N random tiles of `code` (null: plain8's rows), positive scales and output signs, as FITQ names them.
    fn add(f: *Folder, m: *Mock, name: []const u8, code: ?codes.Code, k: usize, n: usize) !void {
        const a = m.arena.allocator();
        var random: std.Random.DefaultPrng = .init(k * 31 + n);
        const words = if (code) |c| c.spec().W else 64;
        const bytes = try a.alloc(u8, k / 16 * (n / 16) * @as(usize, words) * 4);
        random.random().bytes(bytes);
        var buf: [192]u8 = undefined;
        const full = try a.dupe(u8, try std.fmt.bufPrint(&buf, "{s}{s}", .{ name, if (std.mem.indexOf(u8, name, ".experts.") == null) ".weight" else "" }));
        var nb: [208]u8 = undefined;
        if (code != null) {
            try m.add(try std.fmt.bufPrint(&nb, "{s}.streams", .{full}), .u32, &.{ k / 16, n / 16, words }, bytes);
            const signs = try a.alloc(u8, n / 8);
            random.random().bytes(signs);
            try m.add(try std.fmt.bufPrint(&nb, "{s}.out_signs", .{full}), .u32, &.{n / 32}, signs);
        } else try m.add(try std.fmt.bufPrint(&nb, "{s}.q", .{full}), .u8, &.{ n, k }, bytes);
        const rows = try a.alloc(f32, n);
        for (rows, 0..) |*v, i| v.* = 0.25 + @as(f32, @floatFromInt(i % 7));
        try m.add(try std.fmt.bufPrint(&nb, "{s}.s_row", .{full}), .f32, &.{n}, std.mem.sliceAsBytes(rows));
        var r: load.Record = .{ .name = full, .kind = if (code == null) .plain8 else .@"packed", .layer = 0, .role = "attn", .rank = 2, .shape = @splat(0) };
        r.code2 = code;
        r.rot_in = 128;
        r.rot_out = if (code == null) 1 else 128;
        r.sign_in = "L0.in.q";
        r.shape[0] = n;
        r.shape[1] = k;
        if (code) |c| r.unit = c.spec().unit64();
        try f.records.append(a, r);
    }
};

fn uploaded(m: *const Mock, at: u64) ![]const u8 {
    for (m.puts.items) |p| if (at >= p.ptr and at < p.ptr + @max(p.bytes.len, 1)) return p.bytes[at - p.ptr ..];
    return error.MissingUpload;
}

fn signsOf(m: *Mock) ![]const u8 {
    const bits = try m.arena.allocator().alloc(u8, 64);
    var random: std.Random.DefaultPrng = .init(7);
    random.random().bytes(bits);
    return bits;
}

/// Loaded tiles of `halves` back in FITQ's own word order.
fn stored(m: *const Mock, halves: u32, loaded: []const u8) ![]u8 {
    const out = try @constCast(m).arena.allocator().dupe(u8, loaded);
    if (halves == cuda.exl3.fitq + 16) return out; // plain8 has no pairs
    const words = cuda.exl3.tileWords(halves);
    var from: [64]u32 = undefined;
    for (&from, 0..) |*f, i| f.* = @intCast(i);
    var places: [64]u32 = undefined; // which stored word each loaded one is
    cuda.exl3.fitq2_tiles.pairWords(halves, places[0..words], from[0..words]);
    for (0..out.len / 4) |i| out[4 * (i / words * words + places[i % words]) ..][0..4].* = loaded[4 * i ..][0..4].*;
    return out;
}

/// The uploaded weight's value for input `ki` and output `ni` of the cut, rotated as the kernels sum it.
fn value(m: *const Mock, w: cuda.exl3.Weight, code: ?codes.Code, ki: usize, ni: usize) !f32 {
    const words = cuda.exl3.tileWords(w.halves);
    const at = (ki / 16 * w.stride_k + ni / 128 * w.stride_nb + ni / 16 % 8 * words) * 4;
    const tile = try stored(m, w.halves, (try uploaded(m, w.trellis))[at..][0 .. words * 4]);
    const place = ni % 16 * 16 + ki % 16;
    const scale: f32 = @bitCast(std.mem.readInt(u32, (try uploaded(m, w.svh))[4 * ni ..][0..4], .little));
    if (code) |c| {
        var q: [256]u8 = undefined;
        codes.decodeTile(c, tile, &q);
        return (@as(f32, @floatFromInt(q[place])) - c.spec().centre32()) * cuda.exl3.fitq2_tiles.unit(w.halves).? * @abs(scale);
    }
    return (@as(f32, @floatFromInt(tile[place])) - 128) * scale;
}

test "GLM FITQ: a rank's cut of every dense width holds the stored weights, scales and signs of its inputs and outputs" {
    var m: Mock = .init(testing.allocator);
    defer m.deinit();
    var f: Folder = .{ .signs = try signsOf(&m) };
    const k = 384;
    const n = 512;
    for ([_]?codes.Code{ .fq4, .fq6, null }, [_]u32{ 72, 76, 80 }) |code, halves| {
        f.records.clearRetainingCapacity();
        try f.add(&m, "p", code, k, n);
        const streams = m.tensors.get(if (code == null) "p.weight.q" else "p.weight.streams").?.bytes;
        const rows = m.tensors.get("p.weight.s_row").?.bytes;
        const ref = try testing.allocator.alloc(f32, n * k);
        defer testing.allocator.free(ref);
        codes.decodeMatrixRotated(code, streams, rows, n, k, if (code) |c| c.spec().unit32() else 1, ref);
        for ([_][2]load.Span{ .{ .{ .lo = 0, .hi = k }, .{ .lo = 0, .hi = n } }, .{ .{ .lo = 128, .hi = 256 }, .{ .lo = 256, .hi = 512 } } }) |c| {
            const w = try load.cut(&m, &f, "p", .{}, k, n, c[0], c[1]);
            try testing.expectEqual(halves, w.halves);
            for (0..w.k) |ki| {
                const s: f16 = @bitCast(std.mem.readInt(u16, (try uploaded(&m, w.suh))[2 * ki ..][0..2], .little));
                try testing.expectEqual(@as(f16, if (codes.signBit(f.signs, c[0].lo + ki) == 1) -1 else 1), s);
            }
            for (0..w.n) |ni| {
                for ([_]usize{ 0, 5, 17, 100, w.k - 1 }) |ki| {
                    const want = ref[(c[1].lo + ni) * k + c[0].lo + ki];
                    try testing.expectEqual(@as(u32, @bitCast(@abs(want))), @as(u32, @bitCast(@abs(try value(&m, w, code, ki, ni)))));
                }
                const scale: f32 = @bitCast(std.mem.readInt(u32, (try uploaded(&m, w.svh))[4 * ni ..][0..4], .little));
                const minus = code != null and codes.signBit(m.tensors.get("p.weight.out_signs").?.bytes, c[1].lo + ni) == 1;
                try testing.expectEqual(minus, scale < 0);
            }
        }
    }
}

test "GLM FITQ: another code, another rotation, a wrong shape or a cut inside a block is refused before any upload" {
    var m: Mock = .init(testing.allocator);
    defer m.deinit();
    var f: Folder = .{ .signs = try signsOf(&m) };
    const all: load.Span = .{ .lo = 0, .hi = 128 };
    try f.add(&m, "p", .fq3, 128, 128);
    try testing.expectError(error.UnsupportedExl3Width, load.cut(&m, &f, "p", .{}, 128, 128, all, all));
    f.records.clearRetainingCapacity();
    try f.add(&m, "p", .fq4, 128, 128);
    try testing.expectError(error.Exl3Shape, load.cut(&m, &f, "p", .{}, 128, 128, all, .{ .lo = 0, .hi = 64 }));
    try testing.expectError(error.Exl3Shape, load.cut(&m, &f, "p", .{}, 256, 128, all, all));
    f.records.items[0].unit = 0.25;
    try testing.expectError(error.UnsupportedFitqUnit, load.cut(&m, &f, "p", .{}, 128, 128, all, all));
    f.records.items[0].unit = codes.Code.fq4.spec().unit64();
    f.records.items[0].rot_in = 512;
    try testing.expectError(error.UnsupportedFitqRotation, load.cut(&m, &f, "p", .{}, 128, 128, all, all));
    try testing.expectEqual(@as(usize, 0), m.puts.items.len);
    f.records.clearRetainingCapacity();
    try f.add(&m, "p", .fq2, 128, 128); // the experts' width: no dense kernel has it
    try testing.expectError(error.UnsupportedExl3Width, load.cut(&m, &f, "p", .{}, 128, 128, all, all));
}

test "GLM FITQ: a routed expert no grouped kernel reads is refused from its record, in a layer that loads" {
    var m: Mock = .init(testing.allocator);
    defer m.deinit();
    var f: Folder = .{ .signs = try signsOf(&m) };
    for ([_]?codes.Code{ .fq4, .fq6, null }) |code| try f.add(&m, "m.layers.5.mlp.down_proj", code, 128, 128);
    for ([_]codes.Code{ .fq2, .fq2p5, .fq4 }) |code| try f.add(&m, "m.layers.5.mlp.experts.0.down", code, 128, 128);
    try load.expertCodes(f.records.items, "m.", 6, null);
    for ([_]?codes.Code{ .fq3, .fq6, null }) |code| {
        try f.add(&m, "m.layers.5.mlp.experts.1.down", code, 128, 128);
        try testing.expectError(error.UnsupportedExl3Width, load.expertCodes(f.records.items, "m.", 6, null));
        try testing.expectError(error.UnsupportedExl3Width, load.expertCodes(f.records.items, "m.", 2, 5)); // the MTP layer
        try load.expertCodes(f.records.items, "m.", 5, null); // not loaded
        try load.expertCodes(f.records.items, "m.", 2, 6);
        try load.expertCodes(f.records.items, "other.", 6, 5);
        _ = f.records.pop();
    }
}

test "GLM FITQ: a layer's experts upload each one's own columns and rows, one table a projection, and one shared rotation" {
    var m: Mock = .init(testing.allocator);
    defer m.deinit();
    var f: Folder = .{ .signs = try signsOf(&m) };
    const d = 256;
    const i = 384;
    const cuts = [_]load.Span{ .{ .lo = 128, .hi = 256 }, .{ .lo = 128, .hi = 384 }, .{ .lo = 0, .hi = 128 } }; // 1, 2 and 1 blocks
    for (0..3) |e| {
        var buf: [96]u8 = undefined;
        try f.add(&m, try std.fmt.bufPrint(&buf, "layers.5.mlp.experts.{d}.gate_up", .{e}), .fq2, d, 2 * i);
        try f.add(&m, try std.fmt.bufPrint(&buf, "layers.5.mlp.experts.{d}.down", .{e}), .fq2p5, i, d);
    }
    const x = try load.experts(&m, &f, 5, d, i, &cuts);
    try testing.expect(x.shx and x.uniform_gu == 68 and x.uniform_d == 69 and x.k2_up != x.k2 and x.k2_down != x.k2);
    var buf: [96]u8 = undefined;
    const most = 256; // the widest cut: the scales' and signs' rows
    const l = exl3.layer(x, cuts.len, d, most, 0);
    try testing.expect(cuda.exl3_experts.prompt.eligible(l)); // its own checked tables came with it
    try testing.expectEqual(try cuda.exl3_experts.prompt.bytes(l, 64, exl3.top_k + 1), exl3.scratchFor(64, d, most, true, x)[0]);
    for (cuts, 0..) |c, e| {
        inline for (.{ x.k2, x.k2_up, x.k2_down }, .{ 68, 68, 69 }) |table, code| { // the width, and the blocks held
            const entry = std.mem.readInt(i32, (try uploaded(&m, table))[4 * e ..][0..4], .little);
            try testing.expectEqual(@as(i32, @intCast(code + 256 * (c.len() / 128))), entry);
        }
        const down = m.tensors.get(try std.fmt.bufPrint(&buf, "layers.5.mlp.experts.{d}.down.streams", .{e})).?.bytes;
        const bytes = c.len() / 16 * (d / 16) * 80; // its rows of 20-word tiles
        const at = std.mem.readInt(u64, (try uploaded(&m, x.dt))[8 * e ..][0..8], .little);
        try testing.expectEqualSlices(u8, down[c.lo / 16 * (d / 16) * 80 ..][0..bytes], try stored(&m, 69, (try uploaded(&m, at))[0..bytes]));
        for (0..c.len()) |k| { // down's input signs, an expert every `most`
            const s: f16 = @bitCast(std.mem.readInt(u16, (try uploaded(&m, x.suh_d))[2 * (e * most + k) ..][0..2], .little));
            try testing.expectEqual(@as(f16, if (codes.signBit(f.signs, c.lo + k) == 1) -1 else 1), s);
        }
        // up's outputs follow gate's in the one record
        const both = m.tensors.get(try std.fmt.bufPrint(&buf, "layers.5.mlp.experts.{d}.gate_up.streams", .{e})).?.bytes;
        const rows = m.tensors.get(try std.fmt.bufPrint(&buf, "layers.5.mlp.experts.{d}.gate_up.s_row", .{e})).?.bytes;
        const tile = 64;
        const row = c.len() / 16 * tile;
        inline for (.{ x.gt, x.ut }, .{ x.svh_g, x.svh_u }, .{ 0, i }) |table, scales, from| {
            const first = std.mem.readInt(u64, (try uploaded(&m, table))[8 * e ..][0..8], .little);
            for ([_]usize{ 0, d / 16 - 1 }) |kt| // its rows of tiles are as long as its own cut
                try testing.expectEqualSlices(u8, both[(kt * (2 * i / 16) + (from + c.lo) / 16) * tile ..][0..row], try stored(&m, 68, (try uploaded(&m, first))[kt * row ..][0..row]));
            for ([_]usize{ 0, c.len() - 1 }) |k| {
                const scale: f32 = @bitCast(std.mem.readInt(u32, (try uploaded(&m, scales))[4 * (e * most + k) ..][0..4], .little));
                const kept: f32 = @bitCast(std.mem.readInt(u32, rows[4 * (from + c.lo + k) ..][0..4], .little));
                try testing.expectEqual(kept, @abs(scale));
            }
        }
    }
    // an expert at another width leaves the layer without a kernel
    f.records.items[2].code2 = .fq4;
    f.records.items[2].unit = codes.Code.fq4.spec().unit64();
    try testing.expectError(error.BadTrellis, load.experts(&m, &f, 5, d, i, &cuts));
}
