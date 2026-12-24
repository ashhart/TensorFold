//! An EXL3 pack's admission on the host: each group's shape, width and codebook as placed, and the refusals.
const std = @import("std");
const mtl = @import("metal");
const host = @import("dsv41");
const weights = @import("weights.zig");
const x3w = @import("weights_exl3.zig");
const fx = @import("exl3_fixture.zig");

const testing = std.testing;
const Config = host.config.Config;
const Ids = host.config.Ids;

/// The tiny geometry (all linears multiples of 128); layer 1 a ratio-2 KV and index source.
fn config() Config {
    return .{
        .format = .exl3,
        .vocab = 256,
        .hidden = 256,
        .layers = 2,
        .heads = 4,
        .q_lora = 128,
        .o_lora = 128,
        .o_groups = 2,
        .experts = 16,
        .expert_width = 256,
        .compress_ratios = Ids.of(&.{ 0, 2 }),
        .kv_sources = Ids.of(&.{1}),
        .index_sources = Ids.of(&.{1}),
        .candidate_source = 1,
        .engram_layers = Ids.of(&.{}),
        .engram_rows = host.config.List(u64, 8).of(&.{}),
        .mtp_layers = 0,
        .dspark_targets = Ids.of(&.{}),
    };
}

/// A pack folder of `ts` (its image's last `cut` bytes dropped), opened.
const Folder = struct {
    tmp: testing.TmpDir,
    pack: host.pack.Pack,

    fn open(a: std.mem.Allocator, ts: []const fx.Tensor, cut: usize, poke: ?[]const u8) !Folder {
        const img = try fx.image(a, ts, 5);
        defer a.free(img);
        // a planted fault: the named marker's value changed
        if (poke) |name| {
            const head: usize = @intCast(std.mem.readInt(u64, img[0..8], .little));
            var at = 8 + head;
            for (ts) |t| {
                var n = host.pack.DType.parse(t.spec.dtype).?.size();
                for (t.spec.shape) |d| n *= d;
                if (std.mem.eql(u8, t.spec.name, name)) img[at] ^= 1;
                at += n;
            }
        }
        var f: Folder = .{ .tmp = testing.tmpDir(.{}), .pack = undefined };
        errdefer f.tmp.cleanup();
        try f.tmp.dir.writeFile(testing.io, .{ .sub_path = "model.safetensors", .data = img[0 .. img.len - cut] });
        const dir = try f.tmp.dir.realPathFileAlloc(testing.io, ".", a);
        defer a.free(dir);
        f.pack = try host.pack.Pack.open(a, testing.io, dir);
        return f;
    }

    fn close(f: *Folder) void {
        f.pack.deinit();
        f.tmp.cleanup();
    }
};

/// One group's tensors, as `fx.tensors` writes them.
fn one(a: std.mem.Allocator, g: fx.Group) !std.ArrayList(fx.Tensor) {
    var ts: std.ArrayList(fx.Tensor) = .empty;
    try fx.tensors(a, g, &ts);
    return ts;
}

test "an EXL3 layer's groups place at the config's shapes, widths and codebooks, markers checked after the fill" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const c = config();
    var gs: std.ArrayList(fx.Group) = .empty;
    var turn: usize = 0;
    var bb: [32]u8 = undefined;
    const block = try host.names.blockPrefix(&c, 1, &bb);
    try fx.groups(a, &c, block, 1, &gs, &turn);
    var ts: std.ArrayList(fx.Tensor) = .empty;
    for (gs.items) |g| try fx.tensors(a, g, &ts);
    var f = try Folder.open(a, ts.items, 0, null);
    defer f.close();
    var l: weights.Loader = .{ .a = a, .pack = &f.pack };
    const p = try x3w.place(&l, a, block, &c, 1);
    try testing.expectEqual(@as(usize, c.experts), p.experts.len);
    // every group a layer holds, re-read by name against the width and codebook it was written with
    for (gs.items) |g| {
        const got = try x3w.group(&l, g.name, @intCast(g.k), @intCast(g.n));
        try testing.expectEqual(g.halves, got.halves);
        try testing.expectEqual(g.book, got.book);
    }
    try testing.expectEqual(@as(?x3w.Placed, null), p.dense.engram_wkv);
    try testing.expect(p.dense.comp_wgate != null and p.dense.ix_wq_b != null and p.dense.wo_a[c.o_groups] == null);
    const bytes = try a.alloc(u8, l.size);
    try l.fill(testing.io, bytes);
    try x3w.checkMarkers(p, bytes);
    // the table says it has no mul1 only when every gate, up and down of every expert has none
    for (p.experts) |*e| for (e) |*g| {
        g.book = .mcg;
    };
    try testing.expect(x3w.noMul1(p));
    for (0..3) |v| {
        p.experts[p.experts.len - 1][v].book = .mul1;
        try testing.expect(!x3w.noMul1(p));
        p.experts[p.experts.len - 1][v].book = .inst3;
        try testing.expect(x3w.noMul1(p));
    }
    // and it is halves-5 mcg only when every gate, up and down of every expert is
    for (p.experts) |*e| for (e) |*g| {
        g.book = .mcg;
        g.halves = 5;
    };
    var full: [3]x3w.Descriptor = @splat(std.mem.zeroes(x3w.Descriptor));
    try testing.expect(x3w.allH5Mcg(p, &full));
    for (0..3) |v| {
        const g = &p.experts[p.experts.len - 1][v];
        g.halves = 6;
        try testing.expect(!x3w.allH5Mcg(p, &full));
        g.halves = 5;
        g.book = .mul1;
        try testing.expect(!x3w.allH5Mcg(p, &full));
        g.book = .mcg;
        try testing.expect(x3w.allH5Mcg(p, &full));
        // nor a table with an expert narrower than the layer: the one-width kernels take full-width experts alone
        full[v].reserved = 16;
        try testing.expect(!x3w.allH5Mcg(p, &full));
        full[v].reserved = 0;
    }
}

test "an EXL3 group is the trellis where the pack also keeps a dense sibling" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const g: fx.Group = .{ .name = "layers.0.attn.wq_a", .k = 256, .n = 128, .halves = 5, .book = .mul1 };
    var ts = try one(a, g);
    // a dense sibling of the same K x N, which the storage reader would take: the lane must still take the trellis
    try ts.append(a, .{ .spec = .{ .name = "layers.0.attn.wq_a.weight", .dtype = "BF16", .shape = &.{ 128, 256 } }, .fill = .words, .k = 256 });
    var f = try Folder.open(a, ts.items, 0, null);
    defer f.close();
    var l: weights.Loader = .{ .a = a, .pack = &f.pack };
    const stored = try host.projection.read(&f.pack, g.name);
    try testing.expect(stored == .dense);
    try testing.expectEqual(@as(usize, 256), stored.dense.k);
    try testing.expectEqual(@as(usize, 128), stored.dense.n);
    const got = try x3w.group(&l, g.name, 256, 128);
    try testing.expectEqual(g.halves, got.halves);
    try testing.expectEqual(g.book, got.book);
    try testing.expectEqual(@as(u32, 256), got.k);
    try testing.expectEqual(@as(u32, 128), got.n);
}

test "EXL3 admission refusals: wrong format either way, shape, width, marker, truncated shard" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const g: fx.Group = .{ .name = "layers.0.attn.wq_a", .k = 256, .n = 128, .halves = 5, .book = .mul1 };
    {
        // the release's FP8 tensors where an EXL3 pack's trellis is wanted
        var ts: std.ArrayList(fx.Tensor) = .empty;
        try ts.append(a, .{ .spec = .{ .name = "layers.0.attn.wq_a.weight", .dtype = "F8_E4M3", .shape = &.{ 128, 256 } }, .fill = .words, .k = 256 });
        try ts.append(a, .{ .spec = .{ .name = "layers.0.attn.wq_a.scale", .dtype = "F8_E8M0", .shape = &.{ 4, 8 } }, .fill = .words, .k = 256 });
        var f = try Folder.open(a, ts.items, 0, null);
        defer f.close();
        var l: weights.Loader = .{ .a = a, .pack = &f.pack };
        try testing.expectError(error.UnsupportedProjection, x3w.group(&l, g.name, 256, 128));
    }
    {
        // an EXL3 pack read as the release's: its trellis is not the FP8 projection asked for
        const ts = try one(a, g);
        var f = try Folder.open(a, ts.items, 0, null);
        defer f.close();
        var l: weights.Loader = .{ .a = a, .pack = &f.pack };
        try testing.expectError(error.UnsupportedProjection, l.fp8("layers.0", "attn.wq_a", 256, 128));
        // the group at another K x N than the config's
        try testing.expectError(error.BadProjectionShape, x3w.group(&l, g.name, 128, 256));
    }
    // widths the kernels do not decode: 4.5 bits, and 2.5 bits on 3INST (an unmarked group)
    for ([_]struct { u16, fx.Book, anyerror }{ .{ 9, .mul1, error.UnsupportedExl3Width }, .{ 5, .inst3, error.BadMarker } }) |w| {
        var gw = g;
        gw.halves = w[0];
        gw.book = w[1];
        const ts = try one(a, gw);
        var f = try Folder.open(a, ts.items, 0, null);
        defer f.close();
        var l: weights.Loader = .{ .a = a, .pack = &f.pack };
        try testing.expectError(w[2], x3w.group(&l, g.name, 256, 128));
    }
    {
        // a valid optional bias: refused by name, never silently dropped
        var ts = try one(a, g);
        try ts.append(a, .{ .spec = .{ .name = "layers.0.attn.wq_a.bias", .dtype = "F16", .shape = &.{128} }, .fill = .words, .k = 256 });
        var f = try Folder.open(a, ts.items, 0, null);
        defer f.close();
        var l: weights.Loader = .{ .a = a, .pack = &f.pack };
        try testing.expectError(error.UnsupportedBias, x3w.group(&l, g.name, 256, 128));
    }
    {
        var ts = try one(a, g);
        ts.items[0].spec.shape = &.{ 16, 8, 20 };
        var f = try Folder.open(a, ts.items, 0, null);
        defer f.close();
        var l: weights.Loader = .{ .a = a, .pack = &f.pack };
        try testing.expectError(error.BadTrellis, x3w.group(&l, g.name, 256, 128));
    }
    {
        // a marker whose value is not its codebook's
        const ts = try one(a, g);
        var f = try Folder.open(a, ts.items, 0, "layers.0.attn.wq_a.mul1");
        defer f.close();
        var l: weights.Loader = .{ .a = a, .pack = &f.pack };
        const p = try x3w.group(&l, g.name, 256, 128);
        const bytes = try a.alloc(u8, l.size);
        try l.fill(testing.io, bytes);
        try testing.expectError(error.BadMarker, x3w.checkMarker(p, bytes));
    }
    {
        // a shard cut short: its header promises bytes the file does not hold, refused when the pack opens
        const ts = try one(a, g);
        try testing.expectError(error.BadSafetensors, Folder.open(a, ts.items, 100, null));
    }
}

fn openF32Words(a: std.mem.Allocator, tmp: *testing.TmpDir, words: []const u32) !host.pack.Pack {
    const data_len = words.len * 4;
    const head = try std.fmt.allocPrint(a, "{{\"t\":{{\"dtype\":\"F32\",\"shape\":[{d}],\"data_offsets\":[0,{d}]}}}}", .{ words.len, data_len });
    const img = try a.alloc(u8, 8 + head.len + data_len);
    std.mem.writeInt(u64, img[0..8], head.len, .little);
    @memcpy(img[8..][0..head.len], head);
    for (words, 0..) |w, i| std.mem.writeInt(u32, img[8 + head.len + 4 * i ..][0..4], w, .little);
    try tmp.dir.writeFile(testing.io, .{ .sub_path = "model.safetensors", .data = img });
    const dir = try tmp.dir.realPathFileAlloc(testing.io, ".", a);
    return host.pack.Pack.open(a, testing.io, dir);
}

test "bf16_exact loader preserves F32 NaN payload high bits and refuses inexact low bits" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const words = [_]u32{ 0x7fc10000, 0x7fc00000, 0xffc10000, 0x80000000, 0x3f800000 };
    const want = [_]u16{ 0x7fc1, 0x7fc0, 0xffc1, 0x8000, 0x3f80 };
    var tmp_exact = testing.tmpDir(.{});
    defer tmp_exact.cleanup();
    var p_exact = try openF32Words(a, &tmp_exact, &words);
    defer p_exact.deinit();
    var l_exact: weights.Loader = .{ .a = a, .pack = &p_exact };
    const place_exact = try l_exact.add(try p_exact.need("t"), .bf16_exact, 8);
    const out = try a.alloc(u8, l_exact.size);
    try l_exact.fill(testing.io, out);
    for (want, 0..) |expected, i| {
        const got = std.mem.readInt(u16, out[place_exact.off + 2 * i ..][0..2], .little);
        try testing.expectEqual(expected, got);
    }

    var tmp_bad = testing.tmpDir(.{});
    defer tmp_bad.cleanup();
    var p_bad = try openF32Words(a, &tmp_bad, &.{0x7fc10001});
    defer p_bad.deinit();
    var l_bad: weights.Loader = .{ .a = a, .pack = &p_bad };
    _ = try l_bad.add(try p_bad.need("t"), .bf16_exact, 8);
    const out_bad = try a.alloc(u8, l_bad.size);
    try testing.expectError(error.InexactNative, l_bad.fill(testing.io, out_bad));
}

test "backing buffer limit reserves arena slot: seven shards fit, eighth is refused" {
    var l: weights.Loader = .{ .a = testing.allocator, .pack = undefined };
    const arena_buf: mtl.Buffer = .{ .id = @ptrFromInt(0x1000) };
    var shards: [weights.max_backing]mtl.Buffer = undefined;
    for (&shards, 0..) |*s, i| s.* = .{ .id = @ptrFromInt(0x1010 + i * 0x10) };
    for (shards[0..weights.max_shard_backing]) |s| try l.note(s);
    try l.note(shards[2]);
    try testing.expectEqual(@as(u8, weights.max_shard_backing), l.nback);
    try testing.expectError(error.TooManyBackingBuffers, l.note(shards[weights.max_shard_backing]));
    var w: weights.Layer = undefined;
    w.setBacking(arena_buf, &l);
    const backing = w.backing();
    try testing.expectEqual(@as(usize, weights.max_backing), backing.len);
    try testing.expectEqual(arena_buf.id, backing[0].id);
    for (shards[0..weights.max_shard_backing], 0..) |s, i| {
        try testing.expectEqual(s.id, backing[i + 1].id);
    }
}

fn denseConfig() Config {
    var c = config();
    c.head_dim = 128;
    c.index_dim = 128;
    c.engram_layers = Ids.of(&.{1});
    c.engram_rows = host.config.List(u64, 8).of(&.{0});
    c.engram_max_ngram = 2;
    c.engram_heads = 1;
    c.engram_head_dim = 8;
    return c;
}

fn halfTensor(a: std.mem.Allocator, name: []const u8, dtype: []const u8, k: usize, n: usize) !fx.Tensor {
    return .{
        .spec = .{ .name = try a.dupe(u8, name), .dtype = dtype, .shape = try a.dupe(usize, &.{ n, k }) },
        .fill = if (std.mem.eql(u8, dtype, "F16")) .su else .words,
        .k = k,
    };
}

fn denseHalves(a: std.mem.Allocator, c: *const Config) ![]fx.Tensor {
    const out = try a.alloc(fx.Tensor, 4);
    out[0] = try halfTensor(a, "layers.1.attn.compressor.wkv.weight", "F16", c.hidden, c.head_dim);
    out[1] = try halfTensor(a, "layers.1.attn.compressor.wgate.weight", "BF16", c.hidden, c.head_dim);
    out[2] = try halfTensor(a, "layers.1.attn.indexer.wk.weight", "F16", c.head_dim, c.index_dim);
    out[3] = try halfTensor(a, "layers.1.engram.wkv.weight", "BF16", c.hashCols() * c.engram_head_dim, (c.hc_mult + 1) * c.hidden);
    return out;
}

fn mixedTensors(a: std.mem.Allocator, c: *const Config, block: []const u8, skip: []const []const u8, extra: []const fx.Tensor) ![]fx.Tensor {
    var gs: std.ArrayList(fx.Group) = .empty;
    var turn: usize = 0;
    try fx.groups(a, c, block, 1, &gs, &turn);
    var ts: std.ArrayList(fx.Tensor) = .empty;
    for (gs.items) |g| {
        var dropped = false;
        for (skip) |suf| {
            if (std.mem.endsWith(u8, g.name, suf)) {
                dropped = true;
                break;
            }
        }
        if (!dropped) try fx.tensors(a, g, &ts);
    }
    try ts.appendSlice(a, extra);
    return ts.items;
}

fn expectHalfBytes(a: std.mem.Allocator, pack: *const host.pack.Pack, name: []const u8, place: weights.Place, bytes: []const u8, convert: bool) !void {
    const info = try pack.need(name);
    const raw = try a.alloc(u8, @intCast(info.nbytes));
    try pack.read(testing.io, info, .{ .offset = 0, .len = info.nbytes }, raw);
    const got = bytes[place.off..][0..raw.len];
    if (!convert) {
        try testing.expectEqualSlices(u8, raw, got);
        return;
    }
    for (0..raw.len / 2) |i| {
        const h: f16 = @bitCast(std.mem.readInt(u16, raw[2 * i ..][0..2], .little));
        const stored: f32 = @floatCast(h);
        const loaded: f32 = @bitCast(@as(u32, std.mem.readInt(u16, got[2 * i ..][0..2], .little)) << 16);
        try testing.expectEqual(@as(u32, @bitCast(stored)), @as(u32, @bitCast(loaded)));
    }
}

test "dense f16/bf16 optional projections fill beside trellis cores and populate half places" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const c = denseConfig();
    var bb: [32]u8 = undefined;
    const block = try host.names.blockPrefix(&c, 1, &bb);
    const skip = [_][]const u8{ ".attn.compressor.wkv", ".attn.compressor.wgate", ".attn.indexer.wk", ".engram.wkv" };
    const extra = try denseHalves(a, &c);
    const ts = try mixedTensors(a, &c, block, &skip, extra);
    var f = try Folder.open(a, ts, 0, null);
    defer f.close();
    var l: weights.Loader = .{ .a = a, .pack = &f.pack };
    const p = try x3w.place(&l, a, block, &c, 1);
    try testing.expect(p.dense.comp_wkv == null and p.dense.comp_wgate == null and p.dense.ix_wk == null and p.dense.engram_wkv == null);
    try testing.expect(p.half.comp_wkv != null and p.half.comp_wgate != null and p.half.ix_wk != null and p.half.engram_wkv != null);
    const bytes = try a.alloc(u8, l.size);
    try l.fill(testing.io, bytes);
    try expectHalfBytes(a, &f.pack, "layers.1.attn.compressor.wkv.weight", p.half.comp_wkv.?, bytes, true);
    try expectHalfBytes(a, &f.pack, "layers.1.attn.compressor.wgate.weight", p.half.comp_wgate.?, bytes, false);
    try expectHalfBytes(a, &f.pack, "layers.1.attn.indexer.wk.weight", p.half.ix_wk.?, bytes, true);
    try expectHalfBytes(a, &f.pack, "layers.1.engram.wkv.weight", p.half.engram_wkv.?, bytes, false);
}

test "dense half refusals: bad optional shape or dtype, and missing core trellis" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const c = denseConfig();
    var bb: [32]u8 = undefined;
    const block = try host.names.blockPrefix(&c, 1, &bb);
    const skip = [_][]const u8{ ".attn.compressor.wkv", ".attn.compressor.wgate", ".attn.indexer.wk", ".engram.wkv" };
    {
        const extra = try denseHalves(a, &c);
        extra[0].spec.shape = try a.dupe(usize, &.{ c.head_dim, c.hidden + 16 });
        const ts = try mixedTensors(a, &c, block, &skip, extra);
        var f = try Folder.open(a, ts, 0, null);
        defer f.close();
        var l: weights.Loader = .{ .a = a, .pack = &f.pack };
        try testing.expectError(error.BadProjectionShape, x3w.place(&l, a, block, &c, 1));
    }
    {
        const extra = try denseHalves(a, &c);
        extra[1].spec.dtype = "F32";
        const ts = try mixedTensors(a, &c, block, &skip, extra);
        var f = try Folder.open(a, ts, 0, null);
        defer f.close();
        var l: weights.Loader = .{ .a = a, .pack = &f.pack };
        try testing.expectError(error.BadProjectionShape, x3w.place(&l, a, block, &c, 1));
    }
    {
        const skip_core = [_][]const u8{ ".attn.compressor.wkv", ".attn.compressor.wgate", ".attn.indexer.wk", ".engram.wkv", ".attn.wq_a" };
        const extra = try denseHalves(a, &c);
        const ts = try mixedTensors(a, &c, block, &skip_core, extra);
        var f = try Folder.open(a, ts, 0, null);
        defer f.close();
        var l: weights.Loader = .{ .a = a, .pack = &f.pack };
        try testing.expectError(error.MissingTensor, x3w.place(&l, a, block, &c, 1));
    }
}

const optional_suffixes = [_][]const u8{
    ".attn.compressor.wkv", ".attn.compressor.wgate", ".attn.indexer.wk", ".engram.wkv",
};

fn expectDenseMetadataRefusal(fields: []const []const u8) !void {
    for (optional_suffixes, 0..) |suffix, target| for ([_][]const u8{ "BF16", "F16" }) |dtype| {
        var arena = std.heap.ArenaAllocator.init(testing.allocator);
        defer arena.deinit();
        const a = arena.allocator();
        const c = denseConfig();
        const extra = try denseHalves(a, &c);
        extra[target].spec.dtype = dtype;
        var ts: std.ArrayList(fx.Tensor) = .empty;
        try ts.appendSlice(a, try mixedTensors(a, &c, "layers.1", &optional_suffixes, extra));
        for (fields) |field| {
            const input = std.mem.startsWith(u8, field, "su");
            const signs = std.mem.eql(u8, field, "su") or std.mem.eql(u8, field, "sv");
            const dim = extra[target].spec.shape[if (input) 1 else 0];
            try ts.append(a, .{ .spec = .{
                .name = try std.fmt.allocPrint(a, "layers.1{s}.{s}", .{ suffix, field }),
                .dtype = if (signs) "I16" else "F16",
                .shape = try a.dupe(usize, &.{if (signs) dim / 16 else dim}),
            }, .fill = .su, .k = c.hidden });
        }
        var f = try Folder.open(a, ts.items, 0, null);
        defer f.close();
        var l: weights.Loader = .{ .a = a, .pack = &f.pack };
        const expected = if (std.mem.eql(u8, fields[0], "bias")) error.UnsupportedBias else error.UnsupportedDenseProjection;
        try testing.expectError(expected, x3w.place(&l, a, "layers.1", &c, 1));
    };
}

test "dense half refusals: rotation pairs, partial and mixed scales on every optional" {
    const metadata = [_][]const []const u8{
        &.{ "suh", "svh" }, &.{ "su", "sv" },  &.{"suh"},                      &.{"svh"}, &.{"su"}, &.{"sv"},
        &.{ "suh", "sv" },  &.{ "su", "svh" }, &.{ "suh", "svh", "su", "sv" },
    };
    for (metadata) |fields| try expectDenseMetadataRefusal(fields);
}

test "dense half refusals: nonzero bias on every optional" {
    try expectDenseMetadataRefusal(&.{"bias"});
}

test "dense half optional trellises take precedence over inexact dense siblings and refuse broken trellises" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var c = denseConfig();
    c.engram_head_dim = 128;
    const extra = try denseHalves(a, &c);
    const ts = try mixedTensors(a, &c, "layers.1", &.{}, extra);
    var f = try Folder.open(a, ts, 0, extra[0].spec.name);
    defer f.close();
    var l: weights.Loader = .{ .a = a, .pack = &f.pack };
    const p = try x3w.place(&l, a, "layers.1", &c, 1);
    try testing.expect(p.dense.comp_wkv != null and p.dense.comp_wgate != null);
    try testing.expect(p.dense.ix_wk != null and p.dense.engram_wkv != null);
    try testing.expectEqualDeep(x3w.DenseHalfPlaces{}, p.half);
    try l.fill(testing.io, try a.alloc(u8, l.size));
    for (ts) |*tensor| if (std.mem.eql(u8, tensor.spec.name, "layers.1.attn.compressor.wkv.trellis")) {
        tensor.spec.dtype = "F16";
    };
    var bad = try Folder.open(a, ts, 0, null);
    defer bad.close();
    var bad_loader: weights.Loader = .{ .a = a, .pack = &bad.pack };
    try testing.expectError(error.BadTrellis, x3w.place(&bad_loader, a, "layers.1", &c, 1));
}

test "dense half F16 values preserve source bits exactly or refuse 0x3c01 by default" {
    const cases = [_]struct { source: u16, want: ?u16 }{
        .{ .source = 0x0000, .want = 0x0000 }, .{ .source = 0x8000, .want = 0x8000 },
        .{ .source = 0x3c00, .want = 0x3f80 }, .{ .source = 0xbc00, .want = 0xbf80 },
        .{ .source = 0x3c08, .want = 0x3f81 }, .{ .source = 0x0001, .want = 0x3380 },
        .{ .source = 0x7c00, .want = 0x7f80 }, .{ .source = 0xfc00, .want = 0xff80 },
        .{ .source = 0x3c01, .want = null },
    };
    for (cases) |case| {
        var arena = std.heap.ArenaAllocator.init(testing.allocator);
        defer arena.deinit();
        const a = arena.allocator();
        const image = try host.pack.image(a, &.{.{ .name = "layers.1.attn.compressor.wkv.weight", .dtype = "F16", .shape = &.{ 1, 1 } }});
        const at = 8 + @as(usize, @intCast(std.mem.readInt(u64, image[0..8], .little)));
        std.mem.writeInt(u16, image[at..][0..2], case.source, .little);
        var tmp = testing.tmpDir(.{});
        defer tmp.cleanup();
        try tmp.dir.writeFile(testing.io, .{ .sub_path = "model.safetensors", .data = image });
        const dir = try tmp.dir.realPathFileAlloc(testing.io, ".", a);
        var pack = try host.pack.Pack.open(a, testing.io, dir);
        defer pack.deinit();
        var l: weights.Loader = .{ .a = a, .pack = &pack };
        const p = try l.half("layers.1", "attn.compressor.wkv", 1, 1);
        const bytes = try a.alloc(u8, l.size);
        if (case.want) |want| {
            try l.fill(testing.io, bytes);
            try testing.expectEqual(want, std.mem.readInt(u16, bytes[p.off..][0..2], .little));
        } else try testing.expectError(error.InexactNative, l.fill(testing.io, bytes));
    }
}

test "dense half refuses inexact F16 at fill in every optional projection" {
    for (optional_suffixes, 0..) |_, target| {
        var arena = std.heap.ArenaAllocator.init(testing.allocator);
        defer arena.deinit();
        const a = arena.allocator();
        const c = denseConfig();
        const extra = try denseHalves(a, &c);
        extra[target].spec.dtype = "F16";
        extra[target].fill = .su;
        const ts = try mixedTensors(a, &c, "layers.1", &optional_suffixes, extra);
        var f = try Folder.open(a, ts, 0, extra[target].spec.name);
        defer f.close();
        var l: weights.Loader = .{ .a = a, .pack = &f.pack };
        _ = try x3w.place(&l, a, "layers.1", &c, 1);
        try testing.expectError(error.InexactNative, l.fill(testing.io, try a.alloc(u8, l.size)));
    }
}
