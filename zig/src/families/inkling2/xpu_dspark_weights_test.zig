//! The DSpark head's XPU weights without a device: a small mtp.safetensors over a host arena that keeps its uploads.
const std = @import("std");
const core = @import("core");
const bf = @import("bf16_round");
const dsp = @import("xpu_dspark.zig");
const proj = @import("xpu_proj.zig");
const W = @import("xpu_dspark_weights.zig");
const t = std.testing;

/// A device whose memory is the host's: an upload copies into the arena, an address is a real pointer.
const Dev = struct {
    pub const Context = u8;
    pub const Stream = u8;
    pub const Memory = struct { bytes: []u8 };

    pub fn alloc(_: *const Context, n: usize) !Memory {
        return .{ .bytes = try t.allocator.alloc(u8, n) };
    }

    pub fn addr(m: Memory) u64 {
        return @intFromPtr(m.bytes.ptr);
    }

    pub fn upload(_: *const Context, _: Stream, m: Memory, offset: usize, bytes: []const u8) !void {
        @memcpy(m.bytes[offset..][0..bytes.len], bytes);
    }

    pub fn free(_: *const Context, m: *Memory) void {
        t.allocator.free(m.bytes);
    }
};
const L = W.Weights(Dev);

const hidden = 256;
const inter = 256;
const rank = 256;
const vocab = 32;
const layers = 2;
const geometry: dsp.Geometry = .{ .hidden = hidden, .inter = inter, .layers = layers, .rank = rank, .window = 1024, .vocab = vocab, .unpadded_vocab = vocab, .local = .{ true, false } ++ @as([6]bool, @splat(false)), .tap_ids = .{ 5, 23, 41, 48 } ++ @as([12]u32, @splat(0)), .tap_count = 4 };

const Entry = struct { name: []const u8, dims: []const usize };

/// Every tensor of a head of these dims.
fn names(a: std.mem.Allocator, out: *std.ArrayList(Entry)) !void {
    const q = 3072;
    const k = 1024;
    for (0..layers) |i| {
        for ([_]struct { []const u8, []const usize }{
            .{ "input_layernorm.weight", &.{hidden} },
            .{ "post_attention_layernorm.weight", &.{hidden} },
            .{ "self_attn.q_norm.weight", &.{128} },
            .{ "self_attn.k_norm.weight", &.{128} },
            .{ "self_attn.k_norm_ctx.weight", &.{128} },
            .{ "dflare_norm.weight", &.{hidden} },
            .{ "self_attn.q_proj.weight", &.{ q, hidden } },
            .{ "self_attn.k_proj.weight", &.{ k, hidden } },
            .{ "self_attn.v_proj.weight", &.{ k, hidden } },
            .{ "self_attn.k_proj_ctx.weight", &.{ k, hidden } },
            .{ "self_attn.v_proj_ctx.weight", &.{ k, hidden } },
            .{ "self_attn.o_proj.weight", &.{ hidden, q } },
            .{ "mlp.gate_proj.weight", &.{ inter, hidden } },
            .{ "mlp.up_proj.weight", &.{ inter, hidden } },
            .{ "mlp.down_proj.weight", &.{ hidden, inter } },
        }) |e| try out.append(a, .{ .name = try std.fmt.allocPrint(a, "layers.{d}.{s}", .{ i, e[0] }), .dims = e[1] });
    }
    for ([_]Entry{
        .{ .name = "fuse_weight", .dims = &.{ 4, 4 } },
        .{ .name = "mask_embed", .dims = &.{hidden} },
        .{ .name = "norm.weight", .dims = &.{hidden} },
        .{ .name = "markov_head.dflare_norm.weight", .dims = &.{hidden} },
        .{ .name = "markov_head.markov_w1.weight", .dims = &.{ vocab, rank } },
        .{ .name = "markov_head.rnn_proj.weight", .dims = &.{ 3 * rank, 2 * hidden + 2 * rank } },
        .{ .name = "markov_head.rnn_proj.bias", .dims = &.{3 * rank} },
        .{ .name = "markov_head.hidden_out.weight", .dims = &.{ hidden, rank } },
        .{ .name = "markov_head.hidden_out.bias", .dims = &.{hidden} },
    }) |e| try out.append(a, e);
}

fn count(dims: []const usize) usize {
    var n: usize = 1;
    for (dims) |d| n *= d;
    return n;
}

/// A safetensors image of `entries` (all bf16), the tensor at index i holding the value `i + 1`; `skip` leaves one out.
fn image(a: std.mem.Allocator, entries: []const Entry, skip: ?usize) ![]u8 {
    var header: std.ArrayList(u8) = .empty;
    var data: std.ArrayList(u8) = .empty;
    try header.append(a, '{');
    var first = true;
    for (entries, 0..) |e, i| {
        if (skip == i) continue;
        const begin = data.items.len;
        const v = bf.bits(@floatFromInt(i + 1));
        for (0..count(e.dims)) |_| try data.appendSlice(a, std.mem.asBytes(&v));
        if (!first) try header.append(a, ',');
        first = false;
        try header.print(a, "\"{s}\":{{\"dtype\":\"BF16\",\"shape\":[", .{e.name});
        for (e.dims, 0..) |d, j| try header.print(a, "{s}{d}", .{ if (j == 0) "" else ",", d });
        try header.print(a, "],\"data_offsets\":[{d},{d}]}}", .{ begin, data.items.len });
    }
    try header.append(a, '}');
    while (header.items.len % 8 != 0) try header.append(a, ' ');
    var out: std.ArrayList(u8) = .empty;
    var len: [8]u8 = undefined;
    std.mem.writeInt(u64, &len, header.items.len, .little);
    try out.appendSlice(a, &len);
    try out.appendSlice(a, header.items);
    try out.appendSlice(a, data.items);
    return out.items;
}

fn open(a: std.mem.Allocator, tmp: *std.testing.TmpDir, entries: []const Entry, skip: ?usize) !core.Checkpoint {
    try tmp.dir.writeFile(t.io, .{ .sub_path = "mtp.safetensors", .data = try image(a, entries, skip) });
    var path: [96]u8 = undefined;
    var ck: core.Checkpoint = .{ .gpa = t.allocator, .io = t.io };
    errdefer ck.close();
    try ck.add(try std.fmt.bufPrint(&path, ".zig-cache/tmp/{s}", .{tmp.sub_path}), "mtp.safetensors");
    return ck;
}

fn bytesAt(addr: u64, n: usize) []const u8 {
    return @as([*]const u8, @ptrFromInt(addr))[0..n];
}

fn u16At(addr: u64, i: usize) u16 {
    return std.mem.readInt(u16, bytesAt(addr + 2 * i, 2)[0..2], .little);
}

fn idx(entries: []const Entry, name: []const u8) f32 {
    for (entries, 0..) |e, i| if (std.mem.eql(u8, e.name, name)) return @floatFromInt(i + 1);
    unreachable;
}

test "the mixing rows are softmax over the taps, rounded to bf16" {
    const raw: [16]u16 = @splat(0);
    for (W.alphas(&raw)) |a| try t.expectEqual(@as(f32, 0.25), a);
    var skew: [16]u16 = @splat(0);
    skew[1] = bf.bits(1);
    skew[6] = bf.bits(-2);
    const a = W.alphas(&skew);
    var sum: f32 = 0;
    for (a[0..4]) |x| {
        sum += x;
        try t.expectEqual(@as(u32, 0), @as(u32, @bitCast(x)) & 0xffff); // a bf16 value
    }
    try t.expect(@abs(sum - 1) < 0.01);
    try t.expect(a[1] > a[0] and a[6] < a[5]);
}

test "the head lands in one arena: joined rows in segment order, tile tables, the fold by vocabulary row" {
    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var all: std.ArrayList(Entry) = .empty;
    try names(a, &all);
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    var ck = try open(a, &tmp, all.items, null);
    defer ck.close();
    // the unembedding: row 2 is hidden 0 = 1, the others 0 (so fold[2][r] = hidden_out[0][r] = the tensor's value)
    const u = try a.alloc(u16, vocab * hidden);
    @memset(u, 0);
    u[2 * hidden] = bf.bits(1);
    const place: L.X.Place = .{ .ctx = &@as(u8, 0), .stream = 0 };
    var why: W.Why = .{};
    var loaded = try L.load(t.allocator, place, &ck, &why, geometry, u, 2);
    defer loaded.deinit();
    try t.expectEqual(@as(usize, 0), ck.unused());
    const h = loaded.head;
    const qkv = h.layers[1].qkv;
    try t.expectEqual(@as(u32, (3072 + 2 * 1024) / 16), qkv.n_tiles);
    try t.expectEqual(bf.bits(idx(all.items, "layers.1.self_attn.q_proj.weight")), u16At(qkv.w, 0));
    try t.expectEqual(bf.bits(idx(all.items, "layers.1.self_attn.k_proj.weight")), u16At(qkv.w, 3072 * hidden));
    try t.expectEqual(bf.bits(idx(all.items, "layers.1.self_attn.v_proj.weight")), u16At(qkv.w, 4096 * hidden + 5));
    const tiles: [*]const proj.Tile = @ptrFromInt(qkv.tiles);
    try t.expectEqual(proj.Tile{ .xi = 0, .oc = 0, .ld = 3072, .jl = 16 }, tiles[1]);
    try t.expectEqual(proj.Tile{ .xi = 0, .oc = 3072, .ld = 1024, .jl = 0 }, tiles[192]);
    try t.expectEqual(proj.Tile{ .xi = 0, .oc = 4096, .ld = 1024, .jl = 48 }, tiles[256 + 3]);
    const gu = h.layers[0].gu;
    try t.expectEqual(bf.bits(idx(all.items, "layers.0.mlp.up_proj.weight")), u16At(gu.w, inter * hidden));
    try t.expectEqual(@as(u32, 2 * inter / 16), gu.n_tiles);
    try t.expectEqual(@as(u32, 3 * rank / 16), h.rnn.n_tiles);
    // the fold: row 2 of the unembedding picks hidden_out's row 0, which holds its tensor's value in every column
    const hv = bf.bits(idx(all.items, "markov_head.hidden_out.weight"));
    for ([_]usize{ 0, 100, rank - 1 }) |r| try t.expectEqual(hv, u16At(h.fold_w, 2 * rank + r));
    try t.expectEqual(@as(u16, 0), u16At(h.fold_w, 3 * rank));
    try t.expectEqual(bf.bits(0), u16At(h.fold_b, 3));
    // the mixing rows: all taps equal, so a quarter each
    try t.expectEqual(@as(f32, 0.25), @as(*const f32, @ptrFromInt(h.alpha + 4 * 5)).*);
    for ([_]u64{ h.mask, h.fnorm, h.f_dflare, h.w1, h.rnn_b, h.fold_w, h.fold_b, h.layers[0].qn }) |p| try t.expectEqual(@as(u64, 0), p % 256);
    try t.expect(loaded.bytes >= 2 * vocab * rank * 2);
}

test "a missing or misshapen tensor is refused by name" {
    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var all: std.ArrayList(Entry) = .empty;
    try names(a, &all);
    const u = try a.alloc(u16, vocab * hidden);
    @memset(u, 0);
    const place: L.X.Place = .{ .ctx = &@as(u8, 0), .stream = 0 };
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    var gone: usize = 0;
    for (all.items, 0..) |e, i| if (std.mem.eql(u8, e.name, "norm.weight")) {
        gone = i;
    };
    var ck = try open(a, &tmp, all.items, gone);
    var why: W.Why = .{};
    try t.expectError(error.DSparkMissingTensor, L.load(t.allocator, place, &ck, &why, geometry, u, 1));
    try t.expectEqualStrings("norm.weight", why.text());
    ck.close();
    const wrong = try a.dupe(Entry, all.items);
    for (wrong) |*e| if (std.mem.eql(u8, e.name, "mask_embed")) {
        e.dims = &.{hidden + 16};
    };
    ck = try open(a, &tmp, wrong, null);
    defer ck.close();
    try t.expectError(error.DSparkTensorShape, L.load(t.allocator, place, &ck, &why, geometry, u, 1));
    try t.expectEqualStrings("mask_embed", why.text());
}

test "a draft head with more layers than the mixing table has rows for is refused by name" {
    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var all: std.ArrayList(Entry) = .empty;
    try names(a, &all);
    const u = try a.alloc(u16, vocab * hidden);
    @memset(u, 0);
    const place: L.X.Place = .{ .ctx = &@as(u8, 0), .stream = 0 };
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    var ck = try open(a, &tmp, all.items, null);
    defer ck.close();
    var why: W.Why = .{};
    var deep = geometry;
    deep.layers = W.alpha_layers + 1;
    try t.expectError(error.Inkling2Drafter, L.load(t.allocator, place, &ck, &why, deep, u, 1));
    try t.expect(std.mem.indexOf(u8, why.text(), "more than 3 layers") != null);
}
