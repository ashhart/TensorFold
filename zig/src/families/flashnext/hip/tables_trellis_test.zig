//! Host checks for EXL3 trellis n-gram rows.
const std = @import("std");
const core = @import("core");
const config = @import("../config.zig");
const tensors = @import("tensors.zig");
const trellis = @import("tables_trellis.zig");
const tables = @import("tables.zig");
const tables_bf16 = @import("tables_bf16.zig");
const host_pages = @import("../host_pages.zig");

// Independent NumPy reference: K=4, dim=128, separate fp32 multiply/add, then BF16 ties-to-even.
const golden_row = [_]u8{
    0x00, 0x3a, 0xe1, 0x7a, 0x56, 0x9b, 0x93, 0x05, 0x8b, 0xd0, 0x17, 0xe0, 0x80, 0xa3, 0x40, 0xdb,
    0xe6, 0xb7, 0x5a, 0x27, 0x52, 0x24, 0x33, 0xf3, 0x56, 0x55, 0x7c, 0x33, 0x01, 0xa1, 0x3a, 0x78,
    0xa3, 0x39, 0xcf, 0x46, 0x36, 0x25, 0xb1, 0x17, 0x15, 0x23, 0xc3, 0x16, 0x88, 0x7c, 0x6d, 0xc3,
    0x87, 0x2c, 0xf9, 0x23, 0x53, 0xc4, 0x6a, 0x2c, 0x9e, 0xfa, 0x3c, 0xe3, 0xab, 0xa7, 0x6f, 0x17,
    0xc9, 0x85,
};

const golden_bias = [_]u16{
    0xb263, 0x3442, 0xb8c1, 0x3858, 0x3c25, 0xbfbd, 0x3e1f, 0x37d6,
    0xbedf, 0x3cc7, 0x3fe9, 0xb781, 0x3dde, 0xbc22, 0xbf5c, 0xbfac,
    0x3f8a, 0x3d5e, 0x3fff, 0xbd7c, 0xa2e2, 0xbcc3, 0x39d0, 0x3426,
    0xbf94, 0xba22, 0x3311, 0x3a02, 0x3e39, 0xbe99, 0x3c1a, 0x34d3,
    0x3053, 0x3d82, 0xbcb3, 0xb58f, 0x3fe9, 0xac5e, 0x3f32, 0x38ea,
    0x3d55, 0xb84b, 0x3cd6, 0xbc61, 0x3ee5, 0xbbf8, 0xb96d, 0xbe99,
    0x3b7e, 0xbb1a, 0xbf70, 0xbd9a, 0x3856, 0x3cab, 0xbec0, 0x336e,
    0x3f85, 0xbb09, 0x3961, 0x3c9c, 0xbf30, 0x3c15, 0x3fc4, 0x3d3d,
    0xbca8, 0xbcaa, 0xb859, 0x38aa, 0xa623, 0x3e0a, 0x38d4, 0x39aa,
    0xbc24, 0x3f64, 0xb7fe, 0xbfab, 0x3d16, 0xbf5e, 0x3a9b, 0x3f4d,
    0xba7f, 0x3f4d, 0xbf8f, 0x3b80, 0x3990, 0xb769, 0x3d3e, 0x3ce5,
    0x3c8b, 0x3fd7, 0xbe47, 0xae72, 0x3d72, 0xbd26, 0xbcd0, 0x3de4,
    0x3ace, 0xbbdc, 0xb74e, 0x3e0f, 0x3d8a, 0x3a25, 0x3571, 0x3df6,
    0x3053, 0xb9cd, 0x3c43, 0x3ad5, 0xbe97, 0x3de1, 0xbf8e, 0xbc8f,
    0xbaae, 0x328d, 0x3fd7, 0xbc60, 0x3de5, 0x3af1, 0xbf4e, 0xbdc3,
    0x3fda, 0xbac8, 0x39e5, 0x3596, 0x3dd8, 0xb7ae, 0x3b67, 0xbba6,
};

const golden_expect = [_]u16{
    0xbf8a, 0x3f47, 0xbf05, 0x3fa0, 0x400d, 0xbfc9, 0x4019, 0x3ed8,
    0xc027, 0x3ec8, 0x3ff6, 0xbf9f, 0x3f5e, 0xbfc4, 0xc003, 0xbfd1,
    0x3f4c, 0x3faa, 0x4046, 0xbfc8, 0xbed7, 0xbfa2, 0xbeb9, 0x3f32,
    0xc02f, 0xbf24, 0xbe5e, 0x3d35, 0x4009, 0xc018, 0x3f15, 0x3f96,
    0xbef6, 0x3f0b, 0xc001, 0xc01c, 0x4000, 0xbf88, 0x4005, 0x3f41,
    0x3f8e, 0xbd9c, 0x4013, 0xc01b, 0x402f, 0xbf16, 0x3f08, 0xbefa,
    0x3f2e, 0xbe9c, 0xc030, 0x3d86, 0xbd82, 0x3f18, 0xbfa8, 0xbf26,
    0x3fd7, 0xbd5a, 0x3f66, 0x3fdf, 0xbf90, 0xbe9d, 0x3ff8, 0x3fb6,
    0xc025, 0xbf81, 0xbe57, 0x3dcc, 0xbf69, 0x3f02, 0x3fa4, 0x3f4e,
    0xbe9a, 0x4003, 0xbee6, 0xbffb, 0x3fd9, 0xc063, 0x3f56, 0x3fcc,
    0xbf06, 0x3fea, 0xbfbf, 0x3fa5, 0xbe80, 0x3c91, 0x3feb, 0x4028,
    0x3f9e, 0x4029, 0xbf46, 0x3e91, 0x3ff5, 0xbfc7, 0xbf88, 0x3f5f,
    0x3f4b, 0xbf93, 0xbe9f, 0x400e, 0x3f97, 0x3bb8, 0x3eda, 0x4009,
    0x3f86, 0xbfac, 0x4008, 0x3f35, 0xbf8b, 0x3fec, 0xc02a, 0xbf6f,
    0xbf30, 0xbf93, 0x4077, 0xbda4, 0x3f8b, 0x3f4f, 0xbff9, 0xc015,
    0x3fca, 0xbe37, 0x3f10, 0x3f40, 0x3ff9, 0x3e03, 0x3dfa, 0xbf62,
};

/// One symbol from the reference ring, without a fixed-size symbol buffer.
fn refSymbol(k: usize, src: []const u8, words: usize, i: usize) u32 {
    const bit = i * k;
    const w0 = std.mem.readInt(u16, src[2 + 2 * (bit >> 4) ..][0..2], .little);
    const w1 = std.mem.readInt(u16, src[2 + 2 * (((bit >> 4) + 1) % words) ..][0..2], .little);
    const window: u32 = @as(u32, w0) | (@as(u32, w1) << 16);
    return (window >> @intCast(bit & 15)) & ((@as(u32, 1) << @intCast(k)) - 1);
}

/// The per-element hash decode from the reference implementation, before any table lookup.
fn refDecodeRow(k: usize, bias: []const u16, src: []const u8, head: usize, out: []u8) void {
    const dim = out.len / 2;
    const words = src.len / 2 - 1;
    const scale: f32 = @floatCast(@as(f16, @bitCast(std.mem.readInt(u16, src[0..2], .little))));
    const kinv: f32 = @floatCast(@as(f16, @bitCast(@as(u16, 0x1eee))));
    const kbias: f32 = @floatCast(@as(f16, @bitCast(@as(u16, 0xc931))));
    const span = (15 + k) / k;
    for (0..dim) |i| {
        var state: u32 = 0;
        for (0..span) |j| state |= refSymbol(k, src, words, (i + dim - j) % dim) << @intCast(j * k);
        state &= 0xFFFF;
        const prod: u32 = state *% 0x83DCD12D;
        const bsum: u32 = (prod & 255) + ((prod >> 8) & 255) + ((prod >> 16) & 255) + (prod >> 24);
        const cb: f16 = @floatCast(@as(f32, @floatFromInt(1024 + bsum)) * kinv + kbias);
        const b: f32 = @floatCast(@as(f16, @bitCast(bias[head * dim + i])));
        const v: f32 = @as(f32, @floatCast(cb)) * scale + b;
        const bits: u32 = @bitCast(v);
        const bf: u16 = @intCast((bits +% 0x7fff +% ((bits >> 16) & 1)) >> 16);
        std.mem.writeInt(u16, out[2 * i ..][0..2], bf, .little);
    }
}

test "trellis decode matches independent BF16 golden vectors" {
    const t: trellis.Trellis = .{
        .k = 4,
        .src_bytes = golden_row.len,
        .offsets = &.{0},
        .bias = &golden_bias,
    };
    var got: [golden_expect.len * 2]u8 = undefined;
    t.decodeRow(&golden_row, 0, &got);
    var want: [golden_expect.len * 2]u8 = undefined;
    for (golden_expect, 0..) |bits, i| {
        std.mem.writeInt(u16, want[2 * i ..][0..2], bits, .little);
    }
    try std.testing.expectEqualSlices(u8, &want, &got);
}

test "trellis decode writes the reference BF16 bits for every K and head" {
    const a = std.testing.allocator;
    var prng = std.Random.DefaultPrng.init(0x7e11);
    const rnd = prng.random();
    const heads = 3;
    for ([_]usize{ 64, 128, 256, 320 }) |dim| {
        const bias = try a.alloc(u16, heads * dim);
        defer a.free(bias);
        // Finite f16 biases: the exponent is below all-ones.
        for (bias) |*b| b.* = (rnd.int(u16) & 0x7bff) | (rnd.int(u16) & 0x8000);
        for (1..9) |k| {
            const t: trellis.Trellis = .{
                .k = k,
                .src_bytes = (1 + dim * k / 16) * 2,
                .offsets = &.{ 0, 10, 20 },
                .bias = bias,
            };
            const src = try a.alloc(u8, t.src_bytes);
            defer a.free(src);
            const got = try a.alloc(u8, dim * 2);
            defer a.free(got);
            const want = try a.alloc(u8, dim * 2);
            defer a.free(want);
            for (0..64) |_| {
                rnd.bytes(src);
                src[1] &= 0x7b; // finite f16 scale
                const head = rnd.uintLessThan(usize, heads);
                t.decodeRow(src, head, got);
                refDecodeRow(k, bias, src, head, want);
                try std.testing.expectEqualSlices(u8, want, got);
            }
        }
    }
}

test "gather decodes trellis rows with their rings stride and head offsets" {
    const a = std.testing.allocator;
    const dim = 64;
    const k = 4;
    const heads = 2;
    var prng = std.Random.DefaultPrng.init(0x7e12);
    const rnd = prng.random();
    const bias = try a.alloc(u16, heads * dim);
    defer a.free(bias);
    for (bias) |*b| b.* = (rnd.int(u16) & 0x7bff) | (rnd.int(u16) & 0x8000);
    const src_bytes = (1 + dim * k / 16) * 2;
    const rings = try a.alloc(u8, 2 * src_bytes);
    defer a.free(rings);
    rnd.bytes(rings);
    rings[1] &= 0x7b;
    rings[src_bytes + 1] &= 0x7b;
    const offsets = [_]i64{ 0, 1 };
    const shards = [_]tables.Shard{.{ .words = rings, .scales = &.{}, .biases = &.{} }};
    const starts = [_]usize{ 0, 2 };
    const sizes = tables.Rows.split(&starts);
    const rows: tables.Rows = .{
        .shards = &shards,
        .starts = &starts,
        .wide = sizes.wide,
        .narrow = sizes.narrow,
        .extra = sizes.extra,
        .dims = dim,
        .bits = 16,
        .group = dim,
        .raw = true,
        .trellis = .{ .k = k, .src_bytes = src_bytes, .offsets = &offsets, .bias = bias },
    };
    const spans = try rows.spans(a);
    defer a.free(spans);
    var workers: tables.Workers = .{ .warmer = try host_pages.Warmer.init(a, spans) };
    defer workers.warmer.deinit(a);
    const ids = [_]u32{ 1, 0 };
    const got = try a.alloc(u8, ids.len * rows.wordBytes());
    defer a.free(got);
    @memset(got, 0);
    var empty: [0]u8 = .{};
    try rows.gather(&workers, &ids, got, &empty, &empty);
    const want = try a.alloc(u8, got.len);
    defer a.free(want);
    refDecodeRow(k, bias, rings[src_bytes..][0..src_bytes], 1, want[0 .. dim * 2]);
    refDecodeRow(k, bias, rings[0..src_bytes], 0, want[dim * 2 ..]);
    try std.testing.expectEqualSlices(u8, want, got);
}

/// A fixture image with `"__metadata__": m` as its header's first member (data offsets are header-relative).
fn withMetadata(a: std.mem.Allocator, image: []const u8, m: []const u8) ![]u8 {
    const len: usize = @intCast(std.mem.readInt(u64, image[0..8], .little));
    const head = try std.fmt.allocPrint(a, "{{\"__metadata__\":{s},{s}", .{ m, image[9..][0 .. len - 1] });
    var prefix: [8]u8 = undefined;
    std.mem.writeInt(u64, &prefix, head.len, .little);
    return std.mem.concat(a, u8, &.{ &prefix, head, image[8 + len ..] });
}

/// One synthetic checkpoint: rings of width `k`, the header's `__metadata__` value (null: none), `ple` row values.
fn loadCase(k: usize, metadata: ?[]const u8, comptime ple: []const u8) !void {
    var arena: std.heap.ArenaAllocator = .init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const io = std.testing.io;
    var c = try config.parseHip(a,
        \\{
        \\  "model_type": "qwen4_exp",
        \\  "quantization_config": {"quant_method": "exl3"},
        \\  "hidden_size": 64,
        \\  "num_attention_heads": 4,
        \\  "head_dim": 16,
        \\  "vocab_size": 128,
        \\  "num_hidden_layers": 1,
        \\  "layer_types": ["linear_attention"],
        \\  "rms_norm_eps": 1e-6,
        \\  "num_key_value_heads": 2,
        \\  "linear_num_key_heads": 2,
        \\  "linear_num_value_heads": 4,
        \\  "linear_key_head_dim": 8,
        \\  "linear_value_head_dim": 8,
        \\  "linear_conv_kernel_dim": 4,
        \\  "num_experts": 4,
        \\  "num_experts_per_tok": 1,
        \\  "moe_intermediate_size": 16,
        \\  "shared_expert_intermediate_size": 16,
        \\  "ple_embed_dim":
    ++ ple ++
        \\,
        \\  "ple_layer_ids": [1],
        \\  "ngram_size": 3,
        \\  "heads_per_ngram": 8,
        \\  "ngram_vocab_size_base": 32,
        \\  "make_ngram_vocab_size_divisible_by": 16,
        \\  "split_ngram_parts": 2
        \\}
    );
    defer c.deinit();

    const layer = 0;
    const prefix = tensors.transformers;
    const heads = try c.ngramHeadCount();
    const dims = c.ple_dim / heads;
    const words = 1 + dims * k / 16;
    const src_bytes = words * 2;
    const ref = try config.pleRef(&c);
    var total: usize = 0;
    for (ref.sizes) |s| total += @intCast(s);
    const row_count = try std.math.divCeil(usize, total, c.ngram_divisor) * c.ngram_divisor;
    const base = row_count / c.ngram_shards;
    const extra = row_count % c.ngram_shards;
    var lb: [128]u8 = undefined;
    const stem = try prefix.layerName(&lb, layer);

    var prng = std.Random.DefaultPrng.init(0x7e13);
    const rnd = prng.random();
    const bias = try a.alloc(u16, heads * dims);
    for (bias) |*b| b.* = (rnd.int(u16) & 0x7bff) | (rnd.int(u16) & 0x8000);
    var entries: [3]core.checkpoint_fixture.Entry = undefined;
    for (0..c.ngram_shards) |i| {
        const n = base + @intFromBool(i < extra);
        const rings = try a.alloc(u8, n * src_bytes);
        rnd.bytes(rings);
        for (0..n) |row| rings[row * src_bytes + 1] &= 0x7b;
        var nb: [256]u8 = undefined;
        const shard_stem = try tensors.ple.table(&nb, stem, "shard_", i);
        entries[i] = .{
            .name = try std.fmt.allocPrint(a, "{s}.trellis", .{shard_stem}),
            .dtype = "I16",
            .shape = try a.dupe(usize, &[_]usize{ n, words }),
            .bytes = rings,
        };
    }
    entries[2] = .{
        .name = try std.fmt.allocPrint(a, "{s}.ple.ple_embedding.ngram_embedding.head_bias", .{stem}),
        .dtype = "F16",
        .shape = try a.dupe(usize, &[_]usize{ heads, dims }),
        .bytes = std.mem.sliceAsBytes(bias),
    };

    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    var bytes = try core.checkpoint_fixture.image(a, &entries);
    if (metadata) |m| bytes = try withMetadata(a, bytes, m);
    try tmp.dir.writeFile(io, .{ .sub_path = tables_bf16.file, .data = bytes });
    const dir = try tmp.dir.realPathFileAlloc(io, ".", a);
    var ck: core.checkpoint.Checkpoint = .{ .gpa = a, .io = io };
    defer ck.close();
    try ck.add(dir, tables_bf16.file);

    try std.testing.expect(tables_bf16.hasTrellis(a, &ck, layer, prefix));
    var t = try tables_bf16.initTrellis(a, &ck, io, &c, layer, prefix);
    defer t.deinit(a);
    try std.testing.expect(t.rows.trellis != null);
    const tr = t.rows.trellis.?;
    try std.testing.expectEqual(k, tr.k);
    try std.testing.expectEqual(src_bytes, tr.src_bytes);
    try std.testing.expectEqualSlices(i64, &ref.offsets, tr.offsets);
    try std.testing.expectEqualSlices(u16, bias, tr.bias);
    try std.testing.expectEqual(row_count, t.rows.starts[c.ngram_shards]);

    const ids = [_]u32{ 0, @intCast(t.rows.starts[1]) };
    const got = try a.alloc(u8, ids.len * t.rows.wordBytes());
    var empty: [0]u8 = .{};
    try t.gather(&ids, got, &empty, &empty);
    const want = try a.alloc(u8, got.len);
    refDecodeRow(k, bias, entries[0].bytes[0..src_bytes], tr.headOf(ids[0]), want[0 .. dims * 2]);
    refDecodeRow(k, bias, entries[1].bytes[0..src_bytes], tr.headOf(ids[1]), want[dims * 2 ..]);
    try std.testing.expectEqualSlices(u8, want, got);
}

const Meta = struct {
    format: []const u8 = "exl3_ngram_trellis",
    version: []const u8 = "1",
    codebook: []const u8 = "mul1",
    row_dim: []const u8 = "128",
    K: []const u8 = "4",

    fn json(m: Meta, a: std.mem.Allocator) ![]u8 {
        return std.json.Stringify.valueAlloc(a, m, .{});
    }
};

fn expectCase(want: anyerror!void, k: usize, m: Meta) !void {
    const text = try m.json(std.testing.allocator);
    defer std.testing.allocator.free(text);
    try std.testing.expectEqual(want, loadCase(k, text, "2048"));
}

test "loader reads mul1 trellis rings of width 4 and 8 with their head biases" {
    try expectCase({}, 4, .{});
    try expectCase({}, 8, .{ .K = "8" });
}

test "loader refuses a trellis table of another codebook instead of decoding it as mul1" {
    try expectCase(error.NgramCodebook, 4, .{ .codebook = "mcg" });
    try expectCase(error.NgramCodebook, 4, .{ .codebook = "inst3" });
}

test "loader refuses an untested or mismatched ring width" {
    try expectCase(error.NgramRingWidth, 2, .{ .K = "2" });
    try expectCase(error.NgramRingWidth, 4, .{ .K = "8" });
    try expectCase(error.NgramRingWidth, 8, .{ .K = "4" });
    try expectCase(error.NgramRingWidth, 4, .{ .K = "44" });
}

test "loader refuses a trellis table with missing or foreign metadata" {
    try std.testing.expectError(error.NgramMetadata, loadCase(4, null, "2048"));
    try expectCase(error.NgramMetadata, 4, .{ .format = "other" });
    try expectCase(error.NgramMetadata, 4, .{ .version = "2" });
    try expectCase(error.NgramMetadata, 4, .{ .row_dim = "64" });
    // 16 values a row: the metadata says 128
    const text = try (Meta{}).json(std.testing.allocator);
    defer std.testing.allocator.free(text);
    try std.testing.expectError(error.NgramMetadata, loadCase(4, text, "256"));
}
