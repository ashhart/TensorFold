//! pack_quantized: the shared compressed-tensors reader on the 3B INT4 release's config and a synthetic checkpoint.
const std = @import("std");
const pq = @import("pack_quantized.zig");
const ckpt = @import("../checkpoint.zig");
const fixture = @import("../checkpoint_fixture.zig");
const Why = @import("../modelopt.zig").Why;

const testing = std.testing;
const a = testing.allocator;
const io = testing.io;

const release = @embedFile("../fixtures/nanbeige43_3b_int4/config.json");

fn parse(json: []const u8, why: *Why) !?pq.Config {
    const v = try std.json.parseFromSlice(std.json.Value, a, json, .{});
    defer v.deinit();
    return pq.config(a, v.value.object, why);
}

test "pack-quantized: the 3B INT4 release: int4 g32 asymmetric for every Linear, int8 g128 symmetric for the modules it names" {
    var why: Why = .{};
    var c = (try parse(release, &why)).?;
    defer c.deinit();
    try testing.expectEqual(@as(usize, 2), c.groups.len);
    try testing.expect(pq.Scheme.eql(pq.int8_g128_sym, c.schemeOf("model.layers.0.self_attn.q_proj").?));
    try testing.expect(pq.Scheme.eql(pq.int8_g128_sym, c.schemeOf("model.layers.1.mlp.down_proj").?));
    try testing.expect(pq.Scheme.eql(pq.int4_g32_asym, c.schemeOf("model.layers.0.mlp.down_proj").?));
    try testing.expect(pq.Scheme.eql(pq.int4_g32_asym, c.schemeOf("model.layers.5.self_attn.q_proj").?));
    try testing.expectEqual(@as(?pq.Scheme, null), c.schemeOf("lm_head"));
    try testing.expectEqual(@as(?pq.Scheme, null), c.schemeOf("model.embed_tokens"));
    try testing.expect(c.groups[0].ordered and c.groups[1].ordered);
}

test "pack-quantized: another quant_method or no quantization_config is not this reader's: null, not a refusal" {
    var why: Why = .{};
    try testing.expectEqual(@as(?pq.Config, null), try parse("{\"quantization_config\": {\"quant_method\": \"fp8\"}}", &why));
    try testing.expectEqual(@as(?pq.Config, null), try parse("{\"quantization_config\": {\"quant_method\": \"w8a8_int8\"}}", &why));
    try testing.expectEqual(@as(?pq.Config, null), try parse("{\"torch_dtype\": \"bfloat16\"}", &why));
}

test "pack-quantized: every field outside the reader is refused by its name" {
    const Case = struct { from: []const u8, to: []const u8, says: []const u8 };
    const cases = [_]Case{
        .{ .from = "\"format\": \"pack-quantized\",\n    \"quantization_status\"", .to = "\"format\": \"int-quantized\",\n    \"quantization_status\"", .says = "quantization_config.format: int-quantized" },
        .{ .from = "\"quantization_status\": \"compressed\"", .to = "\"quantization_status\": \"frozen\"", .says = "quantization_status: frozen" },
        .{ .from = "\"kv_cache_scheme\": null", .to = "\"kv_cache_scheme\": {\"num_bits\": 8}", .says = "kv_cache_scheme" },
        .{ .from = "\"sparsity_config\": {}", .to = "\"sparsity_config\": {\"format\": \"dense\"}", .says = "sparsity_config" },
        .{ .from = "\"transform_config\": {}", .to = "\"transform_config\": {\"x\": 1}", .says = "transform_config" },
        .{ .from = "\"group_size\": 32", .to = "\"group_size\": 0", .says = "group_0.weights.group_size: 0" },
        .{ .from = "\"num_bits\": 4", .to = "\"num_bits\": 2", .says = "group_0.weights.num_bits: 2" },
        .{ .from = "\"symmetric\": false", .to = "\"symmetric\": \"no\"", .says = "group_0.weights.symmetric: no" },
        .{ .from = "\"dynamic\": false", .to = "\"dynamic\": true", .says = "weights.dynamic: true" },
        .{ .from = "\"actorder\": \"static\"", .to = "\"actorder\": \"group\"", .says = "weights.actorder: group" },
        .{ .from = "\"strategy\": \"group\"", .to = "\"strategy\": \"channel\"", .says = "weights.strategy: channel" },
        .{ .from = "\"type\": \"int\"", .to = "\"type\": \"float\"", .says = "weights.type: float" },
        .{ .from = "\"block_structure\": null", .to = "\"block_structure\": [128, 128]", .says = "block_structure" },
        .{ .from = "\"input_activations\": null", .to = "\"input_activations\": {\"num_bits\": 8}", .says = "input_activations: set" },
        .{ .from = "\"output_activations\": null", .to = "\"output_activations\": {\"num_bits\": 8}", .says = "output_activations: set" },
        .{ .from = "\"format\": \"pack-quantized\"\n      },\n      \"group_1\"", .to = "\"format\": \"float-quantized\"\n      },\n      \"group_1\"", .says = "group_0.format: float-quantized" },
        .{ .from = "\"model.layers.9.self_attn.v_proj\"", .to = "\"re:.*v_proj\"", .says = "re:.*v_proj" },
        .{ .from = "\"model.layers.9.self_attn.v_proj\"", .to = "\"Linear\"", .says = "a second group targets Linear" },
        .{ .from = "\"lm_head\",", .to = "[\"lm_head\"],", .says = "ignore: an entry is a list" },
    };
    for (cases) |k| {
        const json = try std.mem.replaceOwned(u8, a, release, k.from, k.to);
        defer a.free(json);
        try testing.expect(!std.mem.eql(u8, json, release));
        var why: Why = .{};
        try testing.expectError(error.UnsupportedQuantization, parse(json, &why));
        if (std.mem.indexOf(u8, why.text(), k.says) == null) {
            std.debug.print("refusal \"{s}\" does not name \"{s}\"\n", .{ why.text(), k.says });
            return error.RefusalUnnamed;
        }
    }
}

/// The stored field of input `i` in row `j`, 0..2^bits: a cycle per row, offset per row so the fields differ.
fn storedCode(bits: u8, j: usize, i: usize) u32 {
    return @intCast((i * 5 + j * 3 + 1) % (@as(usize, 1) << @intCast(bits)));
}

fn storedZero(j: usize, g: usize) u32 {
    return @intCast((j * 7 + g * 3 + 2) % 16);
}

/// The BF16 scales the fixture writes: awkward mantissas, a negative, a subnormal and a negative zero.
const scale_bits = [_]u16{ 0x3C00, 0x3B55, 0xBC01, 0x0011, 0x3F81, 0x8000, 0x3A7F, 0x4049 };

/// What the definition says W[j, i] is, from the stored fields: bf16((q - z) * s), computed in binary64.
fn want(s: pq.Scheme, j: usize, i: usize, groups: usize) f64 {
    const off: i64 = @as(i64, 1) << @intCast(s.bits - 1);
    const q = @as(i64, storedCode(s.bits, j, i)) - off;
    const z: i64 = if (s.symmetric) 0 else @as(i64, storedZero(j, i / s.group)) - 8;
    const scale: f64 = @as(f32, @bitCast(@as(u32, scale_bits[(j * groups + i / s.group) % scale_bits.len]) << 16));
    return @import("bf16_round").bf16(@as(f64, @floatFromInt(q - z)) * scale);
}

/// A module packed from the definition: words low field first, zero points packed down the rows.
const Synth = struct {
    scheme: pq.Scheme,
    n: usize,
    k: usize,
    codes: []u8 = &.{},
    scales: []u8 = &.{},
    zeros: []u8 = &.{},
    shape: [16]u8 = undefined,

    fn init(s: *Synth) !void {
        const per = s.scheme.per();
        const groups = s.k / s.scheme.group;
        s.codes = try a.alloc(u8, s.n * s.k / per * 4);
        @memset(s.codes, 0);
        for (0..s.n) |j| for (0..s.k) |i| {
            const at = (j * (s.k / per) + i / per) * 4;
            const w = std.mem.readInt(u32, s.codes[at..][0..4], .little) | storedCode(s.scheme.bits, j, i) << @intCast((i % per) * s.scheme.bits);
            std.mem.writeInt(u32, s.codes[at..][0..4], w, .little);
        };
        s.scales = try a.alloc(u8, s.n * groups * 2);
        for (0..s.n * groups) |x| std.mem.writeInt(u16, s.scales[x * 2 ..][0..2], scale_bits[x % scale_bits.len], .little);
        if (!s.scheme.symmetric) {
            s.zeros = try a.alloc(u8, s.n / per * groups * 4);
            @memset(s.zeros, 0);
            for (0..s.n) |j| for (0..groups) |g| {
                const at = ((j / per) * groups + g) * 4;
                const w = std.mem.readInt(u32, s.zeros[at..][0..4], .little) | storedZero(j, g) << @intCast((j % per) * 4);
                std.mem.writeInt(u32, s.zeros[at..][0..4], w, .little);
            };
        }
        std.mem.writeInt(i64, s.shape[0..8], @intCast(s.n), .little);
        std.mem.writeInt(i64, s.shape[8..16], @intCast(s.k), .little);
    }

    fn deinit(s: *Synth) void {
        a.free(s.codes);
        a.free(s.scales);
        if (s.zeros.len > 0) a.free(s.zeros);
    }

    fn host(s: *const Synth) pq.Host {
        return .{ .scheme = s.scheme, .n = s.n, .k = s.k, .codes = s.codes, .scales = s.scales, .zeros = s.zeros };
    }
};

fn expectDefinition(s: *const Synth) !void {
    const h = s.host();
    const out = try a.alloc(u16, s.n * s.k);
    defer a.free(out);
    try pq.expand(h, out);
    for (0..s.n) |j| for (0..s.k) |i| {
        const w = want(s.scheme, j, i, s.k / s.scheme.group);
        try testing.expectEqual(w, @as(f64, pq.value(h, j, i)));
        try testing.expectEqual(w, @as(f64, @as(f32, @bitCast(@as(u32, out[j * s.k + i]) << 16))));
    };
}

/// How many of the module's weights `plant` changes: a control is red when this is not 0.
fn plantedDiffers(s: *const Synth, comptime plant: pq.Plant) !usize {
    const good = try a.alloc(u16, s.n * s.k);
    defer a.free(good);
    const bad = try a.alloc(u16, s.n * s.k);
    defer a.free(bad);
    try pq.expand(s.host(), good);
    try pq.expandPlanted(s.host(), plant, bad);
    var n: usize = 0;
    for (good, bad) |x, y| n += @intFromBool(x != y);
    return n;
}

test "pack-quantized: both schemes decode to the definition's BF16 values, and each planted decoding fault changes them" {
    var s4: Synth = .{ .scheme = pq.int4_g32_asym, .n = 16, .k = 96 };
    try s4.init();
    defer s4.deinit();
    try expectDefinition(&s4);
    var s8: Synth = .{ .scheme = pq.int8_g128_sym, .n = 8, .k = 256 };
    try s8.init();
    defer s8.deinit();
    try expectDefinition(&s8);
    try testing.expect(try plantedDiffers(&s4, .field_order) > 0);
    try testing.expect(try plantedDiffers(&s4, .zeros_transposed) > 0);
    try testing.expect(try plantedDiffers(&s4, .twos_complement) > 0);
    try testing.expect(try plantedDiffers(&s8, .field_order) > 0);
    try testing.expect(try plantedDiffers(&s8, .twos_complement) > 0);
    try testing.expectEqual(@as(usize, 0), try plantedDiffers(&s4, .none));
}

/// A one-module checkpoint folder holding `entries`.
const Folder = struct {
    tmp: testing.TmpDir,
    ck: ckpt.Checkpoint = undefined,

    fn open(f: *Folder, parts: []const fixture.Entry) !void {
        f.tmp = testing.tmpDir(.{});
        errdefer f.tmp.cleanup();
        try fixture.write(a, io, f.tmp.dir, "model.safetensors", parts);
        var buf: [160]u8 = undefined;
        f.ck = try ckpt.Checkpoint.openModel(a, io, try std.fmt.bufPrint(&buf, ".zig-cache/tmp/{s}", .{f.tmp.sub_path}));
    }

    fn close(f: *Folder) void {
        f.ck.close();
        f.tmp.cleanup();
    }
};

fn entries(s: *const Synth, buf: *[4]fixture.Entry, shapes: *[3][2]usize) []const fixture.Entry {
    const per = s.scheme.per();
    const groups = s.k / s.scheme.group;
    shapes.* = .{ .{ s.n, s.k / per }, .{ s.n, groups }, .{ s.n / per, groups } };
    buf[0] = .{ .name = "m.weight_packed", .dtype = "I32", .shape = &shapes[0], .bytes = s.codes };
    buf[1] = .{ .name = "m.weight_scale", .dtype = "BF16", .shape = &shapes[1], .bytes = s.scales };
    buf[2] = .{ .name = "m.weight_shape", .dtype = "I64", .shape = &.{2}, .bytes = &s.shape };
    if (s.scheme.symmetric) return buf[0..3];
    buf[3] = .{ .name = "m.weight_zero_point", .dtype = "I32", .shape = &shapes[2], .bytes = s.zeros };
    return buf[0..4];
}

test "pack-quantized: read takes a stored module by its scheme and refuses the other scheme's tensors by name" {
    var s4: Synth = .{ .scheme = pq.int4_g32_asym, .n = 16, .k = 128 };
    try s4.init();
    defer s4.deinit();
    var s8: Synth = .{ .scheme = pq.int8_g128_sym, .n = 16, .k = 128 };
    try s8.init();
    defer s8.deinit();
    var eb: [4]fixture.Entry = undefined;
    var sh: [3][2]usize = undefined;
    var f4: Folder = .{ .tmp = undefined };
    try f4.open(entries(&s4, &eb, &sh));
    defer f4.close();
    var why: Why = .{};
    const h = try pq.read(&f4.ck, "m", pq.int4_g32_asym, 16, 128, &why);
    try testing.expectEqualSlices(u8, s4.codes, h.codes);
    try testing.expectEqualSlices(u8, s4.zeros, h.zeros);
    try testing.expectEqual(@as(usize, 0), f4.ck.unused());
    // the swapped dispatch: an int4 module read as int8 g128 finds the wrong word count
    try testing.expectError(error.UnexpectedTensor, pq.read(&f4.ck, "m", pq.int8_g128_sym, 16, 128, &why));
    try testing.expect(std.mem.indexOf(u8, why.text(), "m.weight_packed: i32") != null);
    try testing.expectError(error.UnexpectedTensor, pq.read(&f4.ck, "m", pq.int4_g32_asym, 16, 256, &why));
    var f8: Folder = .{ .tmp = undefined };
    try f8.open(entries(&s8, &eb, &sh));
    defer f8.close();
    _ = try pq.read(&f8.ck, "m", pq.int8_g128_sym, 16, 128, &why);
    // an int8 module read as int4 g32: no zero points stored, and the words are the wrong count
    try testing.expectError(error.UnexpectedTensor, pq.read(&f8.ck, "m", pq.int4_g32_asym, 16, 128, &why));
}

test "pack-quantized: a symmetric scheme over a module that stores zero points is refused by the zero point's name" {
    var s4: Synth = .{ .scheme = pq.int4_g32_asym, .n = 16, .k = 128 };
    try s4.init();
    defer s4.deinit();
    var eb: [4]fixture.Entry = undefined;
    var sh: [3][2]usize = undefined;
    var f: Folder = .{ .tmp = undefined };
    try f.open(entries(&s4, &eb, &sh));
    defer f.close();
    var why: Why = .{};
    const sym: pq.Scheme = .{ .bits = 4, .group = 32, .symmetric = true };
    try testing.expectError(error.UnexpectedTensor, pq.read(&f.ck, "m", sym, 16, 128, &why));
    try testing.expect(std.mem.indexOf(u8, why.text(), "m.weight_zero_point: stored") != null);
}

/// Independent scalar BF16 bit oracle matching the compressed-tensors definition bit for bit.
fn oracleExpand(h: pq.Host, out: []u16) void {
    const bf = @import("bf16_round");
    const per = h.scheme.per();
    const groups = h.k / h.scheme.group;
    const mask: u32 = (@as(u32, 1) << @intCast(h.scheme.bits)) - 1;
    for (0..h.n) |j| for (0..groups) |g| {
        const z_raw: i32 = if (h.scheme.symmetric)
            h.scheme.offset()
        else blk: {
            const zw = std.mem.readInt(u32, h.zeros[((j / per) * groups + g) * 4 ..][0..4], .little);
            break :blk @intCast((zw >> @intCast((j % per) * h.scheme.bits)) & mask);
        };
        const sb = std.mem.readInt(u16, h.scales[(j * groups + g) * 2 ..][0..2], .little);
        const s = bf.value(sb);
        for (0..h.scheme.group) |off| {
            const i = g * h.scheme.group + off;
            const cw = std.mem.readInt(u32, h.codes[(j * (h.k / per) + i / per) * 4 ..][0..4], .little);
            const q_raw: i32 = @intCast((cw >> @intCast((i % per) * h.scheme.bits)) & mask);
            out[j * h.k + i] = bf.bits(@as(f32, @floatFromInt(q_raw - z_raw)) * s);
        }
    };
}

test "pack-quantized: expand matches scalar oracle bit for bit across schemes, unaligned slices, edges, and empty shapes" {
    var prng = std.Random.DefaultPrng.init(0x51ad_cafe);
    const rng = prng.random();
    const edge_scales = [_]u16{
        0x0000, 0x8000, 0x0001, 0x007f, 0x8001, 0x807f, 0x3b55, 0x3f81,
        0x3f83, 0xbf81, 0x7f7f, 0xff7f, 0x7f80, 0xff80, 0x7f81, 0x7fc0,
        0xff81, 0xffc1,
    };
    const cases = [_]struct { s: pq.Scheme, n: usize, k: usize }{
        .{ .s = pq.int4_g32_asym, .n = 24, .k = 160 },
        .{ .s = .{ .bits = 4, .group = 32, .symmetric = true }, .n = 16, .k = 128 },
        .{ .s = .{ .bits = 4, .group = 64, .symmetric = false }, .n = 16, .k = 192 },
        .{ .s = .{ .bits = 4, .group = 128, .symmetric = false }, .n = 16, .k = 256 },
        .{ .s = .{ .bits = 4, .group = 24, .symmetric = false }, .n = 16, .k = 72 },
        .{ .s = pq.int8_g128_sym, .n = 12, .k = 256 },
        .{ .s = .{ .bits = 8, .group = 32, .symmetric = false }, .n = 12, .k = 128 },
        .{ .s = .{ .bits = 8, .group = 12, .symmetric = false }, .n = 8, .k = 48 },
        .{ .s = .{ .bits = 8, .group = 20, .symmetric = true }, .n = 8, .k = 60 },
    };
    for (cases) |c| {
        const per = c.s.per();
        const groups = c.k / c.s.group;
        // Shift backing buffers by odd byte offsets so SIMD loads exercise unaligned slices.
        const codes_buf = try a.alloc(u8, c.n * (c.k / per) * 4 + 3);
        defer a.free(codes_buf);
        rng.bytes(codes_buf);
        const scales_buf = try a.alloc(u8, c.n * groups * 2 + 1);
        defer a.free(scales_buf);
        rng.bytes(scales_buf);
        const scales = scales_buf[1..];
        for (0..c.n * groups) |idx| {
            if (idx < edge_scales.len) {
                std.mem.writeInt(u16, scales[idx * 2 ..][0..2], edge_scales[idx], .little);
            }
        }
        const zeros_buf = if (!c.s.symmetric) try a.alloc(u8, (c.n / per) * groups * 4 + 3) else &[_]u8{};
        defer if (!c.s.symmetric) a.free(zeros_buf);
        if (!c.s.symmetric) rng.bytes(@constCast(zeros_buf));
        const h: pq.Host = .{
            .scheme = c.s,
            .n = c.n,
            .k = c.k,
            .codes = codes_buf[3..],
            .scales = scales,
            .zeros = if (!c.s.symmetric) zeros_buf[3..] else &.{},
        };
        const got = try a.alloc(u16, c.n * c.k);
        defer a.free(got);
        const want_bits = try a.alloc(u16, c.n * c.k);
        defer a.free(want_bits);
        try pq.expand(h, got);
        oracleExpand(h, want_bits);
        try testing.expectEqualSlices(u16, want_bits, got);
        try testing.expectError(error.BadLength, pq.expand(h, got[0 .. got.len - 1]));
    }
    const empty: pq.Host = .{ .scheme = pq.int4_g32_asym, .n = 0, .k = 32, .codes = &.{}, .scales = &.{} };
    try pq.expand(empty, &.{});
}
