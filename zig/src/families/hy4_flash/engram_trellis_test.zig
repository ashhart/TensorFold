//! Host fixtures for the exl3_ngram_trellis reader: bit-exact decode, aligned extents, refusals.

const std = @import("std");
const builtin = @import("builtin");
const linux = std.os.linux;
const trellis = @import("engram_trellis.zig");
const engram = @import("engram.zig");
const cuda_model_load = @import("cuda_model_load.zig");

test {
    _ = @import("engram_trellis.zig");
}

/// The mul1 codebook's fp16 value for one state, composed in f64 exactly as the format specifies.
fn referenceValue(state: u16) f32 {
    const x: u32 = @truncate(@as(u64, state) *% @as(u64, 0x83DCD12D));
    const h: f64 = @floatFromInt(1024 + (x & 255) + ((x >> 8) & 255) + ((x >> 16) & 255) + ((x >> 24) & 255));
    const scale_f16: f16 = @bitCast(@as(u16, 0x1EEE));
    const bias_f16: f16 = @bitCast(@as(u16, 0xC931));
    const decoded: f16 = @floatCast(h * @as(f64, @floatCast(scale_f16)) + @as(f64, @floatCast(bias_f16)));
    return @floatCast(decoded);
}

/// fp32 -> bf16 in bits, spelled out here so the decoder is checked against an oracle it does not share.
fn referenceBf16(x: f32) u16 {
    const bits: u32 = @bitCast(x);
    if (std.math.isNan(x)) return @intCast((bits >> 16) | 0x40);
    return @intCast((bits + 0x7FFF + ((bits >> 16) & 1)) >> 16);
}

/// The whole row decode as a bit-by-bit walk: no wrapping window and no truncated state word.
fn referenceRow(raw: *const [trellis.row_bytes]u8, head_bias: *const [trellis.width]f16, out: *[trellis.width]u16) void {
    var stream: [trellis.width * 5]u1 = undefined;
    for (&stream, 0..) |*bit, k| bit.* = @truncate(std.mem.readInt(u16, raw[2 * (1 + k / 16) ..][0..2], .little) >> @intCast(k % 16));
    var sym: [trellis.width]u16 = undefined;
    for (&sym, 0..) |*s, i| {
        var value: u16 = 0;
        for (0..5) |j| value |= @as(u16, stream[i * 5 + j]) << @intCast(j);
        s.* = value;
    }
    const scale: f16 = @bitCast(std.mem.readInt(u16, raw[0..2], .little));
    for (out, 0..) |*value, i| value.* = referenceAt(&sym, scale, head_bias, i);
}

/// One position's BF16 word from an explicitly assembled state, the reference's only arithmetic step.
fn referenceAt(sym: *const [trellis.width]u16, scale: f16, head_bias: *const [trellis.width]f16, i: usize) u16 {
    const s0 = sym[i];
    const s1 = sym[(i + 95) % trellis.width];
    const s2 = sym[(i + 94) % trellis.width];
    const s3 = sym[(i + 93) % trellis.width];
    const state: u16 = @truncate(@as(u32, s0) | (@as(u32, s1) << 5) | (@as(u32, s2) << 10) | (@as(u32, s3) << 15));
    const scaled: f32 = referenceValue(state) * @as(f32, @floatCast(scale)) + @as(f32, @floatCast(head_bias[i]));
    return referenceBf16(scaled);
}

/// The row layout as written: the scale word, then 96 five-bit symbols packed across the 30 stream words.
fn encodeRow(scale: f16, sym: *const [trellis.width]u16) [trellis.row_bytes]u8 {
    var stream: [trellis.words_per_row - 1]u16 = @splat(0);
    for (sym, 0..) |s, i| for (0..5) |j| {
        const at = i * 5 + j;
        const one: u16 = @intCast((s >> @intCast(j)) & 1);
        stream[at / 16] |= one << @intCast(at % 16);
    };
    var out: [trellis.row_bytes]u8 = undefined;
    std.mem.writeInt(u16, out[0..2], @bitCast(scale), .little);
    for (stream, 0..) |word, k| std.mem.writeInt(u16, out[2 * (k + 1) ..][0..2], word, .little);
    return out;
}

const lookup_table = [4]u32{ 0, 1, 2, 3 };

fn fixtureMap() engram.TokenMap {
    return .{ .bytes = std.mem.asBytes(&lookup_table), .pad = 0 };
}

fn fixtureHash() engram.Layer {
    const offsets = [engram.columns]u32{ 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15 };
    return .{ .multipliers = .{ 3, 5, 7 }, .primes = @splat(17), .offsets = offsets };
}

fn fixtureBias() [engram.columns][trellis.width]f16 {
    var bias: [engram.columns][trellis.width]f16 = undefined;
    for (&bias, 0..) |*head, h| for (head, 0..) |*value, k| {
        value.* = @floatCast(@as(f32, @floatFromInt(h * trellis.width + k)) * 0.03125 - 6.5);
    };
    return bias;
}

test "the sidecar path names each Engram layer's file beside the checkpoint" {
    const a = std.testing.allocator;
    for ([_]usize{ 1, 11, 21, 31 }) |index| {
        const path = try trellis.sidecarPath(a, "/models/hy4", index);
        defer a.free(path);
        const want = try std.fmt.allocPrint(a, "/models/hy4/engram.layers.{d}.safetensors", .{index});
        defer a.free(want);
        try std.testing.expectEqualSlices(u8, want, path[0..path.len]);
    }
}

test "decodeRow matches a bit-by-bit FP64 reference across scales, biases and the ring wrap" {
    const bias = fixtureBias();
    const scales = [_]f16{ 0.0, 1.0, -0.5, 0.125, -3.0, 0.0625 };
    for (scales, 0..) |scale, s| {
        var sym: [trellis.width]u16 = undefined;
        for (&sym, 0..) |*value, i| value.* = @intCast((i * 7 + s * 11) % 32);
        const raw = encodeRow(scale, &sym);
        var want: [trellis.width]u16 = undefined;
        referenceRow(&raw, &bias[3], &want);
        var got: [trellis.width]u16 = undefined;
        trellis.decodeRow(&raw, &bias[3], &got);
        try std.testing.expectEqualSlices(u16, &want, &got);
    }
    var prng = std.Random.DefaultPrng.init(0x5eed);
    for (0..8) |round| {
        var sym: [trellis.width]u16 = undefined;
        for (&sym) |*value| value.* = prng.random().uintLessThan(u16, 32);
        const raw = encodeRow(@floatCast(@as(f32, @floatFromInt(round + 1)) * 0.25), &sym);
        var want: [trellis.width]u16 = undefined;
        referenceRow(&raw, &bias[round % engram.columns], &want);
        var got: [trellis.width]u16 = undefined;
        trellis.decodeRow(&raw, &bias[round % engram.columns], &got);
        try std.testing.expectEqualSlices(u16, &want, &got);
        // The six positions whose four-symbol state wraps the row: 0, 1, 2 and 93, 94, 95.
        for ([_]usize{ 0, 1, 2, 93, 94, 95 }) |i| {
            try std.testing.expectEqual(referenceAt(&sym, @floatCast(@as(f32, @floatFromInt(round + 1)) * 0.25), &bias[round % engram.columns], i), got[i]);
        }
    }
}

const Call = struct { off: u64, len: usize };

/// An in-memory file accepting only aligned positioned reads, recording them and returning offset-derived bytes.
const Mock = struct {
    bytes: []const u8,
    calls: [64]Call = undefined,
    n: usize = 0,
    misaligned: bool = false,
    refuse: bool = false,

    fn pread(ctx: *anyopaque, _: linux.fd_t, buf: [*]u8, len: usize, off: i64) usize {
        const self: *Mock = @ptrCast(@alignCast(ctx));
        const at: u64 = @bitCast(off);
        if (at % trellis.alignment != 0 or len % trellis.alignment != 0 or @intFromPtr(buf) % trellis.alignment != 0) self.misaligned = true;
        if (self.n < self.calls.len) {
            self.calls[self.n] = .{ .off = at, .len = len };
            self.n += 1;
        }
        if (self.refuse) return @bitCast(-@as(isize, @backingInt(linux.E.INVAL)));
        if (at >= self.bytes.len) return 0;
        const want = @min(len, self.bytes.len - @as(usize, @intCast(at)));
        @memcpy(buf[0..want], self.bytes[@intCast(at)..][0..want]);
        return want;
    }
};

fn geometry(bytes: []const u8, data_start: u64, count: u64, mock: *Mock) trellis.Geometry {
    return .{ .fd = 0, .size = bytes.len, .data_start = data_start, .count = count, .ctx = mock, .read = Mock.pread };
}

/// Each row's symbols and scale come from its index, so a wrong row or head shows up in the output.
fn synth(a: std.mem.Allocator, size: usize, data_start: u64, count: u64) ![]u8 {
    const bytes = try a.alloc(u8, size);
    @memset(bytes, 0);
    for (0..count) |r| {
        var sym: [trellis.width]u16 = undefined;
        for (&sym, 0..) |*value, i| value.* = @intCast((r * 13 + i * 5) % 32);
        const raw = encodeRow(@floatCast(@as(f32, @floatFromInt(r + 1)) * 0.0625), &sym);
        const at: usize = @intCast(data_start + @as(u64, r) * trellis.row_bytes);
        if (at + trellis.row_bytes > size) break;
        @memcpy(bytes[at..][0..trellis.row_bytes], &raw);
    }
    return bytes;
}

fn checkOutput(bytes: []const u8, payload: u64, map: engram.TokenMap, hash: engram.Layer, bias: *const [engram.columns][trellis.width]f16, windows: []const [engram.order]u32, out: []const u16) !void {
    for (windows, 0..) |window, token| {
        for (hash.hash(map, window), 0..) |row, head| {
            const at: usize = @intCast(payload + @as(u64, row) * trellis.row_bytes);
            var want: [trellis.width]u16 = undefined;
            referenceRow(bytes[at..][0..trellis.row_bytes], &bias[head], &want);
            try std.testing.expectEqualSlices(u16, &want, out[(token * engram.columns + head) * trellis.width ..][0..trellis.width]);
        }
    }
}

test "a 62-byte row straddling a 4 KiB boundary is read in aligned extents and decoded per head" {
    const a = std.testing.allocator;
    const data_start: u64 = trellis.alignment - 30; // row 0 spans [4066, 4128), inside no page
    const count: u64 = 32;
    const bytes = try synth(a, 3 * trellis.alignment, data_start, count);
    defer a.free(bytes);
    var mock: Mock = .{ .bytes = bytes };
    const bias = fixtureBias();
    const windows = [3][engram.order]u32{ .{ 0, 0, 0 }, .{ 2, 1, 3 }, .{ 3, 2, 1 } };
    const out = try a.alloc(u16, windows.len * engram.columns * trellis.width);
    defer a.free(out);
    try trellis.gatherRows(a, geometry(bytes, data_start, count, &mock), fixtureMap(), fixtureHash(), &bias, &windows, out);
    try std.testing.expect(!mock.misaligned);
    var crossed = false;
    for (mock.calls[0..mock.n]) |call| {
        if (call.len > trellis.alignment) crossed = true;
    }
    try std.testing.expect(crossed); // evidence the boundary was spanned, not skipped
    try checkOutput(bytes, data_start, fixtureMap(), fixtureHash(), &bias, &windows, out);
}

test "one plan executes twice with byte-identical aligned reads" {
    const a = std.testing.allocator;
    const data_start: u64 = trellis.alignment - 64;
    const count: u64 = 32;
    const bytes = try synth(a, 4 * trellis.alignment, data_start, count);
    defer a.free(bytes);
    const bias = fixtureBias();
    const windows = [2][engram.order]u32{ .{ 1, 2, 3 }, .{ 3, 1, 2 } };
    var first: Mock = .{ .bytes = bytes };
    var second: Mock = .{ .bytes = bytes };
    var plan = try trellis.buildPlan(a, geometry(bytes, data_start, count, &first), fixtureMap(), fixtureHash(), &windows);
    defer plan.deinit(a);
    for (plan.ext) |e| {
        try std.testing.expectEqual(@as(u64, 0), e.off % trellis.alignment);
        try std.testing.expectEqual(@as(usize, 0), e.len % trellis.alignment);
        try std.testing.expectEqual(@as(usize, 0), e.at % trellis.alignment);
    }
    const one = try a.alloc(u16, windows.len * engram.columns * trellis.width);
    defer a.free(one);
    const two = try a.alloc(u16, windows.len * engram.columns * trellis.width);
    defer a.free(two);
    try trellis.execute(a, geometry(bytes, data_start, count, &first), plan, &bias, one);
    try trellis.execute(a, geometry(bytes, data_start, count, &second), plan, &bias, two);
    try std.testing.expectEqualSlices(u16, one, two);
    try std.testing.expectEqualSlices(Call, first.calls[0..first.n], second.calls[0..second.n]);
    try std.testing.expect(!first.misaligned and !second.misaligned);
    try std.testing.expectError(error.BadOutput, trellis.execute(a, geometry(bytes, data_start, count, &first), plan, &bias, two[1..]));
}

test "a truncated row past EOF is refused before any read" {
    const a = std.testing.allocator;
    const bytes = try synth(a, 40, 8, 1); // row 0 needs [8, 70) and the file ends at 40
    defer a.free(bytes);
    var mock: Mock = .{ .bytes = bytes };
    const bias = fixtureBias();
    const windows = [1][engram.order]u32{.{ 0, 0, 0 }};
    const out = try a.alloc(u16, windows.len * engram.columns * trellis.width);
    defer a.free(out);
    // Every head selects row 0, so the refusal is the payload's length and not the row count.
    const hash = fixtureHash();
    const row_zero: engram.Layer = .{ .multipliers = hash.multipliers, .primes = hash.primes, .offsets = @splat(0) };
    try std.testing.expectError(error.ShortRow, trellis.gatherRows(a, geometry(bytes, 8, 1, &mock), fixtureMap(), row_zero, &bias, &windows, out));
    try std.testing.expectEqual(@as(usize, 0), mock.n); // refused in planning, not after I/O
    const edge: trellis.Geometry = .{ .fd = 0, .size = std.math.maxInt(u64), .data_start = std.math.maxInt(u64) - 10, .count = 1, .read = Mock.pread };
    try std.testing.expectError(error.BadTable, edge.rowOffset(0)); // the row's end cannot be represented
}

test "an O_DIRECT read refusal is a hard error, never a buffered retry" {
    const a = std.testing.allocator;
    const bytes = try synth(a, 2 * trellis.alignment, 0, 32);
    defer a.free(bytes);
    var mock: Mock = .{ .bytes = bytes, .refuse = true };
    const bias = fixtureBias();
    const windows = [1][engram.order]u32{.{ 0, 0, 0 }};
    const out = try a.alloc(u16, windows.len * engram.columns * trellis.width);
    defer a.free(out);
    try std.testing.expectError(error.ReadFailed, trellis.gatherRows(a, geometry(bytes, 0, 32, &mock), fixtureMap(), fixtureHash(), &bias, &windows, out));
    try std.testing.expect(mock.n >= 1); // the read was attempted; no fallback path exists
}

const Meta = struct {
    format_name: []const u8 = "exl3_ngram_trellis",
    version_text: []const u8 = "1",
    k: []const u8 = "5",
    codebook: []const u8 = "mul1",
    row_dim: []const u8 = "96",
    target_name: []const u8 = "fp8_e4m3_row_round_trip",
    rows: []const u8 = "64",
    layer: []const u8 = "2",
};

fn metaJson(a: std.mem.Allocator, m: Meta) ![]u8 {
    return std.fmt.allocPrint(a, "{{\"format\":\"{s}\",\"version\":\"{s}\",\"K\":\"{s}\",\"codebook\":\"{s}\",\"row_dim\":\"{s}\",\"target\":\"{s}\",\"rows\":\"{s}\",\"layer_id\":\"{s}\"}}", .{ m.format_name, m.version_text, m.k, m.codebook, m.row_dim, m.target_name, m.rows, m.layer });
}

fn expectMeta(a: std.mem.Allocator, json: []const u8, want: ?anyerror) !void {
    const parsed = try std.json.parseFromSlice(std.json.Value, a, json, .{});
    defer parsed.deinit();
    if (want) |code| return std.testing.expectError(code, trellis.checkMetadata(parsed.value, 2, 64));
    try trellis.checkMetadata(parsed.value, 2, 64);
}

test "the header refuses a foreign format, target, K, codebook, row count or layer id" {
    const a = std.testing.allocator;
    const json = try metaJson(a, .{});
    defer a.free(json);
    try expectMeta(a, json, null);
    const cases = [_]struct { m: Meta, want: anyerror }{
        .{ .m = .{ .format_name = "bf16_rows" }, .want = error.MetadataMismatch },
        .{ .m = .{ .version_text = "2" }, .want = error.MetadataMismatch },
        .{ .m = .{ .k = "4" }, .want = error.MetadataMismatch },
        .{ .m = .{ .codebook = "mcg" }, .want = error.MetadataMismatch },
        .{ .m = .{ .row_dim = "192" }, .want = error.MetadataMismatch },
        .{ .m = .{ .target_name = "stored" }, .want = error.UnsupportedTarget },
        .{ .m = .{ .rows = "63" }, .want = error.MetadataMismatch },
        .{ .m = .{ .layer = "3" }, .want = error.MetadataMismatch },
    };
    for (cases) |case| {
        const variant = try metaJson(a, case.m);
        defer a.free(variant);
        try expectMeta(a, variant, case.want);
    }
    const empty = try std.json.parseFromSlice(std.json.Value, a, "{}", .{});
    defer empty.deinit();
    try std.testing.expectError(error.MetadataMismatch, trellis.checkMetadata(empty.value, 2, 64));
}

const prefix = "model.layers.1.engram_layer.multi_head_embedding.embedding";

const Tensors = struct {
    head_bias: []const u8 = "{\"dtype\":\"F16\",\"shape\":[16,96],\"data_offsets\":[0,3072]}",
    head_offsets: []const u8 = "{\"dtype\":\"I64\",\"shape\":[16],\"data_offsets\":[3072,3200]}",
    head_vocab_sizes: []const u8 = "{\"dtype\":\"I64\",\"shape\":[16],\"data_offsets\":[3200,3328]}",
    layer_multipliers: []const u8 = "{\"dtype\":\"I64\",\"shape\":[3],\"data_offsets\":[3328,3352]}",
    trellis: []const u8 = "{\"dtype\":\"I16\",\"shape\":[64,31],\"data_offsets\":[3352,7320]}",
};

fn headerJson(a: std.mem.Allocator, meta: []const u8, t: Tensors, name_prefix: []const u8) ![]u8 {
    return std.fmt.allocPrint(a, "{{\"__metadata__\":{s},\"{s}.head_bias\":{s},\"{s}.head_offsets\":{s},\"{s}.head_vocab_sizes\":{s},\"{s}.layer_multipliers\":{s},\"{s}.trellis\":{s}}}", .{ meta, name_prefix, t.head_bias, name_prefix, t.head_offsets, name_prefix, t.head_vocab_sizes, name_prefix, t.layer_multipliers, name_prefix, t.trellis });
}

test "the header refuses a tensor with a foreign dtype, shape, byte count or name" {
    const a = std.testing.allocator;
    const meta = try metaJson(a, .{});
    defer a.free(meta);
    const valid = try headerJson(a, meta, .{}, prefix);
    defer a.free(valid);
    const parsed = try std.json.parseFromSlice(std.json.Value, a, valid, .{});
    defer parsed.deinit();
    const layout = try trellis.checkHeader(parsed.value, prefix, 2, 64);
    try std.testing.expectEqual(@as(u64, 3072), layout.head_bias.bytes);
    try std.testing.expectEqual(@as(u64, 3352), layout.trellis.lo);
    try std.testing.expectEqual(@as(u64, 3968), layout.trellis.bytes);
    const cases = [_]struct { t: Tensors, want: anyerror }{
        .{ .t = .{ .head_bias = "{\"dtype\":\"F32\",\"shape\":[16,96],\"data_offsets\":[0,6144]}" }, .want = error.BadTable },
        .{ .t = .{ .head_offsets = "{\"dtype\":\"I32\",\"shape\":[16],\"data_offsets\":[3072,3136]}" }, .want = error.BadTable },
        .{ .t = .{ .head_vocab_sizes = "{\"dtype\":\"I64\",\"shape\":[15],\"data_offsets\":[3200,3320]}" }, .want = error.BadTable },
        .{ .t = .{ .layer_multipliers = "{\"dtype\":\"I64\",\"shape\":[3],\"data_offsets\":[3328,3351]}" }, .want = error.BadTable },
        .{ .t = .{ .trellis = "{\"dtype\":\"I16\",\"shape\":[63,31],\"data_offsets\":[3352,7258]}" }, .want = error.RowCountMismatch },
        .{ .t = .{ .trellis = "{\"dtype\":\"I16\",\"shape\":[64,31],\"data_offsets\":[3352,7321]}" }, .want = error.BadTable },
    };
    for (cases) |case| {
        const json = try headerJson(a, meta, case.t, prefix);
        defer a.free(json);
        const variant = try std.json.parseFromSlice(std.json.Value, a, json, .{});
        defer variant.deinit();
        try std.testing.expectError(case.want, trellis.checkHeader(variant.value, prefix, 2, 64));
    }
    // The same five tensors under another layer's prefix are missing, not merely wrong.
    const renamed = try headerJson(a, meta, .{}, "model.layers.11.engram_layer.multi_head_embedding.embedding");
    defer a.free(renamed);
    const other = try std.json.parseFromSlice(std.json.Value, a, renamed, .{});
    defer other.deinit();
    try std.testing.expectError(error.MissingTensor, trellis.checkHeader(other.value, prefix, 2, 64));
}

test "the header refuses an extra entry and overlapping tensor ranges" {
    const a = std.testing.allocator;
    const meta = try metaJson(a, .{});
    defer a.free(meta);
    const valid = try headerJson(a, meta, .{}, prefix);
    defer a.free(valid);
    // `__metadata__` plus exactly five tensors: a sixth entry is a header this reader does not own.
    const extra = try std.fmt.allocPrint(a, "{{\"pad\":{{\"dtype\":\"U8\",\"shape\":[1],\"data_offsets\":[0,1]}},{s}", .{valid[1..]});
    defer a.free(extra);
    const padded = try std.json.parseFromSlice(std.json.Value, a, extra, .{});
    defer padded.deinit();
    try std.testing.expectError(error.BadTable, trellis.checkHeader(padded.value, prefix, 2, 64));
    // head_offsets [3000, 3128) runs into head_bias [0, 3072): two payloads would share bytes.
    const overlap = try headerJson(a, meta, .{ .head_offsets = "{\"dtype\":\"I64\",\"shape\":[16],\"data_offsets\":[3000,3128]}" }, prefix);
    defer a.free(overlap);
    const doubled = try std.json.parseFromSlice(std.json.Value, a, overlap, .{});
    defer doubled.deinit();
    try std.testing.expectError(error.BadTable, trellis.checkHeader(doubled.value, prefix, 2, 64));
}

fn packI64(out: []u8, values: anytype) void {
    for (values, 0..) |value, i| std.mem.writeInt(u64, out[8 * i ..][0..8], @intCast(value), .little);
}

test "the small tensors must name the released layer's offsets, primes and multipliers" {
    const hash = fixtureHash();
    var offsets: [engram.columns * 8]u8 = undefined;
    var vocab: [engram.columns * 8]u8 = undefined;
    var multipliers: [engram.order * 8]u8 = undefined;
    packI64(&offsets, hash.offsets);
    packI64(&vocab, hash.primes);
    packI64(&multipliers, hash.multipliers);
    try trellis.checkSmall(&offsets, &vocab, &multipliers, hash);
    offsets[8] ^= 1;
    try std.testing.expectError(error.MetadataMismatch, trellis.checkSmall(&offsets, &vocab, &multipliers, hash));
    offsets[8] ^= 1;
    vocab[8 * 5 + 3] ^= 1;
    try std.testing.expectError(error.MetadataMismatch, trellis.checkSmall(&offsets, &vocab, &multipliers, hash));
    vocab[8 * 5 + 3] ^= 1;
    multipliers[8] ^= 1;
    try std.testing.expectError(error.MetadataMismatch, trellis.checkSmall(&offsets, &vocab, &multipliers, hash));
    multipliers[8] ^= 1;
    try std.testing.expectError(error.BadTable, trellis.checkSmall(offsets[0..16], &vocab, &multipliers, hash));
}

test "openDirect reads a real sidecar image through O_DIRECT" {
    if (builtin.os.tag == .linux) {
        try openDirectCase();
    } else {
        return error.SkipZigTest;
    }
}

/// `openDirect` on a Linux host and a refusal elsewhere, so no host's build ever analyzes a Linux syscall.
const readSidecar: *const fn (std.mem.Allocator, [:0]const u8, []const u8, u32, engram.TokenMap, engram.Layer, usize) trellis.Error!trellis.Table = if (builtin.os.tag == .linux) trellis.openDirect else noDirect;

fn noDirect(_: std.mem.Allocator, _: [:0]const u8, _: []const u8, _: u32, _: engram.TokenMap, _: engram.Layer, _: usize) trellis.Error!trellis.Table {
    return error.OpenFailed;
}

/// A sidecar image: the header, the four small payloads, then `rows` encoded trellis rows.
fn openDirectCase() !void {
    const a = std.testing.allocator;
    const rows: usize = 32;
    const bias = fixtureBias();
    const image = try sidecarImage(a, &bias, fixtureHash(), rows, "fp8_e4m3_row_round_trip", false);
    defer a.free(image.bytes);
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const io = std.testing.io;
    try tmp.dir.writeFile(io, .{ .sub_path = "engram.layers.1.safetensors", .data = image.bytes });
    const real = try tmp.dir.realPathFileAlloc(io, "engram.layers.1.safetensors", a);
    defer a.free(real);
    const path = try a.dupeSentinel(u8, real, 0);
    defer a.free(path);
    var table = readSidecar(a, path, prefix, 2, fixtureMap(), fixtureHash(), rows) catch |err| switch (err) {
        error.OpenFailed, error.ReadFailed, error.DirectFailed => return error.SkipZigTest, // O_DIRECT refused
        else => return err,
    };
    defer table.close();
    try std.testing.expectEqual(@as(usize, engram.columns * trellis.width), table.elementsPerToken());
    for (0..engram.columns) |h| {
        for (0..trellis.width) |k| try std.testing.expectEqual(bias[h][k], table.head_bias[h][k]);
    }
    const windows = [2][engram.order]u32{ .{ 0, 0, 0 }, .{ 2, 1, 3 } };
    const out = try a.alloc(u16, windows.len * engram.columns * trellis.width);
    defer a.free(out);
    try table.gather(a, &windows, out);
    try checkOutput(image.bytes, image.payload, fixtureMap(), fixtureHash(), &bias, &windows, out);
}

test "the CUDA loader refuses a validated trellis sidecar before any row payload" {
    if (builtin.os.tag != .linux) return error.SkipZigTest;
    const a = std.testing.allocator;
    const rows: usize = 32;
    const bias = fixtureBias();
    const image = try sidecarImage(a, &bias, fixtureHash(), rows, "fp8_e4m3_row_round_trip", false);
    defer a.free(image.bytes);
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const io = std.testing.io;
    try tmp.dir.writeFile(io, .{ .sub_path = "engram.layers.1.safetensors", .data = image.bytes });
    const real = try tmp.dir.realPathFileAlloc(io, "engram.layers.1.safetensors", a);
    defer a.free(real);
    const path = try a.dupeSentinel(u8, real, 0);
    defer a.free(path);
    // The loader and this fixture share one gate: open, validate metadata, close, then the typed refusal.
    const refused: anyerror = cuda_model_load.refuseTrellisSidecar(a, path, prefix, 2, fixtureMap(), fixtureHash(), rows);
    try std.testing.expect(refused == error.UnqualifiedHy4EngramTrellis);
    // The same shared gate still refuses an unrecognized target before any row payload.
    const foreign = try sidecarImage(a, &bias, fixtureHash(), rows, "stored", false);
    defer a.free(foreign.bytes);
    try tmp.dir.writeFile(io, .{ .sub_path = "engram.foreign.safetensors", .data = foreign.bytes });
    const foreign_real = try tmp.dir.realPathFileAlloc(io, "engram.foreign.safetensors", a);
    defer a.free(foreign_real);
    const foreign_path = try a.dupeSentinel(u8, foreign_real, 0);
    defer a.free(foreign_path);
    const foreign_refused: anyerror = cuda_model_load.refuseTrellisSidecar(a, foreign_path, prefix, 2, fixtureMap(), fixtureHash(), rows);
    try std.testing.expect(foreign_refused == error.UnsupportedTarget);
}

/// A callback that records every requested range and serves the fixture bytes at that exact position.
const Recorder = struct {
    bytes: []const u8,
    calls: [64]Call = undefined,
    n: usize = 0,

    fn pread(ctx: *anyopaque, _: linux.fd_t, buf: [*]u8, len: usize, off: i64) usize {
        const self: *Recorder = @ptrCast(@alignCast(ctx));
        const at: u64 = @bitCast(off);
        if (self.n < self.calls.len) {
            self.calls[self.n] = .{ .off = at, .len = len };
            self.n += 1;
        }
        if (at >= self.bytes.len) return 0;
        const want = @min(len, self.bytes.len - @as(usize, @intCast(at)));
        @memcpy(buf[0..want], self.bytes[@intCast(at)..][0..want]);
        return want;
    }
};

test "metadata validation never requests a trellis row for either target" {
    const a = std.testing.allocator;
    const rows: usize = 32;
    const bias = fixtureBias();
    // Unaligned row offsets: a metadata read that widened to a block would sweep the payload.
    const layouts = [_]bool{ false, true };
    const targets = [_]struct { target: []const u8, want: ?anyerror }{
        .{ .target = "fp8_e4m3_row_round_trip", .want = null },
        .{ .target = "stored", .want = error.UnsupportedTarget },
    };
    for (layouts) |trellis_first| for (targets) |case| {
        const image = try sidecarImage(a, &bias, fixtureHash(), rows, case.target, trellis_first);
        defer a.free(image.bytes);
        try std.testing.expect(image.payload % trellis.alignment != 0);
        const rows_end = image.payload + @as(u64, @intCast(rows * trellis.row_bytes));
        var rec: Recorder = .{ .bytes = image.bytes };
        const r: trellis.Reader = .{ .fd = -1, .size = image.bytes.len, .ctx = &rec, .read = Recorder.pread };
        if (case.want) |code| {
            try std.testing.expectError(code, trellis.readMetadata(a, r, prefix, 2, rows, fixtureMap(), fixtureHash()));
        } else {
            const meta = try trellis.readMetadata(a, r, prefix, 2, rows, fixtureMap(), fixtureHash());
            try std.testing.expectEqual(image.payload, meta.data_start);
            try std.testing.expectEqual(@as(u64, @intCast(rows)), meta.count);
            for (0..engram.columns) |h| for (0..trellis.width) |k| {
                try std.testing.expectEqual(bias[h][k], meta.head_bias[h][k]);
            };
        }
        try std.testing.expect(rec.n > 0);
        // A foreign target reads only the length and header; the recognized one adds the four exact small tensors.
        try std.testing.expectEqual(if (case.want == null) @as(usize, 6) else @as(usize, 2), rec.n);
        for (rec.calls[0..rec.n]) |call| {
            const end = call.off + @as(u64, @intCast(call.len));
            try std.testing.expect(end <= image.payload or call.off >= rows_end);
        }
    };
}

/// A synthetic sidecar's bytes and the file offset its trellis payload starts at.
const Image = struct { bytes: []u8, payload: u64 };

/// A synthetic sidecar image; `trellis_first` lists the row payload before the four small tensors.
fn sidecarImage(a: std.mem.Allocator, bias: *const [engram.columns][trellis.width]f16, hash: engram.Layer, rows: usize, target_name: []const u8, trellis_first: bool) !Image {
    const count = try std.fmt.allocPrint(a, "{d}", .{rows});
    defer a.free(count);
    const meta = try metaJson(a, .{ .rows = count, .target_name = target_name });
    defer a.free(meta);
    const rows_bytes = rows * trellis.row_bytes;
    const small_lo: usize = if (trellis_first) rows_bytes else 0;
    const trellis_lo: usize = if (trellis_first) 0 else 3352;
    const bias_entry = try std.fmt.allocPrint(a, "{{\"dtype\":\"F16\",\"shape\":[16,96],\"data_offsets\":[{d},{d}]}}", .{ small_lo, small_lo + 3072 });
    defer a.free(bias_entry);
    const offsets_entry = try std.fmt.allocPrint(a, "{{\"dtype\":\"I64\",\"shape\":[16],\"data_offsets\":[{d},{d}]}}", .{ small_lo + 3072, small_lo + 3200 });
    defer a.free(offsets_entry);
    const vocab_entry = try std.fmt.allocPrint(a, "{{\"dtype\":\"I64\",\"shape\":[16],\"data_offsets\":[{d},{d}]}}", .{ small_lo + 3200, small_lo + 3328 });
    defer a.free(vocab_entry);
    const mult_entry = try std.fmt.allocPrint(a, "{{\"dtype\":\"I64\",\"shape\":[3],\"data_offsets\":[{d},{d}]}}", .{ small_lo + 3328, small_lo + 3352 });
    defer a.free(mult_entry);
    const entry = try std.fmt.allocPrint(a, "{{\"dtype\":\"I16\",\"shape\":[{d},31],\"data_offsets\":[{d},{d}]}}", .{ rows, trellis_lo, trellis_lo + rows_bytes });
    defer a.free(entry);
    const tensors: Tensors = .{
        .head_bias = bias_entry,
        .head_offsets = offsets_entry,
        .head_vocab_sizes = vocab_entry,
        .layer_multipliers = mult_entry,
        .trellis = entry,
    };
    const json = try headerJson(a, meta, tensors, prefix);
    defer a.free(json);
    const header_end = 8 + json.len;
    const bytes = try a.alloc(u8, header_end + 3352 + rows_bytes);
    std.mem.writeInt(u64, bytes[0..8], @intCast(json.len), .little);
    @memcpy(bytes[8..header_end], json);
    var at = header_end + small_lo;
    for (bias) |head| for (head) |value| {
        std.mem.writeInt(u16, bytes[at..][0..2], @bitCast(value), .little);
        at += 2;
    };
    packI64(bytes[header_end + small_lo + 3072 ..], hash.offsets);
    packI64(bytes[header_end + small_lo + 3200 ..], hash.primes);
    packI64(bytes[header_end + small_lo + 3328 ..], hash.multipliers);
    for (0..rows) |r| {
        var sym: [trellis.width]u16 = undefined;
        for (&sym, 0..) |*value, i| value.* = @intCast((r * 11 + i * 3) % 32);
        const raw = encodeRow(@floatCast(@as(f32, @floatFromInt(r + 1)) * 0.0625), &sym);
        @memcpy(bytes[header_end + trellis_lo + r * trellis.row_bytes ..][0..trellis.row_bytes], &raw);
    }
    return .{ .bytes = bytes, .payload = header_end + trellis_lo };
}
