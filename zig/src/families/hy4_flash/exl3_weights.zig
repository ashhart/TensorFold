//! Split routed experts from the standard Hy4-flash EXL3 checkpoint.
const std = @import("std");
const core = @import("core");
const Tensor = core.safetensors.Tensor;

pub const Projection = struct {
    parts: core.exl3_load.Parts,
    geometry: core.exl3_layout.Group,
};

/// A dense projection and its checkpoint width; the stored one is padded to whole 128-column blocks.
pub const Dense = struct { projection: Projection, n: usize };

pub const Expert = struct { gate: Projection, up: Projection, down: Projection };

pub fn readExpert(source: anytype, layer: usize, expert: usize, latent: usize, intermediate: usize) !Expert {
    return .{
        .gate = try read(source, layer, expert, "gate", latent, intermediate),
        .up = try read(source, layer, expert, "up", latent, intermediate),
        .down = try read(source, layer, expert, "down", intermediate, latent),
    };
}

fn read(source: anytype, layer: usize, expert: usize, name: []const u8, k: usize, n: usize) !Projection {
    var buf: [160]u8 = undefined;
    const prefix = try std.fmt.bufPrint(&buf, "model.layers.{d}.mlp.experts.{d}.{s}_proj", .{ layer, expert, name });
    for ([_][]const u8{ "mcg", "bias", "weight", "su", "sv" }) |suffix| {
        var full: [192]u8 = undefined;
        if (source.has(try std.fmt.bufPrint(&full, "{s}.{s}", .{ prefix, suffix })))
            return error.UnsupportedHy4Expert;
    }
    return validate(
        try tensor(source, prefix, "trellis"),
        try tensor(source, prefix, "suh"),
        try tensor(source, prefix, "svh"),
        try tensor(source, prefix, "mul1"),
        k,
        n,
    );
}

fn tensor(source: anytype, prefix: []const u8, suffix: []const u8) !Tensor {
    var buf: [192]u8 = undefined;
    return source.get(try std.fmt.bufPrint(&buf, "{s}.{s}", .{ prefix, suffix }));
}

fn validate(trellis: Tensor, suh: Tensor, svh: Tensor, marker: Tensor, k: usize, n: usize) !Projection {
    if (trellis.dtype != .i16 or trellis.rank != 3 or k % 128 != 0 or n % 128 != 0)
        return error.BadHy4Trellis;
    const g = try core.exl3_layout.Group.fromShape(trellis.shape[0..trellis.rank]);
    if (g.k() != k or g.n() != n or trellis.bytes.len != g.trellisBytes())
        return error.BadHy4Trellis;
    if (!suh.is(.f16, &.{k}) or !svh.is(.f16, &.{n}) or suh.bytes.len != 2 * k or svh.bytes.len != 2 * n)
        return error.BadHy4ExpertScales;
    if ((!marker.is(.i32, &.{}) and !marker.is(.i32, &.{1})) or marker.bytes.len != 4)
        return error.BadHy4ExpertMarker;
    if (try core.exl3_layout.fromMarker(std.mem.readInt(u32, marker.bytes[0..4], .little)) != .mul1)
        return error.BadHy4ExpertMarker;
    return .{ .parts = .{ .trellis = trellis, .suh = suh, .svh = svh }, .geometry = g };
}

/// Whether `prefix` is a full-EXL3 dense group: the trellis is the group's marker tensor.
pub fn hasLinear(source: anytype, prefix: []const u8) bool {
    var buf: [192]u8 = undefined;
    return source.has(std.fmt.bufPrint(&buf, "{s}.trellis", .{prefix}) catch return false);
}

/// One dense projection: the expert's tensor set, outputs padded to whole 128-column blocks.
pub fn readLinear(source: anytype, prefix: []const u8, k: usize, n_logical: usize) !Projection {
    if (k == 0 or k % 128 != 0 or n_logical == 0) return error.BadHy4LinearShape;
    if (n_logical > std.math.maxInt(usize) - 127) return error.BadHy4LinearShape;
    // Engram reads its projections' biases itself
    const own_bias = std.mem.indexOf(u8, prefix, ".engram_layer.") != null;
    for ([_][]const u8{ "mcg", "bias", "weight", "su", "sv" }) |suffix| {
        if (own_bias and std.mem.eql(u8, suffix, "bias")) continue;
        var full: [224]u8 = undefined;
        if (source.has(try std.fmt.bufPrint(&full, "{s}.{s}", .{ prefix, suffix }))) return error.UnsupportedHy4Linear;
    }
    // kv_a_proj_with_mqa stores 640 columns for its logical 576: alignForward gives the stored width.
    const n_stored = std.mem.alignForward(usize, n_logical, 128);
    return validate(
        try tensor(source, prefix, "trellis"),
        try tensor(source, prefix, "suh"),
        try tensor(source, prefix, "svh"),
        try tensor(source, prefix, "mul1"),
        k,
        n_stored,
    );
}

fn halvesInto(comptime T: type, dst: []T, bytes: []const u8) void {
    for (0..dst.len) |i| dst[i] = @bitCast(std.mem.readInt(u16, bytes[i * 2 ..][0..2], .little));
}

/// The group as torch's row-major [n_logical, k] BF16; the load refuses if any decoder value is not exact.
pub fn dequantizeBf16RowMajor(a: std.mem.Allocator, p: Projection, n_logical: usize) ![]u16 {
    const k: usize = p.geometry.k();
    const n_stored: usize = p.geometry.n();
    if (k == 0 or k % 128 != 0 or n_stored == 0 or n_stored % 128 != 0 or n_logical == 0 or n_logical > n_stored)
        return error.BadHy4LinearShape;
    const elems = std.math.mul(usize, k, n_stored) catch return error.BadHy4LinearShape;
    const words: usize = @intCast(p.geometry.trellisBytes() / 2);
    const suh_bytes = std.math.mul(usize, 2, k) catch return error.BadHy4LinearShape;
    const svh_bytes = std.math.mul(usize, 2, n_stored) catch return error.BadHy4LinearShape;
    if (p.parts.trellis.bytes.len != words * 2) return error.BadHy4Trellis;
    if (p.parts.suh.bytes.len != suh_bytes or p.parts.svh.bytes.len != svh_bytes) return error.BadHy4ExpertScales;
    const trellis = try a.alloc(i16, words);
    defer a.free(trellis);
    const suh = try a.alloc(f16, k);
    defer a.free(suh);
    const svh = try a.alloc(f16, n_stored);
    defer a.free(svh);
    halvesInto(i16, trellis, p.parts.trellis.bytes);
    halvesInto(f16, suh, p.parts.suh.bytes);
    halvesInto(f16, svh, p.parts.svh.bytes);
    const dq = try a.alloc(f64, elems);
    defer a.free(dq);
    const scratch_elems = std.math.mul(usize, 2, elems) catch return error.BadHy4LinearShape;
    const scratch = try a.alloc(f64, scratch_elems);
    defer a.free(scratch);
    core.exl3_format.dequantize(.{ .halves = @intCast(p.geometry.k2()) }, .mul1, trellis, p.geometry.k_tiles, p.geometry.n_tiles, suh, svh, dq, scratch);
    return bf16RowMajor(a, dq, k, n_stored, n_logical);
}

/// One BF16 word only where widening it back reproduces `v`'s f64 bits exactly, signed zero included.
fn exactBf16(v: f64) !u16 {
    if (!std.math.isFinite(v)) return error.NonFiniteHy4Bf16;
    const bits = core.quant.convert.bf16(@floatCast(v));
    const widened: f32 = @bitCast(@as(u32, bits) << 16);
    const back: f64 = widened;
    if (@as(u64, @bitCast(back)) != @as(u64, @bitCast(v))) return error.InexactHy4Bf16;
    return bits;
}

/// The reference decoder's [k, n_stored] f64 matrix as [n_logical, k] BF16, refusing every inexact element.
fn bf16RowMajor(a: std.mem.Allocator, dq: []const f64, k: usize, n_stored: usize, n_logical: usize) ![]u16 {
    const elems = std.math.mul(usize, k, n_stored) catch return error.BadHy4LinearShape;
    if (n_logical == 0 or n_logical > n_stored or dq.len != elems) return error.BadHy4LinearShape;
    // dequantize lays out W[k * n_stored + col]; mla_weights.splitBf16 wants [n_logical, k].
    const out = try a.alloc(u16, n_logical * k);
    errdefer a.free(out);
    for (0..n_logical) |row| {
        for (0..k) |col| out[row * k + col] = try exactBf16(dq[col * n_stored + row]);
    }
    return out;
}

fn fixed(dtype: core.safetensors.DType, shape: []const usize, bytes: []const u8) Tensor {
    var out: Tensor = .{ .dtype = dtype, .rank = @intCast(shape.len), .shape = @splat(1), .bytes = bytes };
    @memcpy(out.shape[0..shape.len], shape);
    return out;
}

test "Hy4 orders EXL3 axes as input then output and requires fp16 scales and mul1" {
    const t = std.testing;
    const words: [8 * 16 * 64 * 2]u8 = @splat(0);
    const input: [128 * 2]u8 = @splat(0);
    const output: [256 * 2]u8 = @splat(0);
    const magic = &.{ 0x2d, 0xd1, 0xdc, 0x83 };
    const trellis = fixed(.i16, &.{ 8, 16, 64 }, &words);
    const suh = fixed(.f16, &.{128}, &input);
    const svh = fixed(.f16, &.{256}, &output);
    const marker = fixed(.i32, &.{1}, magic);
    const p = try validate(trellis, suh, svh, marker, 128, 256);
    try t.expectEqual(@as(u32, 8), p.geometry.k2());
    _ = try validate(trellis, suh, svh, fixed(.i32, &.{}, magic), 128, 256);
    try t.expectError(error.BadHy4Trellis, validate(trellis, suh, svh, marker, 256, 128));
    try t.expectError(error.BadHy4ExpertScales, validate(trellis, suh, suh, marker, 128, 256));
    try t.expectError(error.BadHy4ExpertMarker, validate(trellis, suh, svh, fixed(.u32, &.{1}, magic), 128, 256));
    try t.expectError(error.BadHy4ExpertMarker, validate(trellis, suh, svh, fixed(.i32, &.{}, &.{ 0xed, 0x1f, 0xac, 0xcb }), 128, 256));
}

/// Header-only source for the linear tests: names answer `has`, tensors come from a parallel table.
const Named = struct {
    names: []const []const u8,
    tensors: []const Tensor,

    pub fn has(self: Named, name: []const u8) bool {
        for (self.names) |n| if (std.mem.eql(u8, n, name)) return true;
        return false;
    }

    pub fn get(self: Named, name: []const u8) !Tensor {
        for (self.names, self.tensors) |n, t| if (std.mem.eql(u8, n, name)) return t;
        return error.MissingTensor;
    }
};

const group_magic = [_]u8{ 0x2d, 0xd1, 0xdc, 0x83 };
const wrong_magic = [_]u8{ 0xed, 0x1f, 0xac, 0xcb };

test "hasLinear keys on the trellis alone" {
    const words: [8 * 8 * 32 * 2]u8 = @splat(0);
    const scales: [128 * 2]u8 = @splat(0);
    const src = Named{
        .names = &.{ "p.trellis", "p.suh", "p.svh", "p.mul1" },
        .tensors = &.{
            fixed(.i16, &.{ 8, 8, 32 }, &words),
            fixed(.f16, &.{128}, &scales),
            fixed(.f16, &.{128}, &scales),
            fixed(.i32, &.{}, &group_magic),
        },
    };
    try std.testing.expect(hasLinear(src, "p"));
    try std.testing.expect(!hasLinear(src, "q"));
    try std.testing.expectError(error.MissingTensor, tensor(src, "q", "trellis"));
}

test "readLinear takes the exact 128-multiple, pads 576 to 640, and refuses stray suffixes" {
    const words: [8 * 8 * 32 * 2]u8 = @splat(0);
    const scales: [128 * 2]u8 = @splat(0);
    const scales_640: [640 * 2]u8 = @splat(0);
    const words_640: [8 * 40 * 32 * 2]u8 = @splat(0);
    const i16_8_8 = fixed(.i16, &.{ 8, 8, 32 }, &words);
    const i16_8_40 = fixed(.i16, &.{ 8, 40, 32 }, &words_640);
    const f16_128 = fixed(.f16, &.{128}, &scales);
    const f16_640 = fixed(.f16, &.{640}, &scales_640);
    const mul1 = fixed(.i32, &.{}, &group_magic);

    const exact = Named{
        .names = &.{ "p.trellis", "p.suh", "p.svh", "p.mul1" },
        .tensors = &.{ i16_8_8, f16_128, f16_128, mul1 },
    };
    const p = try readLinear(exact, "p", 128, 128);
    try std.testing.expectEqual(@as(u32, 128), p.geometry.k());
    try std.testing.expectEqual(@as(u32, 128), p.geometry.n());

    const pad = Named{
        .names = &.{ "kv_a.trellis", "kv_a.suh", "kv_a.svh", "kv_a.mul1" },
        .tensors = &.{ i16_8_40, f16_128, f16_640, mul1 },
    };
    const q = try readLinear(pad, "kv_a", 128, 576);
    try std.testing.expectEqual(@as(u32, 40), q.geometry.n_tiles);
    try std.testing.expectEqual(@as(u32, 640), q.geometry.n());
    try std.testing.expectEqual(@as(u32, 4), q.geometry.k2());

    const bad_marker = Named{
        .names = &.{ "p.trellis", "p.suh", "p.svh", "p.mul1" },
        .tensors = &.{ i16_8_8, f16_128, f16_128, fixed(.i32, &.{}, &wrong_magic) },
    };
    try std.testing.expectError(error.BadHy4ExpertMarker, readLinear(bad_marker, "p", 128, 128));

    const bad_dim = Named{
        .names = &.{ "p.trellis", "p.suh", "p.svh", "p.mul1" },
        .tensors = &.{ fixed(.i16, &.{ 8, 9, 32 }, &.{0}), f16_128, f16_128, mul1 },
    };
    try std.testing.expectError(error.BadHy4Trellis, readLinear(bad_dim, "p", 128, 128));

    try std.testing.expectError(error.BadHy4LinearShape, readLinear(exact, "p", 100, 128));
    try std.testing.expectError(error.BadHy4LinearShape, readLinear(exact, "p", 128, 0));

    const stray = Stray{ .base = exact, .extra = "p.weight" };
    try std.testing.expectError(error.UnsupportedHy4Linear, readLinear(stray, "p", 128, 128));
    const stray_bias = Stray{ .base = exact, .extra = "p.bias" };
    try std.testing.expectError(error.UnsupportedHy4Linear, readLinear(stray_bias, "p", 128, 128));

    const value = "l.engram_layer.value_proj";
    const engram = Named{
        .names = &.{ value ++ ".trellis", value ++ ".suh", value ++ ".svh", value ++ ".mul1" },
        .tensors = &.{ i16_8_8, f16_128, f16_128, mul1 },
    };
    _ = try readLinear(Stray{ .base = engram, .extra = value ++ ".bias" }, value, 128, 128);
    try std.testing.expectError(error.UnsupportedHy4Linear, readLinear(Stray{ .base = engram, .extra = value ++ ".weight" }, value, 128, 128));
}

test "readLinear refuses an n_logical whose 128-column alignment would overflow" {
    const src = Named{ .names = &.{}, .tensors = &.{} };
    try std.testing.expectError(error.BadHy4LinearShape, readLinear(src, "p", 128, std.math.maxInt(usize)));
}

const Stray = struct {
    base: Named,
    extra: []const u8,

    pub fn has(self: Stray, name: []const u8) bool {
        if (std.mem.eql(u8, name, self.extra)) return true;
        return self.base.has(name);
    }

    pub fn get(self: Stray, name: []const u8) !Tensor {
        return self.base.get(name);
    }
};

test "exactBf16 keeps an exact nonzero value and signed zero and refuses lossy or nonfinite values" {
    const t = std.testing;
    try t.expectEqual(@as(u16, 0x3FC0), try exactBf16(1.5));
    try t.expectEqual(@as(u16, 0xC000), try exactBf16(-2.0));
    try t.expectEqual(@as(u16, 0x0000), try exactBf16(0.0));
    try t.expectEqual(@as(u16, 0x8000), try exactBf16(@as(f64, @bitCast(@as(u64, 0x8000_0000_0000_0000)))));
    try t.expectEqual(@as(u16, 0x3380), try exactBf16(0x1p-24)); // normal in bf16
    try t.expectError(error.InexactHy4Bf16, exactBf16(1 + 0x1p-9)); // below bf16's 2^-8 step
    try t.expectError(error.InexactHy4Bf16, exactBf16(1 + 0x1p-8)); // the step's tie is still inexact
    try t.expectError(error.InexactHy4Bf16, exactBf16(1 + 3 * 0x1p-8));
    try t.expectError(error.InexactHy4Bf16, exactBf16(1 + 0x1p-30)); // below one fp32 ULP: only an f64 check rejects it
    try t.expectError(error.InexactHy4Bf16, exactBf16(65504)); // the f16 maximum
    try t.expectError(error.NonFiniteHy4Bf16, exactBf16(std.math.inf(f64)));
    try t.expectError(error.NonFiniteHy4Bf16, exactBf16(std.math.nan(f64)));
}

test "bf16RowMajor transposes the fp64 reference, truncates the pad and keeps exact values" {
    const t = std.testing;
    const a = t.allocator;
    const k: usize = 128;
    const n_stored: usize = 256;
    const n_logical: usize = 200;
    const negative_zero: f64 = @bitCast(@as(u64, 0x8000_0000_0000_0000));
    const dq = try a.alloc(f64, k * n_stored);
    defer a.free(dq);
    for (0..k) |col| {
        for (0..n_stored) |row| dq[col * n_stored + row] = @floatFromInt((row * 7 + col) % 200);
    }
    dq[3 * n_stored + 5] = negative_zero;
    // Inexact values in the ignored padded columns are never read: truncation precedes the exactness check.
    dq[7 * n_stored + n_logical] = 1 + 0x1p-9;
    dq[9 * n_stored + n_stored - 1] = 1 + 3 * 0x1p-8;

    const got = try bf16RowMajor(a, dq, k, n_stored, n_logical);
    defer a.free(got);
    try t.expectEqual(n_logical * k, got.len);
    for (0..n_logical) |row| {
        for (0..k) |col| {
            // W[k * n_stored + col] read as [n_logical, k]; a signed zero keeps its bit
            const want: u16 = if (col == 3 and row == 5) 0x8000 else core.quant.convert.bf16(@floatCast(dq[col * n_stored + row]));
            try t.expectEqual(want, got[row * k + col]);
        }
    }
    // a row past the logical width must not appear, and the store must not be the [K, N] order
    try t.expectError(error.BadHy4LinearShape, bf16RowMajor(a, dq, k, n_stored, n_stored + 16));
    try t.expectError(error.BadHy4LinearShape, bf16RowMajor(a, dq[1..], k, n_stored, n_logical));

    // one inexact logical element refuses the whole store; the errdefer frees it
    const bad = try a.dupe(f64, dq);
    defer a.free(bad);
    bad[7 * n_stored + 9] = 1 + 0x1p-9;
    try t.expectError(error.InexactHy4Bf16, bf16RowMajor(a, bad, k, n_stored, n_logical));
}

/// A 128x256 mul1 group for the packed tests: random trellis words, suh 1.0, svh from `svh_bits`.
const Packed = struct {
    trellis: []u8,
    suh: []u8,
    svh: []u8,
    p: Projection,

    fn deinit(self: Packed, a: std.mem.Allocator) void {
        a.free(self.trellis);
        a.free(self.suh);
        a.free(self.svh);
    }
};

fn packedFixture(a: std.mem.Allocator, svh_bits: u16) !Packed {
    const k: usize = 128;
    const n_stored: usize = 256;
    const words = k / 16 * (n_stored / 16) * 32;
    const trellis_bytes = try a.alloc(u8, words * 2);
    errdefer a.free(trellis_bytes);
    for (0..words) |i| std.mem.writeInt(u16, trellis_bytes[i * 2 ..][0..2], @intCast((i *% 2654435761) & 0xffff), .little);
    const suh_bytes = try a.alloc(u8, 2 * k);
    errdefer a.free(suh_bytes);
    const svh_bytes = try a.alloc(u8, 2 * n_stored);
    errdefer a.free(svh_bytes);
    for (0..k) |i| std.mem.writeInt(u16, suh_bytes[i * 2 ..][0..2], 0x3c00, .little);
    for (0..n_stored) |i| std.mem.writeInt(u16, svh_bytes[i * 2 ..][0..2], svh_bits, .little);
    return .{
        .trellis = trellis_bytes,
        .suh = suh_bytes,
        .svh = svh_bytes,
        .p = .{
            .parts = .{
                .trellis = fixed(.i16, &.{ 8, 16, 32 }, trellis_bytes),
                .suh = fixed(.f16, &.{k}, suh_bytes),
                .svh = fixed(.f16, &.{n_stored}, svh_bytes),
            },
            .geometry = try core.exl3_layout.Group.fromShape(&.{ 8, 16, 32 }),
        },
    };
}

test "dequantizeBf16RowMajor accepts an exact aligned zero projection" {
    const t = std.testing;
    const a = t.allocator;
    const n_logical: usize = 200;
    const f = try packedFixture(a, 0x0000); // svh +0.0: every product is a signed zero
    defer f.deinit(a);
    const got = try dequantizeBf16RowMajor(a, f.p, n_logical);
    defer a.free(got);
    try t.expectEqual(n_logical * 128, got.len);
    for (got) |word| try t.expectEqual(@as(u16, 0), word & 0x7fff); // zero magnitude, either sign
}

test "dequantizeBf16RowMajor refuses decoder output that BF16 cannot hold exactly" {
    const t = std.testing;
    const a = t.allocator;
    const f = try packedFixture(a, 0xbc00); // svh -0.5: the rotated decode is not BF16-representable
    defer f.deinit(a);
    try t.expectError(error.InexactHy4Bf16, dequantizeBf16RowMajor(a, f.p, 200));
    try t.expectError(error.BadHy4LinearShape, dequantizeBf16RowMajor(a, f.p, 256 + 16));
}
