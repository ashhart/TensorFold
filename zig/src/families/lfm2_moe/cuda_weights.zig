//! LFM2.5-24B-A2B's weights on CUDA: affine-4 projections, expert pair/down tables, the tied head, bf16 norms.
const std = @import("std");
const core = @import("core");
const cuda = @import("cuda");
const c = @import("config.zig");
const kern = @import("cuda_kernels.zig");

const DeviceBuffer = cuda.DeviceBuffer;
const Affine4 = cuda.qlinear.Affine4;
const AffineN = cuda.qlinear.AffineN;
const AffineNRaw = cuda.qlinear.AffineNRaw;
const A4 = cuda.experts.Affine4Experts;

pub const EmbeddingResidency = enum { auto, device, host };
pub const PlacementEstimate = struct { device_weights: u64, device_staging: u64 = 0, pinned_host: u64 = 0 };

pub fn supportsHostEmbedding(bits: u8) bool {
    return bits == 6 or bits == 8;
}

/// The checkpoint's row-major words, scales and biases for the tied embedding.
pub fn rawEmbeddingBytes(bits: u8) usize {
    const words = c.vocab * c.hidden * @as(usize, bits) / 8;
    const table = c.vocab * (c.hidden / 64) * 2;
    return words + 2 * table;
}

/// Pinned allocation length, including the same 256-byte offsets used by the loader.
pub fn mappedEmbeddingBytes(bits: u8) error{WeightEstimateOverflow}!usize {
    const words = c.vocab * c.hidden * @as(usize, bits) / 8;
    const table = c.vocab * (c.hidden / 64) * 2;
    const scales_at = try align256Checked(words);
    const biases_at = try align256After(scales_at, table);
    return checkedSizeAdd(biases_at, table);
}

/// Persistent words, scales and biases in the resident tiled output-head layout.
pub fn tiledEmbeddingBytes(bits: u8) usize {
    const tiled = AffineN.layout(c.vocab, c.hidden, bits);
    return tiled.words + 2 * tiled.scales;
}

/// Peak weight and staging allocations for this family's tied embedding placement.
pub fn placementBytes(checkpoint_bytes: u64, bits: u8, residency: EmbeddingResidency) error{ InvalidWeightEstimate, WeightEstimateOverflow }!PlacementEstimate {
    if (residency == .host) {
        if (!supportsHostEmbedding(bits)) return .{ .device_weights = checkpoint_bytes };
        const body = std.math.sub(u64, checkpoint_bytes, @intCast(rawEmbeddingBytes(bits))) catch return error.InvalidWeightEstimate;
        return .{
            .device_weights = body,
            .device_staging = @intCast(stageBytesFor(bits, .host)),
            .pinned_host = @intCast(try mappedEmbeddingBytes(bits)),
        };
    }
    return .{
        .device_weights = std.math.add(u64, checkpoint_bytes, @as(u64, @intCast(tiledEmbeddingBytes(bits)))) catch return error.WeightEstimateOverflow,
        .device_staging = @intCast(stageBytes(bits)),
    };
}

/// A projection at its MLX width: affine-4 tiles, tiled other widths, or a mapped raw embedding and head.
pub const Proj = union(enum) {
    a4: Affine4,
    an: AffineN,
    raw: AffineNRaw,

    pub fn n(p: Proj) usize {
        return switch (p) {
            inline else => |q| q.n,
        };
    }

    pub fn k(p: Proj) usize {
        return switch (p) {
            inline else => |q| q.k,
        };
    }
};

pub const Conv = struct { in: Proj, out: Proj, weight: u64 };
/// q, k and v stacked into one projection; the q and k norms bf16 [64] each, q's then k's.
pub const Attention = struct { qkv: Proj, out: Proj, norms: u64 };
pub const Dense = struct { gate_up: Proj, down: Proj };
pub const Moe = struct { router: u64, bias: u64, experts: cuda.experts.Layer };

pub const Layer = struct {
    operator_norm: u64,
    ffn_norm: u64,
    mixer: union(enum) { conv: Conv, attention: Attention },
    ffn: union(enum) { dense: Dense, moe: Moe },
};

pub const Weights = struct {
    gpa: std.mem.Allocator,
    config: c.Config,
    /// The embedding as MLX stores it: words u32 [V, H bits / 32], scales and biases [V, H / 64]; also the head.
    embed_w: u64 = 0,
    embed_s: u64 = 0,
    embed_b: u64 = 0,
    mapped_embed: ?cuda.HostBuffer = null,
    head: Proj = undefined,
    final_norm: u64 = 0,
    layers: []Layer = &.{},
    buffers: std.ArrayList(DeviceBuffer) = .empty,

    pub fn deinit(w: *Weights) void {
        for (w.buffers.items) |*b| b.free();
        w.buffers.deinit(w.gpa);
        if (w.mapped_embed) |*b| b.free();
        w.gpa.free(w.layers);
        w.* = undefined;
    }

    fn alloc(w: *Weights, d: *const cuda.Driver, bytes: usize) !u64 {
        const b = try DeviceBuffer.alloc(d, @max(bytes, 256));
        errdefer {
            var x = b;
            x.free();
        }
        try w.buffers.append(w.gpa, b);
        return b.ptr;
    }

    fn upload(w: *Weights, d: *const cuda.Driver, bytes: []const u8) !u64 {
        const b = try DeviceBuffer.fromHost(d, bytes);
        errdefer {
            var x = b;
            x.free();
        }
        try w.buffers.append(w.gpa, b);
        return b.ptr;
    }
};

const Ctx = struct {
    gpa: std.mem.Allocator,
    w: *Weights,
    d: *const cuda.Driver,
    s: cuda.Stream,
    k: *const kern.Kernels,
    ck: *core.checkpoint.Checkpoint,
    stage: DeviceBuffer,

    fn tensor(x: *Ctx, name: []const u8, dtype: core.checkpoint.DType, shape: []const usize) !u64 {
        return x.w.upload(x.d, (try x.ck.expect(name, dtype, shape)).bytes);
    }

    /// Parts' bytes one after another into the stage; their device addresses.
    fn staged(x: *Ctx, parts: []const []const u8, out: []u64) !void {
        var at: usize = 0;
        for (parts, out) |p, *o| {
            if (at + p.len > x.stage.len) return error.StageTooSmall;
            try x.stage.upload(at, p);
            o.* = x.stage.ptr + at;
            at += (p.len + 255) / 256 * 256;
        }
    }

    /// MLX affine projections stacked along n (each [n_i, k] at `bits`) packed as one into qlinear's tiles.
    fn linear(x: *Ctx, parts: []const []const u8, ns: []const usize, k: usize, bits: u8) !Proj {
        var n: usize = 0;
        for (ns) |v| n += v;
        var buf: [192]u8 = undefined;
        const specs = [_]struct { []const u8, core.checkpoint.DType, usize }{ .{ "weight", .u32, k * bits / 32 }, .{ "scales", .bf16, k / 64 }, .{ "biases", .bf16, k / 64 } };
        var raw: [3]u64 = undefined;
        var at: usize = 0;
        for (specs, &raw) |sp, *r| {
            r.* = x.stage.ptr + at;
            for (parts, ns) |prefix, rows| {
                const t = try x.ck.expect(try std.fmt.bufPrint(&buf, "{s}.{s}", .{ prefix, sp[0] }), sp[1], &.{ rows, sp[2] });
                if (at + t.bytes.len > x.stage.len) return error.StageTooSmall;
                try x.stage.upload(at, t.bytes);
                at += t.bytes.len;
            }
            at = (at + 255) / 256 * 256;
        }
        const served = cuda.qlinear.servedBits(bits);
        const out: Proj = if (served == 4) blk: {
            const l = Affine4.layout(n, k);
            const q: Affine4 = .{ .w = try x.w.alloc(x.d, l.words), .s = try x.w.alloc(x.d, l.scales), .b = try x.w.alloc(x.d, l.scales), .n = n, .k = k, .npad = l.npad };
            try x.k.affine.pack(x.s, raw[0], raw[1], raw[2], q);
            break :blk .{ .a4 = q };
        } else blk: {
            const l = AffineN.layout(n, k, served);
            const q: AffineN = .{ .w = try x.w.alloc(x.d, l.words), .s = try x.w.alloc(x.d, l.scales), .b = try x.w.alloc(x.d, l.scales), .n = n, .k = k, .npad = l.npad, .bits = served };
            try x.k.wide.packWords(x.s, raw[0], bits, n, k, q.w);
            try x.k.wide.packTable(x.s, raw[1], n, k, q.npad, q.s);
            try x.k.wide.packTable(x.s, raw[2], n, k, q.npad, q.b);
            break :blk .{ .an = q };
        };
        try x.s.synchronize(); // the next projection's staging overwrites this one's
        return out;
    }

    /// The 64 experts' `name` ([64, n, k] at 4 bits) packed as `out`'s mi-th of m interleaved tables.
    fn experts(x: *Ctx, prefix: []const u8, name: []const u8, n: usize, k: usize, out: u64, m: usize, mi: usize) !void {
        var buf: [192]u8 = undefined;
        var parts: [3][]const u8 = undefined;
        const specs = [_]struct { []const u8, core.checkpoint.DType, usize }{ .{ "weight", .u32, k / 8 }, .{ "scales", .bf16, k / 64 }, .{ "biases", .bf16, k / 64 } };
        for (specs, &parts) |sp, *p| p.* = (try x.ck.expect(try std.fmt.bufPrint(&buf, "{s}{s}.{s}", .{ prefix, name, sp[0] }), sp[1], &.{ c.experts, n, sp[2] })).bytes;
        var raw: [3]u64 = undefined;
        try x.staged(&parts, &raw);
        try x.k.experts.packInto(x.s, raw[0], raw[1], raw[2], out, c.experts, n, k, m, mi);
        try x.s.synchronize();
    }
};

/// Device staging bytes for the resident path: the head table or one expert table, whichever is larger.
pub fn stageBytes(embed_bits: u8) usize {
    return stageBytesFor(embed_bits, .device);
}

/// Host placement skips the full raw embedding table in the device staging allocation.
pub fn stageBytesFor(embed_bits: u8, residency: EmbeddingResidency) usize {
    const head = c.vocab * c.hidden * @as(usize, embed_bits) / 8 + 2 * c.vocab * (c.hidden / 64) * 2;
    const table = c.experts * c.moe_intermediate * (c.hidden / 2 + 2 * (c.hidden / 64) * 2);
    return (if (residency == .host) table else @max(head, table)) + 4 * 256;
}

/// Every tensor checked against the admitted geometry; projections and experts at 4 bits. `layers` caps them.
pub fn load(gpa: std.mem.Allocator, io: std.Io, d: *const cuda.Driver, s: cuda.Stream, k: *const kern.Kernels, dir: []const u8, layers: ?usize) !Weights {
    return loadWithResidency(gpa, io, d, s, k, dir, layers, .device);
}

/// The packed embedding stays byte-for-byte MLX affine when mapped; `.auto` remains the resident path here.
pub fn loadWithResidency(gpa: std.mem.Allocator, io: std.Io, d: *const cuda.Driver, s: cuda.Stream, k: *const kern.Kernels, dir: []const u8, layers: ?usize, residency: EmbeddingResidency) !Weights {
    const config = try c.Config.read(gpa, io, dir);
    if (config.bits != 4) return error.UnsupportedLfmQuantization; // the experts' kernels read 4-bit tables
    const host_embed = residency == .host;
    if (host_embed and !supportsHostEmbedding(config.embed_bits)) return error.EmbeddingHostOffloadUnsupported;
    var w: Weights = .{ .gpa = gpa, .config = config };
    errdefer w.deinit();
    var ck = try core.checkpoint.Checkpoint.openModel(gpa, io, dir);
    defer ck.close();
    const h = c.hidden;
    const eb = config.embed_bits;
    var stage = try DeviceBuffer.alloc(d, stageBytesFor(eb, if (host_embed) .host else .device));
    defer stage.free();
    errdefer cuda.completion.drain(d, s, "LFM2-MoE weight loading did not drain before its staging or weights were freed");
    var x: Ctx = .{ .gpa = gpa, .w = &w, .d = d, .s = s, .k = k, .ck = &ck, .stage = stage };
    if (host_embed) {
        const words = try ck.expect("model.embed_tokens.weight", .u32, &.{ c.vocab, h * @as(usize, eb) / 32 });
        const scales = try ck.expect("model.embed_tokens.scales", .bf16, &.{ c.vocab, h / 64 });
        const biases = try ck.expect("model.embed_tokens.biases", .bf16, &.{ c.vocab, h / 64 });
        const scales_at = align256Checked(words.bytes.len) catch return error.EmbeddingHostMappingUnavailable;
        const biases_at = align256After(scales_at, scales.bytes.len) catch return error.EmbeddingHostMappingUnavailable;
        const mapped_bytes = checkedSizeAdd(biases_at, biases.bytes.len) catch return error.EmbeddingHostMappingUnavailable;
        const mapped = cuda.HostBuffer.allocMapped(d, mapped_bytes) catch |err| {
            std.log.err("LFM2-MoE: mapped host embedding allocation failed ({s})", .{@errorName(err)});
            return error.EmbeddingHostMappingUnavailable;
        };
        w.mapped_embed = mapped;
        @memcpy(mapped.bytes[0..words.bytes.len], words.bytes);
        @memcpy(mapped.bytes[scales_at..][0..scales.bytes.len], scales.bytes);
        @memcpy(mapped.bytes[biases_at..][0..biases.bytes.len], biases.bytes);
        const base = mapped.device() catch |err| {
            std.log.err("LFM2-MoE: pinned embedding memory could not be mapped into the CUDA address space ({s})", .{@errorName(err)});
            return error.EmbeddingHostMappingUnavailable;
        };
        w.embed_w = base;
        w.embed_s = base + @as(u64, @intCast(scales_at));
        w.embed_b = base + @as(u64, @intCast(biases_at));
        w.head = .{ .raw = .{ .w = w.embed_w, .s = w.embed_s, .b = w.embed_b, .n = c.vocab, .k = h, .bits = eb } };
        const tiled = AffineN.layout(c.vocab, h, eb);
        const resident_bytes = words.bytes.len + scales.bytes.len + biases.bytes.len + tiled.words + 2 * tiled.scales;
        std.log.info("lfm2_moe: {d}-bit tied embedding uses {d:.2} MiB pinned host memory; avoids {d:.2} MiB of device embedding/head tables", .{
            eb,
            @as(f64, @floatFromInt(mapped.bytes.len)) / (1 << 20),
            @as(f64, @floatFromInt(resident_bytes)) / (1 << 20),
        });
    } else {
        w.embed_w = try x.tensor("model.embed_tokens.weight", .u32, &.{ c.vocab, h * @as(usize, eb) / 32 });
        w.embed_s = try x.tensor("model.embed_tokens.scales", .bf16, &.{ c.vocab, h / 64 });
        w.embed_b = try x.tensor("model.embed_tokens.biases", .bf16, &.{ c.vocab, h / 64 });
        w.head = try x.linear(&.{"model.embed_tokens"}, &.{c.vocab}, h, eb);
    }
    w.final_norm = try x.tensor("model.embedding_norm.weight", .bf16, &.{h});
    const n = @min(layers orelse c.layers, c.layers);
    w.layers = try gpa.alloc(Layer, n);
    var b1: [128]u8 = undefined;
    var b2: [128]u8 = undefined;
    var b3: [128]u8 = undefined;
    for (w.layers, 0..) |*l, i| {
        var pb: [64]u8 = undefined;
        const p = try std.fmt.bufPrint(&pb, "model.layers.{d}.", .{i});
        const name = struct {
            fn of(b: []u8, prefix: []const u8, suffix: []const u8) ![]const u8 {
                return std.fmt.bufPrint(b, "{s}{s}", .{ prefix, suffix });
            }
        }.of;
        l.operator_norm = try x.tensor(try name(&b1, p, "operator_norm.weight"), .bf16, &.{h});
        l.ffn_norm = try x.tensor(try name(&b1, p, "ffn_norm.weight"), .bf16, &.{h});
        if (config.attention[i]) {
            const qw = c.query_heads * c.head_dim;
            const kw = c.kv_heads * c.head_dim;
            const norms = try w.alloc(d, 2 * c.head_dim * 2);
            const qn = try ck.expect(try name(&b1, p, "self_attn.q_layernorm.weight"), .bf16, &.{c.head_dim});
            const kn = try ck.expect(try name(&b1, p, "self_attn.k_layernorm.weight"), .bf16, &.{c.head_dim});
            try (DeviceBuffer{ .d = d, .ptr = norms, .len = 4 * c.head_dim, .borrowed = true }).upload(0, qn.bytes);
            try (DeviceBuffer{ .d = d, .ptr = norms, .len = 4 * c.head_dim, .borrowed = true }).upload(2 * c.head_dim, kn.bytes);
            l.mixer = .{ .attention = .{
                .qkv = try x.linear(&.{ try name(&b1, p, "self_attn.q_proj"), try name(&b2, p, "self_attn.k_proj"), try name(&b3, p, "self_attn.v_proj") }, &.{ qw, kw, kw }, h, 4),
                .out = try x.linear(&.{try name(&b1, p, "self_attn.out_proj")}, &.{h}, qw, 4),
                .norms = norms,
            } };
        } else l.mixer = .{ .conv = .{
            .in = try x.linear(&.{try name(&b1, p, "conv.in_proj")}, &.{3 * h}, h, 4),
            .out = try x.linear(&.{try name(&b1, p, "conv.out_proj")}, &.{h}, h, 4),
            .weight = try x.tensor(try name(&b1, p, "conv.conv.weight"), .bf16, &.{ h, c.conv_taps, 1 }),
        } };
        if (config.moe(i)) {
            const ni = c.moe_intermediate;
            const pair = try w.alloc(d, A4.pairBytes(c.experts, ni, h));
            const down = try w.alloc(d, A4.bytes(c.experts, h, ni));
            const ff = try name(&b2, p, "feed_forward.switch_mlp.");
            try x.experts(ff, "gate_proj", ni, h, pair, 2, 0);
            try x.experts(ff, "up_proj", ni, h, pair, 2, 1);
            try x.experts(ff, "down_proj", h, ni, down, 1, 0);
            l.ffn = .{ .moe = .{
                .router = try x.tensor(try name(&b1, p, "feed_forward.gate.weight"), .f32, &.{ c.experts, h }),
                .bias = try x.tensor(try name(&b1, p, "feed_forward.expert_bias"), .f32, &.{c.experts}),
                .experts = .{ .format = .affine4, .up = pair, .down = down, .width = ni, .dims = h, .experts = c.experts, .swiglu = true },
            } };
        } else l.ffn = .{ .dense = .{
            .gate_up = try x.linear(&.{ try name(&b1, p, "feed_forward.gate_proj"), try name(&b2, p, "feed_forward.up_proj") }, &.{ c.intermediate, c.intermediate }, h, 4),
            .down = try x.linear(&.{try name(&b1, p, "feed_forward.down_proj")}, &.{h}, c.intermediate, 4),
        } };
    }
    // a full load binds every name; a thin layer-prefix check may leave the rest unbound on purpose
    try refuseLeftovers(&ck, isFullLoad(layers));
    return w;
}

/// True when `layers` requests every layer of the admitted geometry (null or all `c.layers`).
pub fn isFullLoad(layers: ?usize) bool {
    return @min(layers orelse c.layers, c.layers) == c.layers;
}

/// `ck` with names `get` never took, refused; `full` is false for a thin layer-prefix check.
pub fn refuseLeftovers(ck: *const core.checkpoint.Checkpoint, full: bool) !void {
    if (!full) return;
    var n: usize = 0;
    for (ck.files.items) |*f| for (f.names.keys()) |k| {
        if (ck.used.contains(k)) continue;
        if (n < 5 and !@import("builtin").is_test) std.log.err("unused checkpoint tensor {s}", .{k});
        n += 1;
    };
    if (n != 0) return error.UnusedLfmTensors;
}

test "a stray tensor refuses a full load, never a layer-prefix check" {
    const fixture = core.checkpoint_fixture;
    const a = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const data: [4]u16 = @splat(0x3f80);
    const wide: [4]u32 = @splat(0x20);
    const entries = [_]fixture.Entry{
        .{ .name = "model.embed_tokens.weight", .dtype = "U32", .shape = &.{4}, .bytes = std.mem.sliceAsBytes(&wide) },
        .{ .name = "model.layers.0.operator_norm.weight", .dtype = "BF16", .shape = &.{4}, .bytes = std.mem.sliceAsBytes(&data) },
        .{ .name = "model.stray.weight", .dtype = "BF16", .shape = &.{4}, .bytes = std.mem.sliceAsBytes(&data) },
    };
    try fixture.write(a, io, tmp.dir, "model.safetensors", &entries);
    const dir = try std.fmt.allocPrint(a, ".zig-cache/tmp/{s}", .{tmp.sub_path});
    defer a.free(dir);
    var ck = try core.checkpoint.Checkpoint.openModel(a, io, dir);
    defer ck.close();
    _ = try ck.expect("model.embed_tokens.weight", .u32, &.{4});
    _ = try ck.expect("model.layers.0.operator_norm.weight", .bf16, &.{4});
    try std.testing.expectError(error.UnusedLfmTensors, refuseLeftovers(&ck, true));
    try refuseLeftovers(&ck, false); // the same checkpoint on a layer-prefix check is not a refusal
    _ = try ck.expect("model.stray.weight", .bf16, &.{4});
    try refuseLeftovers(&ck, true); // every name bound: a complete checkpoint loads
    try std.testing.expect(isFullLoad(null));
    try std.testing.expect(isFullLoad(c.layers));
    try std.testing.expect(!isFullLoad(0));
    try std.testing.expect(!isFullLoad(1));
}

test "the stage holds the 6-bit head's table and one expert table" {
    try std.testing.expect(stageBytes(6) >= c.vocab * c.hidden * 6 / 8);
    try std.testing.expect(stageBytes(4) >= c.experts * c.moe_intermediate * c.hidden / 2);
}

fn align256Checked(n: usize) error{WeightEstimateOverflow}!usize {
    const rounded = try checkedSizeAdd(n, 255);
    return rounded & ~@as(usize, 255);
}

fn align256After(start: usize, len: usize) error{WeightEstimateOverflow}!usize {
    const end = try checkedSizeAdd(start, len);
    return align256Checked(end);
}

fn checkedSizeAdd(a: usize, b: usize) error{WeightEstimateOverflow}!usize {
    return std.math.add(usize, a, b) catch error.WeightEstimateOverflow;
}

test "host residency supports packed embedding widths and sizes the expert stage" {
    const experts = c.experts * c.moe_intermediate * (c.hidden / 2 + 2 * (c.hidden / 64) * 2);
    const gate_up = 2 * c.intermediate * c.hidden / 2 + 4 * c.intermediate * (c.hidden / 64) * 2;
    const largest = @max(experts, gate_up);
    try std.testing.expect(stageBytes(6) >= c.vocab * c.hidden * 6 / 8);
    try std.testing.expect(stageBytes(4) >= largest);
    try std.testing.expect(stageBytesFor(6, .host) >= largest);
    try std.testing.expectEqual(stageBytesFor(6, .host), stageBytesFor(8, .host));
    try std.testing.expect(stageBytesFor(6, .host) < stageBytes(6));
    try std.testing.expect(stageBytesFor(8, .host) < stageBytes(8));
    try std.testing.expect(!supportsHostEmbedding(4));
    try std.testing.expect(supportsHostEmbedding(6));
    try std.testing.expect(supportsHostEmbedding(8));
}

test "6- and 8-bit placement sizes match raw, mapped and tiled embedding representations" {
    for ([_]u8{ 6, 8 }) |bits| {
        const raw = rawEmbeddingBytes(bits);
        const mapped = try mappedEmbeddingBytes(bits);
        try std.testing.expect(mapped >= raw);
        try std.testing.expect(mapped - raw < 3 * 256);
        try std.testing.expectEqual(raw, tiledEmbeddingBytes(bits));
        try std.testing.expect(stageBytesFor(bits, .host) < stageBytes(bits));
        const checkpoint: u64 = 1 << 30;
        const host = try placementBytes(checkpoint, bits, .host);
        try std.testing.expectEqual(checkpoint - @as(u64, @intCast(raw)), host.device_weights);
        try std.testing.expectEqual(@as(u64, @intCast(stageBytesFor(bits, .host))), host.device_staging);
        try std.testing.expectEqual(@as(u64, @intCast(mapped)), host.pinned_host);
        const resident = try placementBytes(checkpoint, bits, .device);
        try std.testing.expectEqual(checkpoint + @as(u64, @intCast(raw)), resident.device_weights);
        try std.testing.expectEqual(@as(u64, @intCast(stageBytes(bits))), resident.device_staging);
        try std.testing.expectEqual(@as(u64, 0), resident.pinned_host);
    }
}

test "mapped embedding layout arithmetic refuses overflow" {
    const largest = std.math.maxInt(usize);
    try std.testing.expectError(error.WeightEstimateOverflow, checkedSizeAdd(largest, 1));
    try std.testing.expectError(error.WeightEstimateOverflow, align256Checked(largest));
    try std.testing.expectError(error.WeightEstimateOverflow, align256After(largest, 1));
}
