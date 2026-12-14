//! The DFlash2 drafter's weights onto the device: projections quantized to affine-4 on the host, codebooks kept there.
const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");
const engine = @import("cuda_engine.zig");

const Affine4 = cuda.qlinear.Affine4;
const DeviceBuffer = cuda.DeviceBuffer;
const Engine = engine.Engine;
const aligned = engine.aligned;
const quant_cache = @import("cuda_draft_quant_cache.zig");

pub const Layer = struct {
    input_norm: u64,
    post_norm: u64,
    q: Affine4,
    k: Affine4,
    v: Affine4,
    o: Affine4,
    q_norm: u64,
    k_norm: u64,
    gate: Affine4,
    up: Affine4,
    down: Affine4,
    attn_conv: Affine4, // kernel_projection: hidden -> 4 * groups dynamic coefficients
    attn_base: u64, // base_kernel (2 branches, 2 lags, hidden) bf16
    mlp_conv: Affine4,
    mlp_base: u64,
};

pub const Weights = struct {
    fc: Affine4, // the taps' concatenation -> hidden
    hidden_norm: u64,
    final_norm: u64,
    selector: Affine4, // hidden_projection: hidden -> rank
    predecessor: []u16, // codebooks (vocab, rank) bf16, on the host
    successor: []u16,
    layers: []Layer,
    arena: DeviceBuffer,
    arena_at: usize = 0,

    pub fn deinit(w: *Weights, gpa: std.mem.Allocator) void {
        w.arena.free();
        gpa.free(w.predecessor);
        gpa.free(w.successor);
        gpa.free(w.layers);
    }

    pub fn alloc(w: *Weights, bytes: usize) !u64 {
        const at = aligned(w.arena_at);
        if (at + bytes > w.arena.len) return error.ArenaExhausted;
        w.arena_at = at + bytes;
        return w.arena.ptr + at;
    }
};

/// The drafter's widths the loader needs; `dflash2`: its conv kernels and selector too (DSpine's bridge loads apart).
pub const Shape = struct { hidden: usize, intermediate: usize, layers: usize, vocab: usize, q_width: usize, kv_width: usize, head_dim: usize, dynamic: usize, rank: usize, taps: usize, dflash2: bool = true };

pub fn packedBytes(n: usize, k: usize) usize {
    const l = Affine4.layout(n, k);
    return aligned(l.words) + 2 * aligned(l.scales);
}

/// One projection's quantized words, scales and biases as `linear` stages them, back to back.
pub fn rawBytes(n: usize, k: usize) usize {
    return n * k / 2 + 2 * (n * k / 64 * 2);
}

/// The largest projection `load` stages: the staging buffer it allocates for the load and frees after.
pub fn stageBytes(s: Shape) usize {
    var most: usize = 0;
    const shapes = [_][2]usize{ .{ s.hidden, s.taps * s.hidden }, .{ s.rank, s.hidden }, .{ s.q_width, s.hidden }, .{ s.kv_width, s.hidden }, .{ s.hidden, s.q_width }, .{ s.intermediate, s.hidden }, .{ s.hidden, s.intermediate }, .{ s.dynamic, s.hidden } };
    for (shapes) |nk| most = @max(most, rawBytes(nk[0], nk[1]));
    return most;
}

/// Device bytes of everything `load` packs.
pub fn total(s: Shape) usize {
    var t = packedBytes(s.hidden, s.taps * s.hidden) + 2 * aligned(s.hidden * 2);
    t += s.layers * (2 * aligned(s.hidden * 2) + packedBytes(s.q_width, s.hidden) + 2 * packedBytes(s.kv_width, s.hidden) + packedBytes(s.hidden, s.q_width) +
        2 * aligned(s.head_dim * 2) + 2 * packedBytes(s.intermediate, s.hidden) + packedBytes(s.hidden, s.intermediate));
    if (s.dflash2) t += packedBytes(s.rank, s.hidden) + s.layers * (2 * packedBytes(s.dynamic, s.hidden) + 2 * aligned(4 * s.hidden * 2));
    return t;
}

fn bf16(h: u16) f32 {
    return @bitCast(@as(u32, h) << 16);
}

// round to nearest even, as the device does
const toBf16 = core.bf16_round.bits;

/// Bump for every change to quantize or affine table preparation; old prepared-weight caches must miss.
pub const affine_prepare_version: u32 = 1;

/// MLX affine-4, group 64: scale bf16((max - min) / 15), bias bf16(min), nibbles round((w - bias) / scale), low first.
fn quantize(gpa: std.mem.Allocator, w: []align(1) const u16, n: usize, k: usize) !struct { words: []u32, scales: []u16, biases: []u16 } {
    const groups = k / 64;
    const words = try gpa.alloc(u32, n * k / 8);
    errdefer gpa.free(words);
    const scales = try gpa.alloc(u16, n * groups);
    errdefer gpa.free(scales);
    const biases = try gpa.alloc(u16, n * groups);
    errdefer gpa.free(biases);
    for (0..n) |r| {
        for (0..groups) |g| {
            const row = w[r * k + g * 64 ..][0..64];
            var lo: f32 = std.math.inf(f32);
            var hi: f32 = -std.math.inf(f32);
            for (row) |h| {
                const x = bf16(h);
                lo = @min(lo, x);
                hi = @max(hi, x);
            }
            const scale = toBf16((hi - lo) / 15.0);
            const bias = toBf16(lo);
            scales[r * groups + g] = scale;
            biases[r * groups + g] = bias;
            const s = bf16(scale);
            const b = bf16(bias);
            const inv = if (s == 0) 0.0 else 1.0 / s;
            for (0..8) |j| {
                var word: u32 = 0;
                for (0..8) |i| {
                    const q = std.math.clamp(@round((bf16(row[j * 8 + i]) - b) * inv), 0.0, 15.0);
                    word |= @as(u32, @intFromFloat(q)) << @intCast(4 * i);
                }
                words[(r * k + g * 64) / 8 + j] = word;
            }
        }
    }
    return .{ .words = words, .scales = scales, .biases = biases };
}

/// A bf16 (n, k) tensor quantized and packed through `stage`; TF_X_DRAFT_CACHE's file gives or records the tables.
fn linear(gpa: std.mem.Allocator, e: *Engine, stage: *DeviceBuffer, w: *Weights, ck: *core.Checkpoint, qc: ?*quant_cache.Cache, name: []const u8, n: usize, k: usize) !Affine4 {
    const t = try ck.expect(name, .bf16, &.{ n, k });
    if (qc) |c| if (c.next(n, k)) |parts| return packParts(e, stage, w, parts, n, k);
    return linearRowsCached(gpa, e, stage, w, std.mem.bytesAsSlice(u16, t.bytes), n, k, qc);
}

/// bf16 (n, k) rows quantized to affine-4 and packed through `stage` into `w`'s arena (any arena owner with alloc).
pub fn linearRows(gpa: std.mem.Allocator, e: *Engine, stage: *DeviceBuffer, w: anytype, rows: []align(1) const u16, n: usize, k: usize) !Affine4 {
    return linearRowsCached(gpa, e, stage, w, rows, n, k, null);
}

fn linearRowsCached(gpa: std.mem.Allocator, e: *Engine, stage: *DeviceBuffer, w: anytype, rows: []align(1) const u16, n: usize, k: usize, qc: ?*quant_cache.Cache) !Affine4 {
    if (rows.len != n * k) return error.UnexpectedTensor;
    const q = try quantize(gpa, rows, n, k);
    defer {
        gpa.free(q.words);
        gpa.free(q.scales);
        gpa.free(q.biases);
    }
    const parts = [_][]const u8{ std.mem.sliceAsBytes(q.words), std.mem.sliceAsBytes(q.scales), std.mem.sliceAsBytes(q.biases) };
    if (qc) |c| c.record(n, k, parts);
    return packParts(e, stage, w, parts, n, k);
}

/// Quantized parts (words, scales, biases) staged and packed into `w`'s arena.
fn packParts(e: *Engine, stage: *DeviceBuffer, w: anytype, parts: [3][]const u8, n: usize, k: usize) !Affine4 {
    var raw: [3]u64 = undefined;
    var at: usize = 0;
    for (parts, &raw) |p, *r| {
        if (at + p.len > stage.len) return error.StageTooSmall;
        try stage.upload(at, p);
        r.* = stage.ptr + at;
        at += p.len;
    }
    const l = Affine4.layout(n, k);
    const out: Affine4 = .{ .w = try w.alloc(l.words), .s = try w.alloc(l.scales), .b = try w.alloc(l.scales), .n = n, .k = k, .npad = l.npad };
    try e.affine.pack(e.stream, raw[0], raw[1], raw[2], out);
    try e.stream.synchronize();
    return out;
}

fn vector(w: *Weights, ck: *core.Checkpoint, name: []const u8, shape: []const usize) !u64 {
    const t = try ck.expect(name, .bf16, shape);
    const p = try w.alloc(t.bytes.len);
    try w.arena.upload(p - w.arena.ptr, t.bytes);
    return p;
}

fn hostBf16(gpa: std.mem.Allocator, ck: *core.Checkpoint, name: []const u8, shape: []const usize) ![]u16 {
    const t = try ck.expect(name, .bf16, shape);
    const out = try gpa.alloc(u16, t.bytes.len / 2);
    @memcpy(out, std.mem.bytesAsSlice(u16, t.bytes));
    return out;
}

const none: Affine4 = .{ .w = 0, .s = 0, .b = 0, .n = 0, .k = 0, .npad = 0 };

pub fn load(gpa: std.mem.Allocator, io: std.Io, e: *Engine, dir: []const u8, s: Shape) !Weights {
    var ck = try core.Checkpoint.openModel(gpa, io, dir);
    defer core.checkpoint.cache.close(&ck);
    var qkey: [32]u8 = undefined;
    var qc = try quant_cache.open(gpa, io, dir, s, affine_prepare_version, &qkey);
    defer if (qc) |*c| c.deinit();
    const qcp: ?*quant_cache.Cache = if (qc) |*c| c else null;
    var w: Weights = .{ .fc = undefined, .hidden_norm = 0, .final_norm = 0, .selector = none, .predecessor = &.{}, .successor = &.{}, .layers = &.{}, .arena = try DeviceBuffer.alloc(e.d, total(s)) };
    errdefer w.arena.free();
    try w.arena.fill8(0, null);
    var stage = try DeviceBuffer.alloc(e.d, stageBytes(s));
    defer stage.free();
    w.layers = try gpa.alloc(Layer, s.layers);
    errdefer gpa.free(w.layers);
    w.fc = try linear(gpa, e, &stage, &w, &ck, qcp, "fc.weight", s.hidden, s.taps * s.hidden);
    w.hidden_norm = try vector(&w, &ck, "hidden_norm.weight", &.{s.hidden});
    w.final_norm = try vector(&w, &ck, "norm.weight", &.{s.hidden});
    if (s.dflash2) {
        w.selector = try linear(gpa, e, &stage, &w, &ck, qcp, "candidate_selector.hidden_projection.weight", s.rank, s.hidden);
        w.predecessor = try hostBf16(gpa, &ck, "candidate_selector.predecessor_codebook", &.{ s.vocab, s.rank });
        w.successor = try hostBf16(gpa, &ck, "candidate_selector.successor_codebook", &.{ s.vocab, s.rank });
    }
    errdefer gpa.free(w.predecessor);
    errdefer gpa.free(w.successor);
    for (w.layers, 0..) |*l, i| {
        var buf: [96]u8 = undefined;
        const Name = struct {
            buf: *[96]u8,
            i: usize,
            fn of(self: @This(), suffix: []const u8) ![]const u8 {
                return std.fmt.bufPrint(self.buf, "layers.{d}.{s}", .{ self.i, suffix });
            }
        };
        const nm: Name = .{ .buf = &buf, .i = i };
        l.* = .{
            .input_norm = try vector(&w, &ck, try nm.of("input_layernorm.weight"), &.{s.hidden}),
            .post_norm = try vector(&w, &ck, try nm.of("post_attention_layernorm.weight"), &.{s.hidden}),
            .q = try linear(gpa, e, &stage, &w, &ck, qcp, try nm.of("self_attn.q_proj.weight"), s.q_width, s.hidden),
            .k = try linear(gpa, e, &stage, &w, &ck, qcp, try nm.of("self_attn.k_proj.weight"), s.kv_width, s.hidden),
            .v = try linear(gpa, e, &stage, &w, &ck, qcp, try nm.of("self_attn.v_proj.weight"), s.kv_width, s.hidden),
            .o = try linear(gpa, e, &stage, &w, &ck, qcp, try nm.of("self_attn.o_proj.weight"), s.hidden, s.q_width),
            .q_norm = try vector(&w, &ck, try nm.of("self_attn.q_norm.weight"), &.{s.head_dim}),
            .k_norm = try vector(&w, &ck, try nm.of("self_attn.k_norm.weight"), &.{s.head_dim}),
            .gate = try linear(gpa, e, &stage, &w, &ck, qcp, try nm.of("mlp.gate_proj.weight"), s.intermediate, s.hidden),
            .up = try linear(gpa, e, &stage, &w, &ck, qcp, try nm.of("mlp.up_proj.weight"), s.intermediate, s.hidden),
            .down = try linear(gpa, e, &stage, &w, &ck, qcp, try nm.of("mlp.down_proj.weight"), s.hidden, s.intermediate),
            .attn_conv = none,
            .attn_base = 0,
            .mlp_conv = none,
            .mlp_base = 0,
        };
        if (!s.dflash2) continue;
        l.attn_conv = try linear(gpa, e, &stage, &w, &ck, qcp, try nm.of("attention_conv.kernel_projection.weight"), s.dynamic, s.hidden);
        l.attn_base = try vector(&w, &ck, try nm.of("attention_conv.base_kernel"), &.{ 2, 2, s.hidden });
        l.mlp_conv = try linear(gpa, e, &stage, &w, &ck, qcp, try nm.of("mlp_conv.kernel_projection.weight"), s.dynamic, s.hidden);
        l.mlp_base = try vector(&w, &ck, try nm.of("mlp_conv.base_kernel"), &.{ 2, 2, s.hidden });
    }
    if (qcp) |c| c.finish(qkey);
    return w;
}

test "bf16 rounding of a quantized group's scale and bias" {
    try std.testing.expectEqual(@as(u16, 0x3f80), toBf16(1.0));
    try std.testing.expectEqual(@as(f32, 1.0), bf16(0x3f80));
    const w: [64]u16 = @splat(0x3f80); // a flat group: scale 0, bias 1, every nibble 0
    const q = try quantize(std.testing.allocator, &w, 1, 64);
    defer {
        std.testing.allocator.free(q.words);
        std.testing.allocator.free(q.scales);
        std.testing.allocator.free(q.biases);
    }
    try std.testing.expectEqual(@as(u16, 0), q.scales[0]);
    try std.testing.expectEqual(@as(u16, 0x3f80), q.biases[0]);
    try std.testing.expectEqual(@as(u32, 0), q.words[0]);
}

test "Qwen DFlash2 scale and bias bf16: today's bits on every zero, subnormal, infinity and tie; a NaN stays NaN" {
    const old = struct {
        /// toBf16 as it was spelled before it was core's bits(): the oracle for every non-NaN input.
        fn wrapped(x: f32) u16 {
            const u: u32 = @bitCast(x);
            const rounding: u32 = 0x7fff + ((u >> 16) & 1);
            return @intCast((u +% rounding) >> 16);
        }

        fn kept(u: u32) !void {
            const v: f32 = @bitCast(u);
            const h = toBf16(v);
            if (!std.math.isNan(v)) return std.testing.expectEqual(wrapped(v), h);
            try std.testing.expect(std.math.isNan(bf16(h)));
            try std.testing.expectEqual(u >> 31, h >> 15);
        }
    };
    for (0..1 << 25) |i| { // sign, exponent 0 or 255, every mantissa
        const top: u32 = if (i & 1 << 23 != 0) 0x7f80_0000 else 0;
        try old.kept(@as(u32, @intCast(i >> 24)) << 31 | top | @as(u32, @intCast(i & 0x7f_ffff)));
    }
    for (0..1 << 16) |hi| for ([_]u32{ 0, 1, 0x7fff, 0x8000, 0x8001, 0xffff }) |lo| try old.kept(@as(u32, @intCast(hi)) << 16 | lo);
    var prng = std.Random.DefaultPrng.init(1863);
    for (0..1 << 22) |_| try old.kept(prng.random().int(u32));
    try std.testing.expectEqual(@as(u16, 0x8000), old.wrapped(@bitCast(@as(u32, 0x7fff8001)))); // the old copy's -0
    try std.testing.expectEqual(@as(u16, 0x0000), old.wrapped(@bitCast(@as(u32, 0xffff8001)))); // and its +0
    for ([_]u32{ 0x7fff8001, 0xffff8001, 0x7fc00000, 0xffffffff, 0x7f800001, 0xff800001, 0x7fbfffff, 0xffa00000 }) |u| try old.kept(u);
}

test "drafter quant cache: actual quantizer bytes survive disk and refused entries fall back" {
    if (@import("builtin").os.tag != .linux) return error.SkipZigTest;
    const t = std.testing;
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();
    var root: [std.fs.max_path_bytes]u8 = undefined;
    const root_len = try tmp.dir.realPath(t.io, &root);
    const path = try std.fmt.allocPrintSentinel(t.allocator, "{s}/tables.bin", .{root[0..root_len]}, 0);
    defer t.allocator.free(path);
    var input: [4 * 128]u16 = undefined;
    for (&input, 0..) |*v, i| v.* = toBf16(@as(f32, @floatFromInt(@as(i32, @intCast(i % 101)) - 50)) / 32);
    const fresh = try quantize(t.allocator, &input, 4, 128);
    defer t.allocator.free(fresh.words);
    defer t.allocator.free(fresh.scales);
    defer t.allocator.free(fresh.biases);
    const parts = [3][]const u8{ std.mem.sliceAsBytes(fresh.words), std.mem.sliceAsBytes(fresh.scales), std.mem.sliceAsBytes(fresh.biases) };
    const key: [32]u8 = @splat(0x63);
    var writer: quant_cache.Cache = .{ .gpa = t.allocator, .path = try t.allocator.dupeSentinel(u8, path, 0), .out = .empty };
    defer writer.deinit();
    writer.record(4, 128, parts);
    writer.finish(key);
    var kept = try quant_cache.Cache.readFile(t.allocator, path, key);
    defer kept.deinit();
    const hit = kept.next(4, 128) orelse return error.TestUnexpectedResult;
    for (parts, hit) |before, after| try t.expectEqualSlices(u8, before, after);
    try t.expect(kept.next(4, 128) == null);
    var shape_miss = try quant_cache.Cache.readFile(t.allocator, path, key);
    defer shape_miss.deinit();
    try t.expect(shape_miss.next(2, 128) == null);
    var other = key;
    other[0] ^= 1;
    try t.expectError(error.NotOurs, quant_cache.Cache.readFile(t.allocator, path, other));
    const file = try tmp.dir.openFile(t.io, "tables.bin", .{ .mode = .read_write });
    defer file.close(t.io);
    try file.writePositionalAll(t.io, &.{0xff}, 90);
    try t.expectError(error.HashMismatch, quant_cache.Cache.readFile(t.allocator, path, key));
    try tmp.dir.writeFile(t.io, .{ .sub_path = "tables.bin", .data = "short" });
    try t.expectError(error.Short, quant_cache.Cache.readFile(t.allocator, path, key));
}

test "drafter quant cache: disabled by default and strict flag values" {
    const env = @import("sys").environment;
    try std.testing.expect(!try env.value(bool, "TF_X_DRAFT_CACHE", null, false));
    try std.testing.expect(try env.value(bool, "TF_X_DRAFT_CACHE", "1", false));
    try std.testing.expectError(error.InvalidEnvironment, env.value(bool, "TF_X_DRAFT_CACHE", "2", false));
}
