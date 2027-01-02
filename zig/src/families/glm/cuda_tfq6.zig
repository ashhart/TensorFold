//! Routed experts from TFQ v6 shards (moe_LNN.tffp6) beside a ModelOpt checkpoint, each cut by width to the rank.
const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");
const cfg = @import("config.zig");
const shard = @import("cuda_shard.zig");
const prefill_rows = @import("cuda_state.zig").prefill_rows;
const tfq6 = cuda.tfq3_format.tfq6;

/// A rank's widest expert, the model's width, the experts a row takes, and whether their inputs are FP16.
pub const Shape = struct { width: usize, dims: usize, topk: usize, fp16: bool = false };

/// Where a load finds the shards.
pub const Source = struct { io: std.Io, dir: []const u8 };

/// Whether `dir`'s first MoE layer has a shard and no EXL3 experts; the loader then wants one of every body layer.
pub fn has(gpa: std.mem.Allocator, io: std.Io, dir: []const u8, c: *const cfg.Config) bool {
    return !c.exl3 and c.dense_layers < c.layers and cuda.tfq6.hasMoeLayer(gpa, io, dir, c.dense_layers);
}

/// The kernels, with room for a regular prompt chunk in one launch: cut into several, more of its tiles are part empty.
pub fn kernels(d: *const cuda.Driver, at: Shape) !cuda.tfq6.Kernels {
    var k = try cuda.tfq6.Kernels.load(d);
    errdefer k.unload();
    try k.reserveMoeBatch(batchSlots(at));
    try k.reserveMoe(moeFloats(at));
    return k;
}

/// The slots of a regular prompt chunk, and no fewer than the shared default.
fn batchSlots(at: Shape) usize {
    return @max(cuda.tfq6.moe_rt.default_batch_slots, prefill_rows * at.topk);
}

/// The floats of scratch such a launch takes: its products as FP16, or with each input quantized once.
fn moeFloats(at: Shape) usize {
    const slots = batchSlots(at);
    if (at.fp16) return slots * at.width / 2;
    return @max(slots * at.width, cuda.tfq6.moe_plan.aheadBytes(slots, at.width, at.dims) / 4);
}

/// Layer `i`'s shard. Null for an MTP layer (index `layers`) without one: it keeps the safetensors' experts.
fn shardOf(gpa: std.mem.Allocator, from: Source, i: u32, layers: u32) !?[]u8 {
    if (try cuda.tfq6.findMoeShard(gpa, from.io, from.dir, i)) |path| return path;
    return if (i == layers) null else error.MissingTfq6Shard;
}

/// A shard's file: each tensor's words read past the page cache, unless TF_LOAD_DIRECT=0.
const Words = struct {
    f: core.direct_io.File,
    at: u64, // the file's first weight

    fn open(gpa: std.mem.Allocator, path: []const u8, at: u64) !Words {
        const name = try gpa.dupeSentinel(u8, path, 0);
        defer gpa.free(name);
        return .{ .f = try (if (core.direct_io.enabled()) core.direct_io.File.open(name) else core.direct_io.File.openBuffered(name)), .at = at };
    }

    pub fn room(_: Words, bytes: usize) usize {
        return bytes + 2 * core.direct_io.alignment;
    }

    pub fn words(w: Words, buf: core.direct_io.Buffer, m: *align(1) const tfq6.Tfp6TensorMeta) ![]const u8 {
        return w.f.read(buf, w.at + m.word_off * 4, @intCast(m.word_count * 4));
    }
};

/// The shard at `path` cut to the rank's width: `readers` threads read its words, a map gives the rest.
pub fn upload(gpa: std.mem.Allocator, io: std.Io, d: *const cuda.Driver, path: []const u8, c: *const cfg.Config, cut: shard.Span, readers: usize) !cuda.tfq6.OwnedMoeLayer {
    var f = try std.Io.Dir.cwd().openFile(io, path, .{});
    defer f.close(io);
    const len = std.math.cast(usize, (try f.stat(io)).size) orelse return error.InvalidTfq6Shard;
    if (len == 0) return error.InvalidTfq6Shard; // a map of no bytes fails without a name
    var map = try std.Io.File.MemoryMap.create(io, f, .{ .len = len, .protection = .{ .read = true, .write = false }, .populate = false });
    defer map.destroy(io);
    const p = try tfq6.validateTfp6Layout(map.memory); // each tensor's words are checked as they are read
    var words = try Words.open(gpa, path, p.header.off_weights);
    defer words.f.close();
    return cuda.tfq6.moe_width.uploadFrom(gpa, d, path, p, words, readers, @intCast(c.experts), c.hidden, c.moe_inter, @intCast(cut.lo), @intCast(cut.len()));
}

/// The layer as `c` runs it: GLM-5.4's experts take floating-point inputs, also from a shard marked A8.
fn admitted(layer: cuda.tfq6.MoeLayer, c: *const cfg.Config) cuda.tfq6.MoeLayer {
    var l = layer;
    if (c.loop.body > 0) l.prefers_a8 = false;
    l.fp16 = halves(c);
    return l;
}

/// Whether `c`'s experts round their turned inputs to FP16: beside GLM-5.4's MXFP8 release, not its BF16 one.
pub fn halves(c: *const cfg.Config) bool {
    return c.loop.body > 0 and c.loop.mxfp8;
}

/// Layer `i`'s experts at the rank's width `cut`; null without a source, or for an MTP layer that keeps its own.
pub fn load(L: anytype, i: u32, cut: shard.Span) !?cuda.tfq6.MoeLayer {
    const from: Source = L.tfq6 orelse return null;
    const c = &L.w.config;
    const path = (shardOf(L.gpa, from, i, c.layers) catch |e| {
        std.log.err("layer {d}: {t}: no moe_L{d:0>2}.tffp6 in {s}, whose first MoE layer has one", .{ i, e, i, from.dir });
        return e;
    }) orelse return null;
    defer L.gpa.free(path);
    const own = try upload(L.gpa, from.io, L.d, path, c, cut, try @import("cuda_load_pack.zig").setting());
    const layer = admitted(own.layer, c);
    var kept: usize = 0;
    var parts = [_]?cuda.DeviceBuffer{ own.words, own.scales, own.metas, own.su_sv };
    errdefer for (parts[kept..]) |*p| if (p.*) |*b| b.free();
    const keep = @import("cuda_upload_owner.zig").keep;
    inline for (.{ "words", "scales", "metas", "su_sv" }, 0..) |name, j| if (parts[j]) |b| {
        kept = j + 1; // keep frees its buffer itself when it fails
        _ = try keep(L, b, "layers.{d}.moe.tfq6." ++ name, .{i});
    };
    return layer;
}

test "GLM TFQ6: a prompt launch quantizes its inputs once at every rank's width" {
    const plan = cuda.tfq6.moe_plan;
    for ([_]usize{ 4096, 6144 }) |dims| for ([_]usize{ 2048, 1024, 768, 512, 256 }) |width| { // 768: the widest of three ranks
        const l: cuda.tfq6.MoeLayer = .{ .words = 1, .scales = 1, .su_sv = 1, .metas = 1, .dims = @intCast(dims), .inter = @intCast(width), .experts = 256, .has_gate = true, .prefers_a8 = true };
        for ([_]u32{ 1, 2, 8 }) |topk| { // one pick a row: the shared default's room takes 4,096 rows
            const at: Shape = .{ .width = width, .dims = dims, .topk = topk };
            for ([_]usize{ 17, 64, 512, prefill_rows, cuda.tfq6.moe_rt.default_batch_slots / topk }) |take| try std.testing.expectEqual(plan.MoeDispatchKind.a8_32_pre, plan.planMoeDispatch(l, take, topk, moeFloats(at) * 4, true, true).kind);
        }
    };
}

test "GLM TFQ6: GLM-5.4's experts run on FP16 inputs beside its MXFP8 release, on BF16 ones beside the other; GLM-5.3's as marked" {
    const marked: cuda.tfq6.MoeLayer = .{ .words = 1, .scales = 1, .su_sv = 1, .metas = 1, .dims = 6144, .inter = 768, .experts = 256, .has_gate = true, .prefers_a8 = true };
    const full = admitted(marked, &.{ .dsa = true });
    try std.testing.expect(full.prefers_a8 and !full.fp16);
    var c: cfg.Config = .{ .dsa = true, .loop = .{ .prelude = 26, .body = 28, .coda = 24 } };
    const as_main = admitted(marked, &c);
    try std.testing.expect(!as_main.fp16 and !as_main.prefers_a8);
    c.loop.mxfp8 = true;
    const l = admitted(marked, &c);
    try std.testing.expect(l.fp16 and !l.prefers_a8 and halves(&c));
    const at: Shape = .{ .width = l.inter, .dims = l.dims, .topk = 8, .fp16 = true };
    try std.testing.expectEqual(prefill_rows * 8 * 768 / 2, moeFloats(at)); // 24 MiB
    try std.testing.expect(batchSlots(at) / 8 >= prefill_rows);
}

test "GLM TFQ6: a tensor's words come from its place in the file, wherever that starts, and a file that ends early is refused" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    var bytes: [5 * core.direct_io.alignment + 4]u8 = undefined;
    var prng = std.Random.DefaultPrng.init(6);
    prng.random().bytes(&bytes);
    try tmp.dir.writeFile(io, .{ .sub_path = "moe_L03.tffp6", .data = &bytes });
    var buf: [128]u8 = undefined;
    const path = try std.fmt.bufPrint(&buf, ".zig-cache/tmp/{s}/moe_L03.tffp6", .{tmp.sub_path});
    var w = try Words.open(gpa, path, core.direct_io.alignment);
    defer w.f.close();
    var m = std.mem.zeroes(tfq6.Tfp6TensorMeta);
    for ([_][2]u64{ .{ 0, 1 }, .{ 7, 1024 }, .{ 1023, 2 }, .{ 1, 4 * core.direct_io.alignment / 4 } }) |at| {
        m.word_off = at[0];
        m.word_count = at[1];
        const n: usize = @intCast(m.word_count * 4);
        const room = try gpa.alignedAlloc(u8, .fromByteUnits(core.direct_io.alignment), w.room(n));
        defer gpa.free(room);
        try std.testing.expectEqualSlices(u8, bytes[@intCast(w.at + m.word_off * 4)..][0..n], try w.words(room, &m));
        m.word_off = (bytes.len - w.at) / 4 - m.word_count + 1; // one word past the end
        try std.testing.expectError(error.EndOfFile, w.words(room, &m));
    }
}

test "GLM TFQ6: shards are found by the first MoE layer, and a body layer without one is refused by name" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    var buf: [128]u8 = undefined;
    const dir = try std.fmt.bufPrint(&buf, ".zig-cache/tmp/{s}", .{tmp.sub_path});
    const c: cfg.Config = .{ .layers = 5, .dense_layers = 3 };
    try std.testing.expect(!has(gpa, io, dir, &c));
    try tmp.dir.writeFile(io, .{ .sub_path = "moe_L04.tffp6", .data = "" });
    try std.testing.expect(!has(gpa, io, dir, &c));
    try tmp.dir.writeFile(io, .{ .sub_path = "moe_L03.tffp6", .data = "" });
    try std.testing.expect(has(gpa, io, dir, &c));
    var x3 = c;
    x3.exl3 = true;
    try std.testing.expect(!has(gpa, io, dir, &x3)); // a stray shard beside EXL3 experts
    const from: Source = .{ .io = io, .dir = dir };
    const path = (try shardOf(gpa, from, 4, c.layers)).?;
    defer gpa.free(path);
    try std.testing.expect(std.mem.endsWith(u8, path, "moe_L04.tffp6"));
    try std.testing.expectEqual(null, try shardOf(gpa, from, 5, c.layers)); // the MTP layer
    const W = struct { config: cfg.Config, buffers: std.ArrayList(cuda.DeviceBuffer) = .empty, named: std.ArrayList(struct { name: []u8, ptr: u64, len: usize }) = .empty };
    var L: struct { gpa: std.mem.Allocator, tfq6: ?Source, w: W, d: *const cuda.Driver } = .{ .gpa = gpa, .tfq6 = from, .w = .{ .config = c }, .d = undefined };
    try std.testing.expectError(error.InvalidTfq6Shard, load(&L, 4, .{ .lo = 0, .hi = 768 })); // no bytes in it
    try tmp.dir.deleteFile(io, "moe_L04.tffp6");
    try std.testing.expectError(error.MissingTfq6Shard, shardOf(gpa, from, 4, c.layers));
}
