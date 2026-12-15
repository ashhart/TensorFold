//! Inkling 2 Mini TFQ6 routed experts (`moe_L{NN}.tffp6`): detection, validation, descriptors and sizes, host-only.
const std = @import("std");
const tfq3_format = @import("tfq3_format");

pub const format = tfq3_format.tfq6;
pub const layout = tfq3_format.tfq6_moe_layout;
const Meta = *align(1) const format.Tfp6TensorMeta;

/// A layer's shard path, the padded name first; the unpadded spelling is the one the CUDA store also accepts.
pub fn findShard(gpa: std.mem.Allocator, io: std.Io, dir: []const u8, layer: usize) !?[]u8 {
    for ([_]bool{ true, false }) |padded| {
        var buf: [32]u8 = undefined;
        const name = if (padded)
            try std.fmt.bufPrint(&buf, "moe_L{d:0>2}.tffp6", .{layer})
        else
            try std.fmt.bufPrint(&buf, "moe_L{d}.tffp6", .{layer});
        const path = try std.fs.path.join(gpa, &.{ dir, name });
        const stat = std.Io.Dir.cwd().statFile(io, path, .{}) catch |err| {
            gpa.free(path);
            if (err == error.FileNotFound) continue;
            return err;
        };
        if (stat.kind != .file) {
            gpa.free(path);
            return error.InvalidTfq6Shard;
        }
        return path;
    }
    return null;
}

/// False when the layer has no shard; true for a TFP6 v6 header; any other file is refused, never skipped.
pub fn probe(gpa: std.mem.Allocator, io: std.Io, dir: []const u8, layer: usize) !bool {
    const path = (try findShard(gpa, io, dir, layer)) orelse return false;
    defer gpa.free(path);
    const f = try std.Io.Dir.cwd().openFile(io, path, .{});
    defer f.close(io);
    var h: [@sizeOf(format.Tfp6Header)]u8 = undefined;
    if ((try f.readPositionalAll(io, &h, 0)) != h.len) return error.InvalidTfq6Shard;
    const header = std.mem.bytesToValue(format.Tfp6Header, &h);
    if (header.magic != format.magic_tfp6 or header.version != format.format_version) return error.InvalidTfq6Shard;
    return true;
}

/// Whether the checkpoint's experts are TFQ6: no layer has a shard, or every layer does; a partial set is refused.
pub fn scan(gpa: std.mem.Allocator, io: std.Io, dir: []const u8, layers: u32) !bool {
    var held: u32 = 0;
    for (0..layers) |i| held += @intFromBool(try probe(gpa, io, dir, i));
    if (held == 0) return false;
    if (held != layers) return error.MissingTfq6Shard;
    return true;
}

pub const Geometry = struct {
    experts: u32,
    hidden: u32,
    inter: u32,
    topk: u32,

    pub fn check(g: Geometry) !void {
        if (g.experts == 0 or g.experts > 512 or g.topk == 0 or g.topk > g.experts) return error.InvalidTfq6Geometry;
        if (g.hidden == 0 or g.inter == 0 or g.hidden % 128 != 0 or g.inter % 128 != 0) return error.InvalidTfq6Geometry;
    }
};

/// A layer's projections in descriptor order: gate, up, down; each holds `experts` descriptors.
pub const Projection = enum(u32) { gate, up, down };
pub const projections = 3;

/// One projection of one expert as the shared Metal TFQ6 kernels read it (`Tfq6ExpertDesc`).
pub const Desc = extern struct {
    word_off: u64,
    sc_off: u32,
    su_off: u32,
    sv_off: u32,
    rate_x2: u32,
    flags: u32,
    rb_rates_off: u32 = 0,
    rb_woffs_off: u32 = 0,
    pad0: u32 = 0,
};

pub const tile_rows = 16;
/// A bucketed work tile (`Tfq6MoeTile`), the bucket launch (`Tfq6MoeBucketParams`) and a projection (`Tfq6MoeParams`).
pub const Tile = extern struct { expert: u32, offset: u32, count: u32, reserved: u32 };
pub const Bucket = extern struct { rows: u32, top_k: u32, experts: u32, tile_bm: u32 = tile_rows };
pub const Params = extern struct { rows: u32, top_k: u32, n: u32, k: u32, orig_n: u32, orig_k: u32, add_res: u32 = 0, eps: f32 = 0 };
/// The softcapped gate/up launch: the projection, then the checkpoint's two caps.
pub const GuParams = extern struct { p: Params, gate_cap: f32, up_cap: f32, pad: [2]u32 = .{ 0, 0 } };

comptime {
    if (@sizeOf(Desc) != 40 or @sizeOf(Tile) != 16 or @sizeOf(Bucket) != 16 or @sizeOf(Params) != 32 or @sizeOf(GuParams) != 48)
        @compileError("Metal TFQ6 launch ABI changed");
}

/// The A8 kernels take neither row-block rates nor padded widths: anything else is refused by name, not decoded.
pub fn descriptor(m: Meta) !Desc {
    if (!m.hasA8()) return error.Tfq6ExpertNotA8;
    if (m.isMixed()) return error.Tfq6ExpertMixedRate;
    if (m.r != m.origR() or m.c != m.origC()) return error.InvalidTfq6Geometry;
    return .{ .word_off = m.word_off, .sc_off = m.sc_off, .su_off = m.su_off, .sv_off = m.sv_off, .rate_x2 = m.rate_x2, .flags = m.flags };
}

/// A validated layer's views; `bytes` stays borrowed by them.
pub fn open(a: std.mem.Allocator, bytes: []const u8, g: Geometry) !layout.Layer {
    try g.check();
    return layout.read(a, bytes, .{ .experts = g.experts, .hidden = g.hidden, .intermediate = g.inter });
}

/// Descriptors `[projection][expert]` for a layer `open` returned.
pub fn describe(views: layout.Layer, out: []Desc) !void {
    const n = views.routed.len;
    if (out.len != projections * n) return error.InvalidTfq6Geometry;
    for (views.routed, 0..) |e, i| {
        out[@backingInt(Projection.gate) * n + i] = try descriptor(e.gate);
        out[@backingInt(Projection.up) * n + i] = try descriptor(e.up);
        out[@backingInt(Projection.down) * n + i] = try descriptor(e.down);
    }
}

/// Bytes into a layer's descriptor buffer where `p`'s descriptors start.
pub fn descOffset(experts: u32, p: Projection) usize {
    return @as(usize, @backingInt(p)) * experts * @sizeOf(Desc);
}

pub fn descriptorBytes(experts: u32) u64 {
    return @as(u64, projections) * experts * @sizeOf(Desc);
}

/// Tiles the bucket kernel may emit for `rows` rows: full tiles over every pick plus one partial tile per expert.
pub fn routedTiles(rows: u64, g: Geometry) u64 {
    return (rows * g.topk + tile_rows - 1) / tile_rows + g.experts;
}

/// The store's launch scratch at `rows` rows: the tiles and the bucketed pick slots.
pub fn scratchBytes(rows: u64, g: Geometry) u64 {
    return routedTiles(rows, g) * @sizeOf(Tile) + rows * g.topk * @sizeOf(u32);
}

/// What the Metal store holds for `shard_bytes` of mapped shards over `layers`: the maps, descriptors and scratch.
pub fn storeBytes(shard_bytes: u64, layers: u32, rows: u64, g: Geometry) u64 {
    return shard_bytes + @as(u64, layers) * descriptorBytes(g.experts) + scratchBytes(rows, g);
}

/// Sum of every layer's shard size, refusing a missing, short or unaligned file before any map is made.
pub fn shardBytes(gpa: std.mem.Allocator, io: std.Io, dir: []const u8, layers: u32) !u64 {
    var total: u64 = 0;
    for (0..layers) |i| {
        const path = (try findShard(gpa, io, dir, i)) orelse return error.MissingTfq6Shard;
        defer gpa.free(path);
        const stat = try std.Io.Dir.cwd().statFile(io, path, .{});
        if (stat.size < format.align_16k or stat.size % format.align_16k != 0) return error.InvalidTfq6Shard;
        total = try std.math.add(u64, total, stat.size);
    }
    return total;
}

pub fn roundBf16(x: f32) f32 {
    const b: u32 = @bitCast(x);
    if (std.math.isNan(x)) return x;
    const r = b + 0x7fff + ((b >> 16) & 1);
    return @bitCast(r & 0xffff0000);
}

fn cap(x: f32, c: f32) f32 {
    return c * std.math.tanh(x / c);
}

/// The Inkling expert activation the TFQ6 gate/up kernel applies: bf16 inputs, softcapped SwiGLU, one bf16 rounding.
pub fn act(g: f32, u: f32, gate_cap: f32, up_cap: f32) f32 {
    const gate = roundBf16(g);
    const up = roundBf16(u);
    const left = cap(gate, gate_cap) * (1 / (1 + @exp(-gate)));
    return roundBf16(left * cap(up, up_cap));
}

/// One expert at f64 through the format's reference matvec: A8 gate/up, the activation, then A8 down into `out`.
pub fn expertRef(a: std.mem.Allocator, shard: format.Tfp6Shard, e: layout.Expert, x: []const f32, gate_cap: f32, up_cap: f32, out: []f64) !void {
    const inter = e.gate.r;
    const g = try a.alloc(f64, inter);
    defer a.free(g);
    const u = try a.alloc(f64, inter);
    defer a.free(u);
    const h = try a.alloc(f32, inter);
    defer a.free(h);
    try matvec(shard, e.gate, x, g);
    try matvec(shard, e.up, x, u);
    for (h, g, u) |*v, gv, uv| v.* = act(@floatCast(gv), @floatCast(uv), gate_cap, up_cap);
    try matvec(shard, e.down, h, out);
}

pub fn matvec(shard: format.Tfp6Shard, m: Meta, x: []const f32, out: []f64) !void {
    try format.matvecRef(shard.tensorWords(m), shard.tensorScales(m), m.r, m.c, m.rate_x2, shard.tensorSu(m), shard.tensorSv(m), x, m.hasA8(), out);
}
