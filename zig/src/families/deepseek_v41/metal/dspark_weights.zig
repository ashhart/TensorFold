//! The DSpark drafter's tensors (checkpoint mtp.0 .. mtp.N-1) on Metal: its stages, main_proj and norms, the heads.
const std = @import("std");
const mtl = @import("metal");
const host = @import("dsv41");
const weights = @import("weights.zig");
const x3w = @import("weights_exl3.zig");
const dspark_head = @import("dspark_head.zig");
const admission = @import("load_admission.zig");

const Config = host.config.Config;
const Pack = host.pack.Pack;
const Ref = weights.Ref;

/// What the drafter reads beside its blocks: main_proj (FP8, all taps of a row to the hidden size), the two norms.
pub const Weights = struct {
    a: std.mem.Allocator,
    /// one weights.Layer a stage, layer numbers `layers` ..
    stages: []weights.Layer,
    arena: mtl.Buffer,
    main_proj: weights.Fp8,
    /// `main_proj` as a trellis group; null when the pack keeps the drafter in the release's formats
    main_proj_x3: ?weights.X3Matrix = null,
    /// fp32, as every norm on the device
    main_norm: Ref,
    norm: Ref,
    /// the Markov head's tables bf16 [vocab][rank]: embed (what the previous token selects), head (the candidate's)
    markov_embed: []u16,
    markov_head: []u16,
    /// the confidence head's projection [hidden + rank] widened to fp32, null when the release has none
    conf: ?[]f32,
    /// the drafter's FP8 copy of the vocabulary head (the target's stays bf16), null when the shape has no 32x32 blocks
    head: ?dspark_head.Head,

    pub fn deinit(w: *Weights) void {
        for (w.stages) |*s| s.deinit();
        w.a.free(w.stages);
        w.arena.deinit();
        w.a.free(w.markov_embed);
        w.a.free(w.markov_head);
        if (w.conf) |v| w.a.free(v);
        if (w.head) |*h| h.deinit();
    }

    /// `main_proj`'s K: the trellis group's when an EXL3 pack holds it, else the FP8 projection's.
    pub fn mainProjK(w: *const Weights) u32 {
        if (w.main_proj_x3) |m| return @intCast(m.k);
        return w.main_proj.k;
    }

    /// The host half of the heads as the family's chain takes them.
    pub fn markov(w: *const Weights, c: *const Config) host.dspark.Markov {
        return .{ .w1 = w.markov_embed, .w2 = w.markov_head, .rank = c.dspark_markov_rank, .conf = w.conf };
    }
};

fn blockOf(i: u32, buf: []u8) ![]const u8 {
    return std.fmt.bufPrint(buf, "mtp.{d}", .{i});
}

fn spec(c: *const Config, suffix: []const u8) !host.names.NativeSpec {
    const n = try host.names.dsparkNatives(c);
    for (n.items()) |s| if (std.mem.eql(u8, s.suffix, suffix)) return s;
    return error.BadNativeTensor;
}

/// A bf16 (or fp16, rounded once) table of `count` values from the pack, as bf16 bits.
fn readHalf(a: std.mem.Allocator, io: std.Io, pack: *const Pack, name: []const u8, dims: []const usize) ![]u16 {
    const info = try pack.need(name);
    if (!(info.is(.bf16, dims) or info.is(.f16, dims))) return error.BadNativeTensor;
    var count: usize = 1;
    for (dims) |d| count *= d;
    const out = try a.alloc(u16, count);
    errdefer a.free(out);
    if (info.dtype == .bf16) {
        try pack.read(io, info, .{ .offset = 0, .len = info.nbytes }, std.mem.sliceAsBytes(out));
        return out;
    }
    const raw = try a.alloc(u16, count);
    defer a.free(raw);
    try pack.read(io, info, .{ .offset = 0, .len = info.nbytes }, std.mem.sliceAsBytes(raw));
    for (out, raw) |*o, r| o.* = weights.bf16Round(@floatCast(@as(f16, @bitCast(r))));
    return out;
}

/// The Markov head table `{bl}.markov_head.{name}.weight`, else its `{alias}` sibling, as bf16 bits.
fn readMarkov(a: std.mem.Allocator, io: std.Io, pack: *const Pack, bl: []const u8, name: []const u8, alias: []const u8, dims: []const usize) ![]u16 {
    var buf: [128]u8 = undefined;
    const primary = try std.fmt.bufPrint(&buf, "{s}.markov_head.{s}.weight", .{ bl, name });
    if (pack.has(primary)) return readHalf(a, io, pack, primary, dims);
    const fallback = try std.fmt.bufPrint(&buf, "{s}.markov_head.{s}.weight", .{ bl, alias });
    return readHalf(a, io, pack, fallback, dims);
}

/// The confidence head's projection as fp32 (bf16, fp16 or fp32 in the release), null when absent.
fn readConf(a: std.mem.Allocator, io: std.Io, pack: *const Pack, name: []const u8, n: usize) !?[]f32 {
    const info = pack.get(name) orelse return null;
    var count: usize = 1;
    for (info.dims()) |d| count *= d;
    if (count != n) return error.BadNativeTensor;
    const raw = try a.alloc(u8, @intCast(info.nbytes));
    defer a.free(raw);
    try pack.read(io, info, .{ .offset = 0, .len = info.nbytes }, raw);
    const out = try a.alloc(f32, n);
    errdefer a.free(out);
    for (out, 0..) |*o, i| o.* = switch (info.dtype) {
        .f32 => @bitCast(std.mem.readInt(u32, raw[4 * i ..][0..4], .little)),
        .bf16 => @bitCast(@as(u32, std.mem.readInt(u16, raw[2 * i ..][0..2], .little)) << 16),
        .f16 => @floatCast(@as(f16, @bitCast(std.mem.readInt(u16, raw[2 * i ..][0..2], .little)))),
        else => return error.BadNativeTensor,
    };
    return out;
}

/// Every DSpark block and head of `pack`; the stages are the release's mtp.i in order.
pub fn load(a: std.mem.Allocator, io: std.Io, device: mtl.Device, pack: *const Pack, c: *const Config) !Weights {
    if (c.mtp_layers == 0 or c.dspark_targets.len == 0) return error.NoDspark;
    try admission.checkDrafts(c, true);
    // an EXL3 pack keeps its drafter as trellis groups or unconverted in the release's formats, never as both
    const stored = try admission.drafterFormat(pack, c);
    var w: Weights = undefined;
    w.a = a;
    w.main_proj_x3 = null;
    w.stages = try a.alloc(weights.Layer, c.mtp_layers);
    errdefer a.free(w.stages);
    var made: usize = 0;
    errdefer for (w.stages[0..made]) |*s| s.deinit();
    for (w.stages, 0..) |*s, i| {
        s.* = try weights.loadStored(a, io, device, pack, c, c.layers + @as(u32, @intCast(i)), null, stored, false);
        made = i + 1;
    }
    var l: weights.Loader = .{ .a = a, .pack = pack };
    defer l.items.deinit(a);
    var first: [32]u8 = undefined;
    var last: [32]u8 = undefined;
    var mb: [96]u8 = undefined;
    const b0 = if (stored == .oqh) "language_model.mtp.0" else try blockOf(0, &first);
    const bl = if (stored == .oqh) "language_model.mtp.2" else try blockOf(c.mtp_layers - 1, &last);
    const main_k = @as(u32, @intCast(c.dspark_targets.len)) * c.hidden;
    // main_proj as the drafter is stored: a trellis group, or the release's FP8 projection
    var proj: weights.Fp8Place = undefined;
    var proj3: ?x3w.Placed = null;
    if (stored == .exl3) {
        proj3 = try x3w.group(&l, try std.fmt.bufPrint(&mb, "{s}.{s}", .{ b0, host.names.dspark_main_proj }), main_k, c.hidden);
    } else {
        proj = if (stored == .oqh) try @import("draft_oqh.zig").mainPlace(&l) else try l.fp8(b0, host.names.dspark_main_proj, main_k, c.hidden);
    }
    const mn = try l.native(b0, try spec(c, "main_norm.weight"));
    const nn = try l.native(bl, try spec(c, "norm.weight"));
    const arena = try device.buffer(@max(l.size, 256), mtl.ResourceOptions.shared);
    errdefer arena.deinit();
    try l.fill(io, arena.contents()[0..l.size]);
    w.arena = arena;
    if (proj3) |p| {
        try x3w.checkMarker(p, arena.contents()[0..l.size]);
        w.main_proj_x3 = x3w.matrix(p, arena);
        w.main_proj = .{ .w = .{ .buf = arena }, .s = .{ .buf = arena }, .k = 0, .n = 0 };
    } else {
        w.main_proj = weights.fix(arena, proj);
        w.main_proj.mxfp8 = stored == .oqh;
    }
    w.main_norm = mn.ref(arena);
    w.norm = nn.ref(arena);
    var nb: [96]u8 = undefined;
    const dims = [2]usize{ c.vocab, c.dspark_markov_rank };
    w.markov_embed = try readMarkov(a, io, pack, bl, "embed", "markov_w1", &dims);
    errdefer a.free(w.markov_embed);
    w.markov_head = try readMarkov(a, io, pack, bl, "head", "markov_w2", &dims);
    errdefer a.free(w.markov_head);
    w.conf = try readConf(a, io, pack, try std.fmt.bufPrint(&nb, "{s}.{s}", .{ bl, host.names.dspark_confidence }), c.hidden + c.dspark_markov_rank);
    errdefer if (w.conf) |v| a.free(v);
    w.head = if (stored == .oqh) null else try dspark_head.load(a, io, device, pack, c);
    return w;
}

fn markovPack(a: std.mem.Allocator, tmp: *std.testing.TmpDir, names: [2][]const u8, dtype: []const u8, bits: [4]u16) !Pack {
    const specs = [_]host.pack.Spec{
        .{ .name = names[0], .dtype = dtype, .shape = &.{ 2, 2 } },
        .{ .name = names[1], .dtype = dtype, .shape = &.{ 2, 2 } },
    };
    const img = try host.pack.image(a, &specs);
    const data = 8 + @as(usize, @intCast(std.mem.readInt(u64, img[0..8], .little)));
    for (0..2) |t| for (bits, 0..) |b, i| std.mem.writeInt(u16, img[data + t * 8 + 2 * i ..][0..2], b, .little);
    try tmp.dir.writeFile(std.testing.io, .{ .sub_path = "model.safetensors", .data = img });
    const dir = try tmp.dir.realPathFileAlloc(std.testing.io, ".", a);
    defer a.free(dir);
    return Pack.open(a, std.testing.io, dir);
}

test "markov heads: embed/head names and markov_w1/w2 aliases, with f16 rounded to bf16" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const dims = [2]usize{ 2, 2 };
    const raw = [4]u16{ 0x3f80, 0xbf80, 0x4040, 0xc000 };
    {
        var tmp = std.testing.tmpDir(.{});
        defer tmp.cleanup();
        var p = try markovPack(a, &tmp, .{ "mtp.0.markov_head.embed.weight", "mtp.0.markov_head.head.weight" }, "BF16", raw);
        defer p.deinit();
        const e = try readMarkov(a, std.testing.io, &p, "mtp.0", "embed", "markov_w1", &dims);
        const h = try readMarkov(a, std.testing.io, &p, "mtp.0", "head", "markov_w2", &dims);
        try std.testing.expectEqualSlices(u16, &raw, e);
        try std.testing.expectEqualSlices(u16, &raw, h);
    }
    {
        var tmp = std.testing.tmpDir(.{});
        defer tmp.cleanup();
        const half = [4]u16{ 0x3c00, 0xbc00, 0x3e00, 0x3800 };
        var p = try markovPack(a, &tmp, .{ "mtp.0.markov_head.markov_w1.weight", "mtp.0.markov_head.markov_w2.weight" }, "F16", half);
        defer p.deinit();
        const e = try readMarkov(a, std.testing.io, &p, "mtp.0", "embed", "markov_w1", &dims);
        const h = try readMarkov(a, std.testing.io, &p, "mtp.0", "head", "markov_w2", &dims);
        for (half, 0..) |bits, i| {
            const want = weights.bf16Round(@floatCast(@as(f16, @bitCast(bits))));
            try std.testing.expectEqual(want, e[i]);
            try std.testing.expectEqual(want, h[i]);
        }
    }
}

test {
    _ = dspark_head;
    _ = @import("dspark_exl3_test.zig");
    _ = @import("dspark_mixed_test.zig");
}
