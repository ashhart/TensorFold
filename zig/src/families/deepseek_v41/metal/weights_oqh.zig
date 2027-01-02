//! oQh v2: validate and bind the text backbone without expanding trellises or touching SSD Engram tables.
const std = @import("std");
const host = @import("dsv41");
const mtl = @import("metal");
const weights = @import("weights.zig");
const Config = host.config.Config;
const Loader = weights.Loader;
const Place = weights.Place;
const Info = host.pack.Info;

fn tensor(l: *Loader, prefix: []const u8, suffix: []const u8, dtype: host.pack.DType, dims: []const usize) !Info {
    const name = try std.fmt.bufPrint(&l.buf, "{s}.{s}", .{ prefix, suffix });
    const info = try l.pack.need(name);
    if (!info.is(dtype, dims)) return error.BadProjectionShape;
    return info;
}

const Matrix = struct {
    words: Place,
    rscale: Place,
    isign: Place,
    osign: Place,
    k: u32,
    n: u32,
    w: u32,
    rot: u32,
    shared_isign: bool,

    fn bind(p: Matrix, a: mtl.Buffer) weights.OqhMatrix {
        return .{ .words = p.words.ref(a), .rscale = p.rscale.ref(a), .isign = p.isign.ref(a), .osign = p.osign.ref(a), .k = p.k, .n = p.n, .w = p.w, .rot = p.rot, .shared_isign = p.shared_isign };
    }

    fn dense(p: Matrix, a: mtl.Buffer) weights.Fp8 {
        return .{ .w = p.words.ref(a), .s = p.rscale.ref(a), .k = p.k, .n = p.n, .oqh = p.bind(a) };
    }
};

const Builder = struct {
    l: *Loader,
    block: []const u8,

    fn matrix(b: Builder, suffix: []const u8, k: u32, n: u32, experts: u32, w: u32, shared: bool) !Matrix {
        var buf: [128]u8 = undefined;
        const prefix = try std.fmt.bufPrint(&buf, "{s}.{s}", .{ b.block, suffix });
        if (k == 0 or k % 256 != 0 or n == 0 or n % 128 != 0) return error.BadProjectionShape;
        if (experts == 0 and w != 48 or experts != 0 and w != 16 and w != 20 and w != 24) return error.UnsupportedProjection;
        const rot = @min(k & (0 -% k), 4096);
        const skip: usize = @intFromBool(experts == 0);
        const words = [_]usize{ experts, n, k / 256 * w };
        const scales = [_]usize{ experts, n };
        const input = [_]usize{ experts, k / rot, rot / 32 };
        const output = [_]usize{ experts, n / 128, 4 };
        const l = b.l;
        return .{
            .words = try l.add(try tensor(l, prefix, "tq_words", .u32, words[skip..]), .raw, 16),
            .rscale = try l.add(try tensor(l, prefix, "tq_rscale", .f32, scales[skip..]), .raw, 4),
            .isign = try l.add(try tensor(l, prefix, "tq_isign", .u32, input[if (shared) @as(usize, 1) else skip..]), .raw, 4),
            .osign = try l.add(try tensor(l, prefix, "tq_osign", .u32, output[skip..]), .raw, 4),
            .k = k,
            .n = n,
            .w = w,
            .rot = rot,
            .shared_isign = shared,
        };
    }

    fn dense(b: Builder, suffix: []const u8, k: u32, n: u32) !Matrix {
        return b.matrix(suffix, k, n, 0, 48, false);
    }

    fn affine(b: Builder, suffix: []const u8, k: u32, n: u32) !Affine {
        var buf: [128]u8 = undefined;
        const prefix = try std.fmt.bufPrint(&buf, "{s}.{s}", .{ b.block, suffix });
        const l = b.l;
        if (k == 0 or n == 0 or k % 64 != 0) return error.BadProjectionShape;
        const elems = try std.math.mul(usize, k, n);
        const off = try weights.reserve(&l.size, try std.math.mul(usize, elems, 2));
        return .{
            .codes = try tensor(l, prefix, "weight", .u32, &.{ n, k / 4 }),
            .scales = try tensor(l, prefix, "scales", .bf16, &.{ n, k / 64 }),
            .biases = try tensor(l, prefix, "biases", .bf16, &.{ n, k / 64 }),
            .dest = .{ .off = off },
        };
    }
};

fn expand(dst: []u16, codes: []const u8, scales: []const u16, biases: []const u16) void {
    for (scales, biases, 0..) |s, b, i| {
        const scale: f32 = @bitCast(@as(u32, s) << 16);
        const bias: f32 = @bitCast(@as(u32, b) << 16);
        for (codes[64 * i ..][0..64], dst[64 * i ..][0..64]) |code, *v| v.* = weights.bf16Round(@as(f32, @floatFromInt(code)) * scale + bias);
    }
}

const Affine = struct {
    codes: Info,
    scales: Info,
    biases: Info,
    dest: Place,

    fn fill(p: Affine, l: *Loader, io: std.Io, a: mtl.Buffer) !void {
        const n: usize = @intCast(p.codes.nbytes);
        const temp = try l.a.alloc(u16, n / 2 + 2 * (n / 64));
        defer l.a.free(temp);
        const codes = std.mem.sliceAsBytes(temp[0 .. n / 2]);
        const scales = temp[n / 2 ..][0 .. n / 64];
        const biases = temp[n / 2 + n / 64 ..];
        inline for (.{ p.codes, p.scales, p.biases }, .{ codes, std.mem.sliceAsBytes(scales), std.mem.sliceAsBytes(biases) }) |info, out| try l.pack.read(io, info, .{ .offset = 0, .len = info.nbytes }, out);
        expand(a.slice(u16, a.length() / 2)[p.dest.off / 2 ..][0..n], codes, scales, biases);
    }
};

const Places = struct {
    wq_a: Matrix,
    wq_b: Matrix,
    wkv: Matrix,
    wo_a: Place,
    wo_b: Matrix,
    shared: [3]Matrix,
    experts: [2]Matrix,
    ix_wk: ?Matrix = null,
    ix_wq_b: ?Matrix = null,
    ix_wp: ?Affine = null,
    comp_wkv: ?Affine = null,
    comp_wgate: ?Affine = null,
    engram: ?weights.Fp8Place = null,
};

fn place(l: *Loader, c: *const Config, id: u32, off: *[24]Place) !Places {
    if (id >= c.layers) return error.DsparkOnOqh;
    // Mixed byte alignment within one shard would wire both the whole shard and copies of its largest tensors.
    l.map = null;
    var buf: [64]u8 = undefined;
    const block = try std.fmt.bufPrint(&buf, "language_model.layers.{d}", .{id});
    const b: Builder = .{ .l = l, .block = block };
    const h = c.hidden;
    const e = c.expert_width;
    const w = c.oqh_words[id];
    var p: Places = .{
        .wq_a = try b.dense("attn.wq_a", h, c.q_lora),
        .wq_b = try b.dense("attn.wq_b", c.q_lora, c.heads * c.head_dim),
        .wkv = try b.dense("attn.wkv", h, c.head_dim),
        .wo_a = try l.add(try tensor(l, block, "attn.wo_a.weight", .bf16, &.{ c.o_groups * c.o_lora, c.heads / c.o_groups * c.head_dim }), .raw, 16),
        .wo_b = try b.dense("attn.wo_b", c.o_groups * c.o_lora, h),
        .shared = .{ try b.dense("ffn.shared_experts.w1", h, e), try b.dense("ffn.shared_experts.w2", e, h), try b.dense("ffn.shared_experts.w3", h, e) },
        .experts = .{ try b.matrix("ffn.experts.gate_up_proj", h, 2 * e, c.experts, w, true), try b.matrix("ffn.experts.down_proj", e, h, c.experts, w, false) },
    };
    if (c.isKvSource(id)) {
        p.comp_wkv = try b.affine("attn.compressor.wkv", h, c.head_dim);
        if (c.compressRatio(id) > 1) p.comp_wgate = try b.affine("attn.compressor.wgate", h, c.head_dim);
        p.ix_wk = try b.dense("attn.indexer.wk", c.head_dim, c.index_dim);
    }
    if (c.isIndexSource(id)) p.ix_wq_b = try b.dense("attn.indexer.wq_b", c.q_lora, c.index_heads * c.index_dim);
    if (c.isEngram(id)) {
        const k = c.hashCols() * c.engram_head_dim;
        const n = (c.hc_mult + 1) * h;
        p.engram = .{ .w = try l.add(try tensor(l, block, "engram.wkv.weight", .u32, &.{ n, k / 4 }), .raw, 16), .s = try l.add(try tensor(l, block, "engram.wkv.scales", .u8, &.{ n, k / 32 }), .raw, 8), .k = k, .n = n };
    }
    const nat = try host.names.blockNatives(c, id);
    for (nat.items(), 0..) |spec, i| {
        if (std.mem.eql(u8, spec.suffix, "attn.indexer.weights_proj.weight")) {
            p.ix_wp = try b.affine("attn.indexer.weights_proj", h, c.index_heads);
            off[i] = p.ix_wp.?.dest;
        } else off[i] = try l.native(block, spec);
    }
    return p;
}

fn top(l: *Loader, c: *const Config) ![3]Place {
    l.map = null;
    const prefix = "language_model";
    return .{
        try l.add(try tensor(l, prefix, "embed.weight", .bf16, &.{ c.vocab, c.hidden }), .raw, 16),
        try l.add(try tensor(l, prefix, "head.weight", .bf16, &.{ c.vocab, c.hidden }), .raw, 16),
        try l.add(try tensor(l, prefix, "norm.weight", .bf16, &.{c.hidden}), .f32, 8),
    };
}

/// Fail before allocating the first layer if any later projection or auxiliary tensor disagrees with the manifest.
pub fn validate(a: std.mem.Allocator, pack: *const host.pack.Pack, c: *const Config, first: u32) !usize {
    // Config.readBound checks the release before boot overrides the DSpark block.
    try c.validate();
    if (first >= c.layers) return error.LayerOrder;
    var l: Loader = .{ .a = a, .pack = pack };
    defer l.items.deinit(a);
    var off: [24]Place = undefined;
    for (first..c.layers) |id| _ = try place(&l, c, @intCast(id), &off);
    _ = try top(&l, c);
    return l.size;
}

pub fn loadTop(l: *Loader, io: std.Io, device: mtl.Device, c: *const Config) !weights.Top {
    const t = try top(l, c);
    const a = try device.buffer(l.size, mtl.ResourceOptions.shared_untracked);
    errdefer a.deinit();
    try l.fill(io, a.contents()[0..l.size]);
    return .{ .arena = a, .embed = t[0].ref(a), .head = t[1].ref(a), .norm = t[2].ref(a) };
}

pub fn load(w: *weights.Layer, l: *Loader, io: std.Io, device: mtl.Device, c: *const Config, id: u32, off: *[24]Place) !void {
    const p = try place(l, c, id, off);
    const a = try device.buffer(l.size, mtl.ResourceOptions.shared_untracked);
    errdefer a.deinit();
    try l.fill(io, a.contents()[0..l.size]);
    for ([_]?Affine{ p.ix_wp, p.comp_wkv, p.comp_wgate }) |opt| if (opt) |v| try v.fill(l, io, a);
    w.table = try device.buffer(256, mtl.ResourceOptions.shared_untracked);
    w.arena = a;
    w.setBacking(a, l);
    inline for (.{ "wq_a", "wq_b", "wkv", "wo_b" }) |key| @field(w, key) = @field(p, key).dense(a);
    w.wo_a_bf16 = p.wo_a.ref(a);
    w.wo_a = .{ .w = p.wo_a.ref(a), .s = .{ .buf = a }, .k = c.heads / c.o_groups * c.head_dim, .n = c.o_groups * c.o_lora };
    for (&w.shared, p.shared) |*s, v| s.* = v.dense(a);
    w.oqh_experts = .{ p.experts[0].bind(a), p.experts[1].bind(a) };
    w.ix_wk_oqh = if (p.ix_wk) |v| v.bind(a) else null;
    w.ix_wq_b = if (p.ix_wq_b) |v| v.dense(a) else null;
    w.ix_wk = null;
    w.ix_wp = null;
    w.comp_norm = null;
    w.ix_k_norm = null;
    w.comp_wkv = if (p.comp_wkv) |v| v.dest.ref(a) else null;
    w.comp_wgate = if (p.comp_wgate) |v| v.dest.ref(a) else null;
    w.engram = null;
    if (p.engram) |v| {
        var mx = weights.fix(a, v);
        mx.mxfp8 = true;
        w.engram = .{ .wkv = mx, .q = undefined, .k = undefined };
    }
}

test "oqh packed gate-up binds shared signs and refuses another bit width or expert sign axis" {
    const t = std.testing;
    const prefix = "language_model.layers.1.ffn.experts.gate_up_proj";
    var p = host.pack.Pack.init(t.allocator);
    defer p.deinit();
    const image = try host.pack.headerOnly(t.allocator, &.{
        .{ .name = prefix ++ ".tq_words", .dtype = "U32", .shape = &.{ 384, 4608, 400 } },
        .{ .name = prefix ++ ".tq_rscale", .dtype = "F32", .shape = &.{ 384, 4608 } },
        .{ .name = prefix ++ ".tq_isign", .dtype = "U32", .shape = &.{ 5, 32 } },
        .{ .name = prefix ++ ".tq_osign", .dtype = "U32", .shape = &.{ 384, 36, 4 } },
    });
    defer t.allocator.free(image);
    try p.addHeaderDump("gate.safetensors", image);
    var l: Loader = .{ .a = t.allocator, .pack = &p };
    defer l.items.deinit(t.allocator);
    const b: Builder = .{ .l = &l, .block = "language_model.layers.1" };
    const key = "ffn.experts.gate_up_proj";
    const v = try b.matrix(key, 5120, 4608, 384, 20, true);
    try t.expectEqual(1024, v.rot);
    try t.expect(v.shared_isign and v.w == 20);
    try t.expectEqual(0, v.words.off);
    try t.expectEqual(384 * 4608 * 400 * 4, v.rscale.off);
    try t.expectEqual(std.mem.alignForward(usize, 5 * 32 * 4, 256), v.osign.off - v.isign.off);
    try t.expectError(error.BadProjectionShape, b.matrix(key, 5120, 4608, 384, 24, true));
    try t.expectError(error.BadProjectionShape, b.matrix(key, 5120, 4608, 384, 20, false));
}

test "oqh affine dequantization preserves byte order and changes scale and bias at 64" {
    var codes: [128]u8 = @splat(0);
    codes[1] = 3;
    codes[63] = 255;
    codes[64] = 2;
    var out: [128]u16 = undefined;
    expand(&out, &codes, &.{ 0x3f80, 0x4000 }, &.{ 0xbf80, 0x3f80 });
    try std.testing.expectEqualSlices(u16, &.{ 0xbf80, 0x4000, 0x437e, 0x40a0, 0x3f80 }, &.{ out[0], out[1], out[63], out[64], out[65] });
}
