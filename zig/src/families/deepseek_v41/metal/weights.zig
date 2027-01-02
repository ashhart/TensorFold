//! A layer's tensors and the model's embed, norm and head from the release's or an EXL3 pack into Metal buffers.
const std = @import("std");
const mtl = @import("metal");
const host = @import("dsv41");
const glue = @import("glue.zig");
const experts = @import("experts.zig");
const mapped = @import("mapped.zig");
const x3w = @import("weights_exl3.zig");
pub const oqh_weights = @import("weights_oqh.zig");
const tfq6w = @import("weights_tfq6.zig");
const sources = @import("kernel_sources");
pub const Tfq6Desc = tfq6w.ExpertDesc;

const Config = host.config.Config;
const Pack = host.pack.Pack;
const Info = host.pack.Info;
const names = host.names;
const projection = host.projection;

pub const Ref = glue.Ref;
pub const Map = mapped.Map;
pub const X3 = x3w.Layer;
pub const X3Matrix = x3w.Matrix;

/// Kernel load widths: dense FP8 weights are read as uint4, every other raw tensor as uint2 at most.
const align_fp8: u32 = 16;
const align_raw: u32 = 8;
/// Distinct buffers one layer's addresses and Refs may span (its arena and the mapped shards it touches).
pub const max_backing = 8;
/// Distinct mapped shard buffers one layer may read while keeping slot 0 for its arena.
pub const max_shard_backing = max_backing - 1;

/// Dense projection: block FP8 unless tagged as MXFP8 (per-row scales) or an oQh trellis.
pub const Fp8 = struct { w: Ref, s: Ref, k: u32, n: u32, oqh: ?OqhMatrix = null, mxfp8: bool = false };

pub const OqhMatrix = struct {
    words: Ref,
    rscale: Ref,
    isign: Ref,
    osign: Ref,
    k: u32,
    n: u32,
    w: u32,
    rot: u32,
    shared_isign: bool = false,
};

/// A dense bf16 projection `{block}.{suffix}.weight` [n][k], its f16 source rounded once at fill.
pub const DenseHalf = struct { w: Ref, k: u32, n: u32 };

/// A named dense FP8 projection of one layer for timing runs.
pub const NamedFp8 = struct { name: []const u8, w: Fp8 };

/// An Engram layer's GPU half: wkv FP8 or a dense bf16 fallback, q_weight and k_weight [hc][hidden] bf16.
pub const Engram = struct { wkv: Fp8, wkv_bf16: ?DenseHalf = null, q: Ref, k: Ref };

/// How a tensor is stored: as read, widened to fp32, rounded to bf16, or narrowed to bf16 only where no bit is lost.
pub const Into = enum { raw, f32, bf16, bf16_exact };
const Item = struct { info: Info, into: Into, at: usize };

/// Where a tensor lands: in a mapped shard's own buffer (zero-copy), or at `off` in the layer's arena (buf null).
pub const Place = struct {
    buf: ?mtl.Buffer = null,
    off: usize,

    pub fn ref(p: Place, arena: mtl.Buffer) Ref {
        return .{ .buf = p.buf orelse arena, .off = p.off };
    }

    fn addr(p: Place, arena: mtl.Buffer) u64 {
        return (p.buf orelse arena).gpuAddress() + p.off;
    }
};
pub const Fp8Place = struct { w: Place, s: Place, k: u32, n: u32 };

pub fn bf16Round(v: f32) u16 {
    const b: u32 = @bitCast(v);
    if (std.math.isNan(v)) return 0x7fc0;
    return @truncate((b + 0x7fff + ((b >> 16) & 1)) >> 16);
}

/// The forward's names for a layer's tensors, in the order weights.Layer holds them.
pub const Layer = struct {
    arena: mtl.Buffer,
    table: mtl.Buffer,
    layer: u32,
    attn_norm: Ref,
    ffn_norm: Ref,
    q_norm: Ref,
    kv_norm: Ref,
    hc_attn: [3]Ref,
    hc_ffn: [3]Ref,
    sink: Ref,
    wq_a: Fp8,
    wkv: Fp8,
    wq_b: Fp8,
    wo_a: Fp8,
    wo_b: Fp8,
    /// the compressor's wkv and wgate and the indexer's wk: bf16 [n][k] in the release
    comp_wkv: ?Ref = null,
    comp_wgate: ?Ref = null,
    comp_norm: ?Ref = null,
    ix_wk: ?Ref = null,
    ix_k_norm: ?Ref = null,
    ix_wq_b: ?Fp8 = null,
    ix_wp: ?Ref = null,
    gate_w: Ref,
    gate_b: Ref,
    non_bos_bias: ?mtl.Buffer = null,
    /// the image rows' routing bias (`ffn.gate.bias_vl`), set when the vision tower is loaded; null: text only
    gate_bvl: ?Ref = null,
    shared: [3]Fp8,
    engram: ?Engram = null,
    /// an EXL3 pack's trellises, read in place of the FP8 fields above (left empty); null for the release's format
    x3: ?x3w.Layer = null,
    /// optional zero-copy TFQ (`moe_L{ll}.tffp6`) routed expert shard replacing MXFP4 on backbone layers
    tfq6: ?tfq6w.Layer = null,
    oqh_experts: ?[2]OqhMatrix = null,
    wo_a_bf16: ?Ref = null,
    ix_wk_oqh: ?OqhMatrix = null,

    /// the arena, then each mapped shard buffer a tensor of this layer lives in
    back: [max_backing]mtl.Buffer = undefined,
    nback: u8 = 0,

    /// The arena and table are the layer's own; mapped shards belong to their `Map`.
    pub fn deinit(l: *Layer) void {
        if (l.tfq6) |*t| t.deinit();
        if (l.non_bos_bias) |b| b.deinit();
        l.arena.deinit();
        l.table.deinit();
    }

    /// Record the layer's arena and the mapped shards noted by `l` without exceeding `max_backing`.
    pub fn setBacking(w: *Layer, arena: mtl.Buffer, l: *const Loader) void {
        std.debug.assert(l.nback <= max_shard_backing);
        w.back[0] = arena;
        @memcpy(w.back[1 .. 1 + l.nback], l.back[0..l.nback]);
        w.nback = l.nback + 1;
    }

    /// The buffers a launch reads through addresses (the expert table points into them).
    pub fn backing(l: *const Layer) []const mtl.Buffer {
        return l.back[0..l.nback];
    }

    /// The bytes behind a GPU address of one of this layer's backing buffers.
    pub fn bytesAt(l: *const Layer, addr: u64) [*]const u8 {
        for (l.backing()) |b| {
            const base = b.gpuAddress();
            if (addr >= base and addr - base < b.length()) return b.contents() + (addr - base);
        }
        unreachable;
    }

    /// Dense FP8 projections timed per layer; appends `ix_wq_b` only when present.
    pub fn fp8ProjectionShapes(l: *const Layer, out: *[7]NamedFp8) []const NamedFp8 {
        out[0..6].* = .{
            .{ .name = "wq_a", .w = l.wq_a },
            .{ .name = "wkv", .w = l.wkv },
            .{ .name = "wq_b", .w = l.wq_b },
            .{ .name = "wo_b", .w = l.wo_b },
            .{ .name = "shared w1", .w = l.shared[0] },
            .{ .name = "shared w2", .w = l.shared[1] },
        };
        if (l.ix_wq_b) |ix| {
            out[6] = .{ .name = "ix_wq_b", .w = ix };
            return out[0..7];
        }
        return out[0..6];
    }
};

/// Tensors queued by name, then read into one arena in a single pass (`fill`).
pub fn reserve(size: *usize, bytes: usize) !usize {
    const off = (try std.math.add(usize, size.*, 255)) & ~@as(usize, 255);
    size.* = try std.math.add(usize, off, bytes);
    return off;
}

pub const Loader = struct {
    a: std.mem.Allocator,
    pack: *const Pack,
    map: ?*Map = null,
    items: std.ArrayList(Item) = .empty,
    size: usize = 0,
    buf: [256]u8 = undefined,
    back: [max_shard_backing]mtl.Buffer = undefined,
    nback: u8 = 0,

    /// A mapped shard buffer this layer reads, once.
    pub fn note(l: *Loader, b: mtl.Buffer) !void {
        for (l.back[0..l.nback]) |x| if (x.id == b.id) return;
        if (l.nback == max_shard_backing) return error.TooManyBackingBuffers;
        l.back[l.nback] = b;
        l.nback += 1;
    }

    /// Bytes as stored go to a mapped shard when the map is on and `al` divides the tensor's file offset.
    pub fn add(l: *Loader, info: Info, into: Into, al: u32) !Place {
        if (into == .raw) if (l.map) |m| if (try m.place(info, al)) |p| {
            try l.note(p.buf);
            return .{ .buf = p.buf, .off = p.off };
        };
        const n = std.math.cast(usize, info.nbytes) orelse return error.Overflow;
        const bytes = switch (into) {
            .raw => n,
            .f32 => try std.math.mul(usize, n / info.dtype.size(), 4),
            .bf16, .bf16_exact => try std.math.mul(usize, n / info.dtype.size(), 2),
        };
        const off = try reserve(&l.size, bytes);
        try l.items.append(l.a, .{ .info = info, .into = into, .at = off });
        return .{ .off = off };
    }

    pub fn native(l: *Loader, block: []const u8, spec: names.NativeSpec) !Place {
        const name = try std.fmt.bufPrint(&l.buf, "{s}.{s}", .{ block, spec.suffix });
        const info = try l.pack.need(name);
        if (!spec.store.accepts(info.dtype) or info.rank != spec.rank) return error.BadNativeTensor;
        for (spec.dims(), info.dims()) |want, got| if (want != got) return error.BadNativeTensor;
        const into: Into = switch (spec.store) {
            .norm, .f32, .bias => .f32,
            .half => .bf16,
            // an EXL3 pack widens the release's bf16 parameters to fp32; any other value is refused at the fill
            .param => switch (info.dtype) {
                .bf16 => .raw,
                .f32 => .bf16_exact,
                else => return error.UnsupportedNative,
            },
        };
        return l.add(info, into, align_raw);
    }

    pub fn fp8(l: *Loader, block: []const u8, suffix: []const u8, k: u32, n: u32) !Fp8Place {
        const prefix = try std.fmt.bufPrint(&l.buf, "{s}.{s}", .{ block, suffix });
        const p = try projection.read(l.pack, prefix);
        if (p != .fp8_block) return error.UnsupportedProjection;
        const f = p.fp8_block;
        if (f.k != k or f.n != n) return error.BadProjectionShape;
        return .{ .w = try l.add(f.weight, .raw, align_fp8), .s = try l.add(f.scale, .raw, align_raw), .k = k, .n = n };
    }

    /// A BF16/F16 projection [n][k], kept as BF16 only when every source value is exact.
    pub fn half(l: *Loader, block: []const u8, suffix: []const u8, k: u32, n: u32) !Place {
        const name = try std.fmt.bufPrint(&l.buf, "{s}.{s}.weight", .{ block, suffix });
        const info = try l.pack.need(name);
        if (info.is(.bf16, &.{ n, k })) return l.add(info, .raw, align_fp8);
        if (info.is(.f16, &.{ n, k })) return l.add(info, .bf16_exact, align_fp8);
        return error.BadProjectionShape;
    }

    pub fn mxfp4(l: *Loader, block: []const u8, e: u32, p: names.ExpertProj, c: *const Config) ![2]Place {
        const prefix = try std.fmt.bufPrint(&l.buf, "{s}.ffn.experts.{d}.{t}", .{ block, e, p });
        const pr = try projection.read(l.pack, prefix);
        if (pr != .mxfp4) return error.UnsupportedProjection;
        const kn = p.kn(c);
        if (pr.mxfp4.k != kn[0] or pr.mxfp4.n != kn[1]) return error.BadProjectionShape;
        return .{ try l.add(pr.mxfp4.weight, .raw, align_raw), try l.add(pr.mxfp4.scale, .raw, align_raw) };
    }

    pub fn fill(l: *Loader, io: std.Io, dst: []u8) !void {
        var tmp: std.ArrayList(u8) = .empty;
        defer tmp.deinit(l.a);
        for (l.items.items) |it| {
            const n: usize = @intCast(it.info.nbytes);
            if (it.into == .raw) {
                try l.pack.read(io, it.info, .{ .offset = 0, .len = it.info.nbytes }, dst[it.at..][0..n]);
                continue;
            }
            try tmp.resize(l.a, n);
            try l.pack.read(io, it.info, .{ .offset = 0, .len = it.info.nbytes }, tmp.items);
            const count = n / it.info.dtype.size();
            for (0..count) |i| {
                const v: f32 = switch (it.info.dtype) {
                    .f32 => @bitCast(std.mem.readInt(u32, tmp.items[4 * i ..][0..4], .little)),
                    .bf16 => @bitCast(@as(u32, std.mem.readInt(u16, tmp.items[2 * i ..][0..2], .little)) << 16),
                    .f16 => @floatCast(@as(f16, @bitCast(std.mem.readInt(u16, tmp.items[2 * i ..][0..2], .little)))),
                    else => return error.BadNativeTensor,
                };
                const bits: u32 = @bitCast(v);
                if (it.into == .bf16_exact and bits & 0xffff != 0) return error.InexactNative;
                switch (it.into) {
                    .f32 => std.mem.writeInt(u32, dst[it.at + 4 * i ..][0..4], bits, .little),
                    .bf16_exact => std.mem.writeInt(u16, dst[it.at + 2 * i ..][0..2], @truncate(bits >> 16), .little),
                    .bf16 => std.mem.writeInt(u16, dst[it.at + 2 * i ..][0..2], bf16Round(v), .little),
                    .raw => unreachable,
                }
            }
        }
    }
};

pub fn fix(arena: mtl.Buffer, f: Fp8Place) Fp8 {
    return .{ .w = f.w.ref(arena), .s = f.s.ref(arena), .k = f.k, .n = f.n };
}

fn fixOpt(arena: mtl.Buffer, f: ?Fp8Place) ?Fp8 {
    return if (f) |v| fix(arena, v) else null;
}

fn refOpt(arena: mtl.Buffer, p: ?Place) ?Ref {
    return if (p) |v| v.ref(arena) else null;
}

/// Layer `layer`'s tensors from `pack` in the config's format (past the backbone: a DSpark block, its heads apart).
pub fn load(a: std.mem.Allocator, io: std.Io, device: mtl.Device, pack: *const Pack, c: *const Config, layer: u32) !Layer {
    return loadFrom(a, io, device, pack, c, layer, null);
}

/// A layer's release-format tensors queued in a Loader: dense FP8, the bf16 halves and the routed MXFP4 experts.
pub const Fp8Places = struct {
    wq_a: Fp8Place,
    wkv: Fp8Place,
    wq_b: Fp8Place,
    wo_a: Fp8Place,
    wo_b: Fp8Place,
    comp_wkv: ?Place = null,
    comp_wgate: ?Place = null,
    ix_wk: ?Place = null,
    ix_wq_b: ?Fp8Place = null,
    shared: [3]Fp8Place,
    engram_wkv: ?Fp8Place = null,
    /// each routed expert's w1, w3 and w2 as codes then scales; empty when a TFQ sidecar holds the experts
    experts: [][6]Place,
};

/// Layer `layer`'s release projections under `block`, each against the config's K x N; the caller frees `experts`.
pub fn placeFp8(l: *Loader, a: std.mem.Allocator, block: []const u8, c: *const Config, layer: u32, use_tfq6: bool) !Fp8Places {
    const per_group_k = c.heads / c.o_groups * c.head_dim;
    var p: Fp8Places = .{
        .wq_a = try l.fp8(block, "attn.wq_a", c.hidden, c.q_lora),
        .wkv = try l.fp8(block, "attn.wkv", c.hidden, c.head_dim),
        .wq_b = try l.fp8(block, "attn.wq_b", c.q_lora, c.heads * c.head_dim),
        .wo_a = try l.fp8(block, "attn.wo_a", per_group_k, c.o_groups * c.o_lora),
        .wo_b = try l.fp8(block, "attn.wo_b", c.o_groups * c.o_lora, c.hidden),
        .shared = undefined,
        .experts = &.{},
    };
    if (c.isKvSource(layer)) {
        p.comp_wkv = try l.half(block, "attn.compressor.wkv", c.hidden, c.head_dim);
        if (c.compressRatio(layer) > 1) p.comp_wgate = try l.half(block, "attn.compressor.wgate", c.hidden, c.head_dim);
        p.ix_wk = try l.half(block, "attn.indexer.wk", c.head_dim, c.index_dim);
    }
    if (c.isIndexSource(layer)) p.ix_wq_b = try l.fp8(block, "attn.indexer.wq_b", c.q_lora, c.index_heads * c.index_dim);
    p.shared = .{
        try l.fp8(block, "ffn.shared_experts.w1", c.hidden, c.expert_width),
        try l.fp8(block, "ffn.shared_experts.w2", c.expert_width, c.hidden),
        try l.fp8(block, "ffn.shared_experts.w3", c.hidden, c.expert_width),
    };
    if (c.isEngram(layer)) p.engram_wkv = try l.fp8(block, "engram.wkv", c.hashCols() * c.engram_head_dim, (c.hc_mult + 1) * c.hidden);
    if (use_tfq6) return if (l.pack.bound != null) error.BoundTfq6Unsupported else p;
    const ptrs = try a.alloc([6]Place, c.expertsOf(layer).count);
    errdefer a.free(ptrs);
    for (ptrs, 0..) |*e, i| {
        const w1 = try l.mxfp4(block, @intCast(i), .w1, c);
        const w3 = try l.mxfp4(block, @intCast(i), .w3, c);
        const w2 = try l.mxfp4(block, @intCast(i), .w2, c);
        e.* = .{ w1[0], w1[1], w3[0], w3[1], w2[0], w2[1] };
    }
    p.experts = ptrs;
    return p;
}

/// The release's FP8 projections and MXFP4 experts of a layer: queued in `l`, filled into `w`'s arena and table.
fn loadFp8(w: *Layer, l: *Loader, a: std.mem.Allocator, io: std.Io, device: mtl.Device, block: []const u8, c: *const Config, layer: u32, use_tfq6: bool) !void {
    const ex = c.expertsOf(layer);
    const p = try placeFp8(l, a, block, c, layer, use_tfq6);
    defer a.free(p.experts);
    const arena = try device.buffer(@max(l.size, 256), mtl.ResourceOptions.shared_untracked);
    errdefer arena.deinit();
    try l.fill(io, arena.contents()[0..l.size]);
    const table = try device.buffer(if (use_tfq6) 256 else ex.count * @sizeOf(experts.ExpertPtrs), mtl.ResourceOptions.shared_untracked);
    errdefer table.deinit();
    if (use_tfq6) {
        w.tfq6 = try tfq6w.load(a, device, l.pack.dir, c, layer);
    } else {
        for (table.slice(experts.ExpertPtrs, ex.count), p.experts) |*t, e| {
            t.* = .{ .w1p = e[0].addr(arena), .w1s = e[1].addr(arena), .w3p = e[2].addr(arena), .w3s = e[3].addr(arena), .w2p = e[4].addr(arena), .w2s = e[5].addr(arena) };
        }
    }
    w.arena = arena;
    w.table = table;
    w.setBacking(arena, l);
    w.wq_a = fix(arena, p.wq_a);
    w.wkv = fix(arena, p.wkv);
    w.wq_b = fix(arena, p.wq_b);
    w.wo_a = fix(arena, p.wo_a);
    w.wo_b = fix(arena, p.wo_b);
    w.ix_wq_b = fixOpt(arena, p.ix_wq_b);
    w.comp_wkv = refOpt(arena, p.comp_wkv);
    w.comp_wgate = refOpt(arena, p.comp_wgate);
    w.ix_wk = refOpt(arena, p.ix_wk);
    for (&w.shared, p.shared) |*d, v| d.* = fix(arena, v);
    w.comp_norm = null;
    w.ix_k_norm = null;
    w.ix_wp = null;
    w.engram = if (p.engram_wkv) |v| .{ .wkv = fix(arena, v), .q = undefined, .k = undefined } else null;
}

/// As `load`, with raw tensors wrapped in `map`'s shard buffers where their file offsets allow, the rest copied.
pub fn loadFrom(a: std.mem.Allocator, io: std.Io, device: mtl.Device, pack: *const Pack, c: *const Config, layer: u32, map: ?*Map) !Layer {
    const use_tfq6 = if (c.format == .release_fp8 and layer < c.layers) try tfq6w.shardExists(io, pack.dir, layer) else false;
    if (use_tfq6 and pack.bound != null) return error.BoundTfq6Unsupported;
    return loadFromWith(a, io, device, pack, c, layer, map, use_tfq6);
}

/// As `loadFrom`, using the caller's validated TFQ sidecar decision.
pub fn loadFromWith(a: std.mem.Allocator, io: std.Io, device: mtl.Device, pack: *const Pack, c: *const Config, layer: u32, map: ?*Map, use_tfq6: bool) !Layer {
    return loadStored(a, io, device, pack, c, layer, map, c.format, use_tfq6);
}

/// As `loadFromWith`, the projections read as `stored`: an EXL3 pack may keep its DSpark blocks in the release's.
pub fn loadStored(a: std.mem.Allocator, io: std.Io, device: mtl.Device, pack: *const Pack, c: *const Config, layer: u32, map: ?*Map, stored: host.config.Format, use_tfq6: bool) !Layer {
    var l: Loader = .{ .a = a, .pack = pack, .map = map };
    defer l.items.deinit(a);
    var block_buf: [32]u8 = undefined;
    const block = try names.blockPrefix(c, layer, &block_buf);
    const nat = try names.blockNatives(c, layer);
    var off: [24]Place = undefined;
    if (stored != .oqh) for (nat.items(), 0..) |spec, i| {
        off[i] = try l.native(block, spec);
    };
    var w: Layer = undefined;
    w.layer = layer;
    w.gate_bvl = null;
    w.non_bos_bias = null;
    w.x3 = null;
    w.tfq6 = null;
    w.oqh_experts = null;
    w.wo_a_bf16 = null;
    w.ix_wk_oqh = null;
    switch (stored) {
        .release_fp8 => try loadFp8(&w, &l, a, io, device, block, c, layer, use_tfq6),
        .oqh => {
            if (use_tfq6) return error.UnsupportedProjection;
            if (layer >= c.layers) try @import("draft_oqh.zig").loadStage(&w, &l, io, device, c, layer, &off) else try oqh_weights.load(&w, &l, io, device, c, layer, &off);
        },
        .exl3 => try x3w.load(&w, &l, a, io, device, block, c, layer),
    }
    for (nat.items(), 0..) |spec, i| {
        const r = off[i].ref(w.arena);
        const s = spec.suffix;
        if (std.mem.eql(u8, s, "attn_norm.weight")) w.attn_norm = r;
        if (std.mem.eql(u8, s, "ffn_norm.weight")) w.ffn_norm = r;
        if (std.mem.eql(u8, s, "hc_attn_fn")) w.hc_attn[0] = r;
        if (std.mem.eql(u8, s, "hc_attn_scale")) w.hc_attn[1] = r;
        if (std.mem.eql(u8, s, "hc_attn_base")) w.hc_attn[2] = r;
        if (std.mem.eql(u8, s, "hc_ffn_fn")) w.hc_ffn[0] = r;
        if (std.mem.eql(u8, s, "hc_ffn_scale")) w.hc_ffn[1] = r;
        if (std.mem.eql(u8, s, "hc_ffn_base")) w.hc_ffn[2] = r;
        if (std.mem.eql(u8, s, "attn.q_norm.weight")) w.q_norm = r;
        if (std.mem.eql(u8, s, "attn.kv_norm.weight")) w.kv_norm = r;
        if (std.mem.eql(u8, s, "attn.attn_sink")) w.sink = r;
        if (std.mem.eql(u8, s, "attn.compressor.norm.weight")) w.comp_norm = r;
        if (std.mem.eql(u8, s, "attn.indexer.k_norm.weight")) w.ix_k_norm = r;
        if (std.mem.eql(u8, s, "attn.indexer.weights_proj.weight")) w.ix_wp = r;
        if (std.mem.eql(u8, s, "ffn.gate.weight")) w.gate_w = r;
        if (std.mem.eql(u8, s, "ffn.gate.bias")) w.gate_b = r;
        if (std.mem.eql(u8, s, "engram.q_weight")) w.engram.?.q = r;
        if (std.mem.eql(u8, s, "engram.k_weight")) w.engram.?.k = r;
    }
    return w;
}

/// The model's tensors outside the blocks: embed and head [vocab][hidden] bf16, the final norm in fp32.
pub const Top = struct {
    arena: mtl.Buffer,
    embed: Ref,
    norm: Ref,
    /// the release's bf16 head; unread when `head_x3` holds an EXL3 pack's head
    head: Ref,
    head_x3: ?x3w.Matrix = null,
    /// Lossless LBF11 packed copy of BF16 head.weight (memcmp == 0, -30% DRAM); null off tensor-unit GPUs or EXL3.
    head_lbf11: ?mtl.lbf11.PackedWeight = null,

    pub fn deinit(t: *Top) void {
        if (t.head_lbf11) |*h| h.deinit();
        t.arena.deinit();
    }
};

/// The release keeps embed and head in bf16 and the norm in bf16 (widened to fp32 here).
pub fn loadTop(a: std.mem.Allocator, io: std.Io, device: mtl.Device, pack: *const Pack, c: *const Config) !Top {
    return loadTopFrom(a, io, device, pack, c, null);
}

/// As `loadTop`, embed and head in `map`'s shard buffers when their file offsets allow.
pub fn loadTopFrom(a: std.mem.Allocator, io: std.Io, device: mtl.Device, pack: *const Pack, c: *const Config, map: ?*Map) !Top {
    var l: Loader = .{ .a = a, .pack = pack, .map = map };
    defer l.items.deinit(a);
    if (c.format == .oqh) return oqh_weights.loadTop(&l, io, device, c);
    var off: [3]Place = undefined;
    // an EXL3 pack keeps embed in bf16 and its head as a trellis group
    const heads: []const []const u8 = if (c.format == .exl3) &.{"embed.weight"} else &.{ "embed.weight", "head.weight" };
    for (heads, 0..) |name, i| {
        const info = try pack.need(name);
        if (!info.is(.bf16, &.{ c.vocab, c.hidden })) return error.BadNativeTensor;
        off[i] = try l.add(info, .raw, align_fp8);
    }
    const head = if (c.format == .exl3) try x3w.group(&l, "head", c.hidden, c.vocab) else null;
    const norm = try pack.need("norm.weight");
    if (!(norm.is(.bf16, &.{c.hidden}) or norm.is(.f32, &.{c.hidden}))) return error.BadNativeTensor;
    off[2] = try l.add(norm, .f32, align_raw);
    const arena = try device.buffer(@max(l.size, 256), mtl.ResourceOptions.shared_untracked);
    errdefer arena.deinit();
    try l.fill(io, arena.contents()[0..l.size]);
    if (head) |h| try x3w.checkMarker(h, arena.contents()[0..l.size]);
    const head_ref = if (head == null) off[1].ref(arena) else Ref{ .buf = arena };
    var head_lbf11: ?mtl.lbf11.PackedWeight = null;
    if (head == null and device.tensorUnits() and c.vocab >= 128 and c.hidden >= 256 and (c.hidden & 7) == 0 and
        (@import("sys").environment.read(bool, "TF_DSV41_LBF11", true) catch true))
    {
        if (mtl.lbf11.Packer.load(device, sources.lbf11_pack)) |packer_val| {
            var packer = packer_val;
            defer packer.deinit();
            head_lbf11 = packer.packBuffer(device, head_ref.buf, head_ref.off, c.vocab, c.hidden) catch null;
        } else |_| {}
    }
    return .{
        .arena = arena,
        .embed = off[0].ref(arena),
        .head = head_ref,
        .norm = off[2].ref(arena),
        .head_x3 = if (head) |h| x3w.matrix(h, arena) else null,
        .head_lbf11 = head_lbf11,
    };
}

test {
    _ = oqh_weights;
}

test "fp8 projection shapes omit indexer on non-index layers and include it when present" {
    var l: Layer = undefined;
    l.wq_a = .{ .w = .{ .buf = undefined }, .s = .{ .buf = undefined }, .k = 16, .n = 32 };
    l.wkv = .{ .w = .{ .buf = undefined }, .s = .{ .buf = undefined }, .k = 16, .n = 64 };
    l.wq_b = .{ .w = .{ .buf = undefined }, .s = .{ .buf = undefined }, .k = 32, .n = 96 };
    l.wo_b = .{ .w = .{ .buf = undefined }, .s = .{ .buf = undefined }, .k = 64, .n = 16 };
    l.shared = @splat(.{ .w = .{ .buf = undefined }, .s = .{ .buf = undefined }, .k = 16, .n = 128 });
    l.ix_wq_b = null;
    var out: [7]NamedFp8 = undefined;
    const non_index = l.fp8ProjectionShapes(&out);
    try std.testing.expectEqual(@as(usize, 6), non_index.len);
    for (non_index) |sh| try std.testing.expect(!std.mem.eql(u8, sh.name, "ix_wq_b"));
    try std.testing.expectEqualStrings("shared w2", non_index[5].name);
    l.ix_wq_b = .{ .w = .{ .buf = undefined }, .s = .{ .buf = undefined }, .k = 32, .n = 256 };
    const indexed = l.fp8ProjectionShapes(&out);
    try std.testing.expectEqual(@as(usize, 7), indexed.len);
    try std.testing.expectEqualStrings("ix_wq_b", indexed[6].name);
    try std.testing.expectEqual(@as(u32, 256), indexed[6].w.n);
}

test "reserve overflow leaves size unchanged" {
    var s: usize = std.math.maxInt(usize) - 10;
    try std.testing.expectError(error.Overflow, reserve(&s, 0));
    try std.testing.expectEqual(std.math.maxInt(usize) - 10, s);
    var t: usize = 256;
    try std.testing.expectError(error.Overflow, reserve(&t, std.math.maxInt(usize)));
    try std.testing.expectEqual(@as(usize, 256), t);
}

test "reserve returns aligned offset and advances size" {
    var s: usize = 300;
    const off = try reserve(&s, 100);
    try std.testing.expectEqual(@as(usize, 512), off);
    try std.testing.expectEqual(@as(usize, 612), s);
}
