//! An EXL3 checkpoint of Flash Next onto a HIP rank: trellis matrices sliced on 128-wide blocks, fp16 linears, floats.
const std = @import("std");
const hip = @import("hip");
const core = @import("core");
const config = @import("../config.zig");
const tensors = @import("tensors.zig");
const model = @import("model.zig");
const weights = @import("load.zig");
const draft_head = @import("draft_head.zig");

const quant = core.quant;
const Tensor = core.checkpoint.Tensor;
const Projection = model.Projection;
const Rank = quant.Rank;
const Span = quant.Span;
const Allocator = std.mem.Allocator;
const Set = hip.moe_exl3.Set;
const prefix = tensors.transformers;

/// One stored trellis matrix (n, k): its words, suh and svh as the checkpoint holds them, and its width.
const Stored = struct { trellis: Tensor, suh: Tensor, svh: Tensor, halves: u8, n: usize, k: usize };

/// Slice 128-aligned output row spans of a stored EXL3 trellis matrix `[K/16, N/16, tile_words]` and its `svh`.
fn sliceStoredRows(a: Allocator, m: Stored, row_spans: []const Span) !Stored {
    var total_n: usize = 0;
    for (row_spans) |s| {
        if (s.from > s.to or s.to > m.n or s.from % 128 != 0 or s.to % 128 != 0) return error.UnevenSplit;
        total_n += s.to - s.from;
    }
    if (total_n == 0) return error.UnevenSplit;
    const kt_count = m.k / 16;
    const tile_words = m.trellis.shape[2];
    const tile_bytes = tile_words * 2;
    const src_row_bytes = (m.n / 16) * tile_bytes;
    const dst_row_bytes = (total_n / 16) * tile_bytes;
    const tr_bytes = try a.alloc(u8, kt_count * dst_row_bytes);
    for (0..kt_count) |kt| {
        const src_row = m.trellis.bytes[kt * src_row_bytes ..][0..src_row_bytes];
        const dst_row = tr_bytes[kt * dst_row_bytes ..][0..dst_row_bytes];
        var at: usize = 0;
        for (row_spans) |s| {
            const off = (s.from / 16) * tile_bytes;
            const len = ((s.to - s.from) / 16) * tile_bytes;
            @memcpy(dst_row[at..][0..len], src_row[off..][0..len]);
            at += len;
        }
    }
    const svh_bytes = try a.alloc(u8, total_n * 2);
    var sv_at: usize = 0;
    for (row_spans) |s| {
        const len = (s.to - s.from) * 2;
        @memcpy(svh_bytes[sv_at..][0..len], m.svh.bytes[s.from * 2 ..][0..len]);
        sv_at += len;
    }
    return .{
        .trellis = .{ .dtype = .i16, .rank = 3, .shape = .{ kt_count, total_n / 16, tile_words, 1, 1 }, .bytes = tr_bytes },
        .suh = m.suh,
        .svh = .{ .dtype = .f16, .rank = 1, .shape = .{ total_n, 1, 1, 1, 1 }, .bytes = svh_bytes },
        .halves = m.halves,
        .n = total_n,
        .k = m.k,
    };
}

/// Slice a 128-aligned rank column shard of a stored EXL3 trellis matrix `[K/16, N/16, tile_words]` and its `suh`.
fn sliceStoredCols(m: Stored, r: Rank) !Stored {
    if (r.world == 0 or r.rank >= r.world or m.k % r.world != 0) return error.UnevenSplit;
    const part_k = m.k / r.world;
    if (part_k % 128 != 0) return error.UnevenSplit;
    const kt0 = (r.rank * part_k) / 16;
    const kt_n = part_k / 16;
    const tile_words = m.trellis.shape[2];
    const row_bytes = (m.n / 16) * tile_words * 2;
    return .{
        .trellis = .{ .dtype = .i16, .rank = 3, .shape = .{ kt_n, m.n / 16, tile_words, 1, 1 }, .bytes = m.trellis.bytes[kt0 * row_bytes ..][0 .. kt_n * row_bytes] },
        .suh = .{ .dtype = .f16, .rank = 1, .shape = .{ part_k, 1, 1, 1, 1 }, .bytes = m.suh.bytes[r.rank * part_k * 2 ..][0 .. part_k * 2] },
        .svh = m.svh,
        .halves = m.halves,
        .n = m.n,
        .k = part_k,
    };
}
/// Validates and reads one mul1 trellis matrix `stem` from `ck`: whole-bit tiles, 128-wide blocks, no bias.
fn readStored(a: Allocator, ck: *core.checkpoint.Checkpoint, stem: []const u8) !Stored {
    const mul1 = try std.fmt.allocPrint(a, "{s}.mul1", .{stem});
    const mcg = try std.fmt.allocPrint(a, "{s}.mcg", .{stem});
    if (!ck.has(mul1) or ck.has(mcg)) return error.UnsupportedExl3Codebook;
    const marker = try ck.get(mul1);
    if ((marker.dtype != .i32 and marker.dtype != .u32) or marker.numel() != 1 or marker.bytes.len != 4) {
        return error.UnsupportedExl3Codebook;
    }
    if (std.mem.readInt(u32, marker.bytes[0..4], .little) != core.exl3_format.Mul1Mul) {
        return error.UnsupportedExl3Codebook;
    }
    if (ck.has(try std.fmt.allocPrint(a, "{s}.bias", .{stem}))) return error.UnsupportedExl3Bias;
    const tr = try ck.get(try std.fmt.allocPrint(a, "{s}.trellis", .{stem}));
    if (tr.dtype != .i16 or tr.rank != 3) return error.UnexpectedExl3Tensor;
    const halves = quant.exl3.halvesOf(tr.shape[2]) orelse return error.UnsupportedExl3Width;
    if (hip.launches.exl3.widthIndex(halves) == null) return error.UnsupportedExl3Width;
    const k = tr.shape[0] * 16;
    const n = tr.shape[1] * 16;
    if (!hip.launches.exl3.fits(1, k, n)) return error.UnexpectedExl3Tensor;
    const suh = try ck.get(try std.fmt.allocPrint(a, "{s}.suh", .{stem}));
    const svh = try ck.get(try std.fmt.allocPrint(a, "{s}.svh", .{stem}));
    if (suh.dtype != .f16 or suh.numel() != k or svh.dtype != .f16 or svh.numel() != n) return error.UnexpectedExl3Tensor;
    return .{ .trellis = tr, .suh = suh, .svh = svh, .halves = halves, .n = n, .k = k };
}

const Loader = struct {
    a: Allocator,
    ck: *core.checkpoint.Checkpoint,
    up: hip.Upload,
    rank: ?Rank,
    /// The checkpoint stores centred norms as gamma (true) or as gamma - 1 (false).
    around_one: bool,

    fn world(l: *const Loader) usize {
        return if (l.rank) |r| r.world else 1;
    }

    fn named(l: *const Loader, stem: []const u8, name: []const u8) ![]const u8 {
        return std.fmt.allocPrint(l.a, "{s}.{s}", .{ stem, name });
    }

    fn weight(l: *const Loader, stem: []const u8, name: []const u8) ![]const u8 {
        return std.fmt.allocPrint(l.a, "{s}.{s}.weight", .{ stem, name });
    }

    fn put(l: *Loader, t: Tensor) !u64 {
        return l.up.putBytes(t.bytes);
    }

    fn stored(l: *const Loader, stem: []const u8) !Stored {
        return readStored(l.a, l.ck, stem);
    }

    fn spans(l: *const Loader, sizes: []const usize, out: []Span) []const Span {
        var base: usize = 0;
        const r = if (l.rank) |x| x.rank else 0;
        for (sizes, out[0..sizes.len]) |size, *s| {
            const part = size / l.world();
            s.* = .{ .from = base + r * part, .to = base + (r + 1) * part };
            base += size;
        }
        return out[0..sizes.len];
    }

    fn uploadExl3(l: *Loader, m: Stored, partial: bool) !Projection {
        return .{ .n = @intCast(m.n), .k = @intCast(m.k), .partial = partial, .exl3 = .{ .trellis = try l.put(m.trellis), .suh = try l.put(m.suh), .svh = try l.put(m.svh), .halves = m.halves } };
    }
    fn exl3(l: *Loader, stem: []const u8) !Projection {
        return l.uploadExl3(try l.stored(stem), false);
    }
    fn exl3Spans(l: *Loader, stem: []const u8, row_spans: []const Span) !Projection {
        return l.uploadExl3(try sliceStoredRows(l.a, try l.stored(stem), row_spans), false);
    }
    fn exl3Rows(l: *Loader, stem: []const u8, sizes: []const usize) !Projection {
        if (l.rank == null) return l.exl3(stem);
        var buf: [4]Span = undefined;
        return l.exl3Spans(stem, l.spans(sizes, &buf));
    }
    fn exl3Cols(l: *Loader, stem: []const u8, whole: bool) !Projection {
        const m = try l.stored(stem);
        if (whole or l.rank == null) return l.uploadExl3(m, false);
        return l.uploadExl3(try sliceStoredCols(m, l.rank.?), true);
    }

    /// Experts `e0 .. e0 + count` of a layer's `which` projection as one stack: streams trellis without host copy.
    fn stack(l: *Loader, layer_stem: []const u8, which: []const u8, e0: usize, count: usize) !Projection {
        var buf: [256]u8 = undefined;
        const first = try l.stored(try tensors.expert(&buf, layer_stem, e0, which));
        const tw = first.trellis.bytes.len;
        var tr_w = try l.up.begin(count * tw);
        const suh = try l.a.alloc(u8, count * first.k * 2);
        const svh = try l.a.alloc(u8, count * first.n * 2);
        for (0..count) |i| {
            const m = if (i == 0) first else try l.stored(try tensors.expert(&buf, layer_stem, e0 + i, which));
            if (m.halves != first.halves or m.k != first.k or m.n != first.n) return error.UnevenExl3Experts;
            try tr_w.append(m.trellis.bytes);
            @memcpy(suh[i * first.k * 2 ..][0 .. first.k * 2], m.suh.bytes);
            @memcpy(svh[i * first.n * 2 ..][0 .. first.n * 2], m.svh.bytes);
        }
        return .{ .n = @intCast(first.n), .k = @intCast(first.k), .exl3 = .{
            .trellis = try tr_w.done(),
            .suh = try l.up.putBytes(suh),
            .svh = try l.up.putBytes(svh),
            .halves = first.halves,
            .experts = @intCast(count),
        } };
    }

    /// An fp16 matrix (n, k) as stored, with `under`'s rows stacked below it (one product for both) when given.
    fn plain(l: *Loader, name: []const u8, under: ?[]const u8) !Projection {
        return l.plainCut(name, under, null);
    }

    fn plainCut(l: *Loader, name: []const u8, under: ?[]const u8, cut: ?[]const Span) !Projection {
        const w = try l.ck.get(name);
        if (w.dtype != .f16 or w.rank != 2) return error.UnexpectedExl3Tensor;
        if (cut == null) {
            var n_rows = w.shape[0];
            const ptr = if (under) |u| blk: {
                const v = try l.ck.get(u);
                if (v.dtype != .f16 or v.rank != 2 or v.shape[1] != w.shape[1]) return error.UnexpectedExl3Tensor;
                n_rows += v.shape[0];
                var wr = try l.up.begin(w.bytes.len + v.bytes.len);
                try wr.append(w.bytes);
                try wr.append(v.bytes);
                break :blk try wr.done();
            } else try l.put(w);
            return .{ .n = @intCast(n_rows), .k = @intCast(w.shape[1]), .handle = .{ .dense = .{ .weight = ptr, .dtype = .f16 } } };
        }
        var t = w;
        if (under) |u| {
            const v = try l.ck.get(u);
            if (v.dtype != .f16 or v.rank != 2 or v.shape[1] != w.shape[1]) return error.UnexpectedExl3Tensor;
            const bytes = try l.a.alloc(u8, w.bytes.len + v.bytes.len);
            @memcpy(bytes[0..w.bytes.len], w.bytes);
            @memcpy(bytes[w.bytes.len..], v.bytes);
            t.shape[0] += v.shape[0];
            t.bytes = bytes;
        }
        t = try quant.slice.takeRows(l.a, t, cut.?);
        return .{ .n = @intCast(t.shape[0]), .k = @intCast(t.shape[1]), .handle = .{ .dense = .{ .weight = try l.put(t), .dtype = .f16 } } };
    }

    /// A float tensor widened to fp32 values, optionally row-sliced.
    fn floatsCut(l: *const Loader, name: []const u8, cut: ?[]const Span) ![]f32 {
        var t = try quant.convert.float32(l.a, try l.ck.get(name));
        if (cut) |s| t = try quant.slice.takeRows(l.a, t, s);
        const v = try l.a.alloc(f32, t.bytes.len / 4);
        @memcpy(std.mem.sliceAsBytes(v), t.bytes);
        return v;
    }
    fn floats(l: *const Loader, name: []const u8) ![]f32 {
        return l.floatsCut(name, null);
    }
    fn vectorCut(l: *Loader, name: []const u8, cut: ?[]const Span) !u64 {
        return l.up.putBytes(std.mem.sliceAsBytes(try l.floatsCut(name, cut)));
    }
    fn vector(l: *Loader, name: []const u8) !u64 {
        return l.vectorCut(name, null);
    }

    /// A centred RMSNorm's fp32 scale from its stored value (tensors.centred).
    fn scale(l: *Loader, name: []const u8) !u64 {
        const v = try l.floats(name);
        for (v) |*x| x.* = tensors.centred(x.*, l.around_one);
        return l.up.putBytes(std.mem.sliceAsBytes(v));
    }

    fn hc(l: *Loader, base: []const u8, inject: bool) !model.Hc {
        const t = tensors.hc;
        return .{
            .scale = try l.scale(try l.named(base, t.norm)),
            .down = try l.plain(try l.weight(base, t.down), if (inject) try l.weight(base, t.inject) else null),
            .up = try l.plain(try l.weight(base, t.up), null),
        };
    }

    fn linear(l: *Loader, base: []const u8, c: *const config.Config) !model.Linear {
        const kw = c.key_heads * c.key_dim;
        const vw = c.value_heads * c.value_dim;
        const qkv = [_]usize{ kw, kw, vw };
        var qbuf: [4]Span = undefined;
        var hbuf: [4]Span = undefined;
        const qkv_cut = if (l.rank != null) l.spans(&qkv, &qbuf) else null;
        const head_cut = if (l.rank != null) l.spans(&.{c.value_heads}, &hbuf) else null;
        const t = tensors.linear;
        return .{
            .qkv = try l.exl3Rows(try l.named(base, t.qkv), &qkv),
            .z = try l.exl3Rows(try l.named(base, t.z), &.{vw}),
            .a = try l.plainCut(try l.weight(base, t.a), null, head_cut),
            .b = try l.plainCut(try l.weight(base, t.b), null, head_cut),
            .out = try l.exl3Cols(try l.named(base, t.out), false),
            .conv = try l.vectorCut(try l.named(base, t.conv), qkv_cut),
            .a_log = try l.vectorCut(try l.named(base, t.a_log), head_cut),
            .dt_bias = try l.vectorCut(try l.named(base, t.dt_bias), head_cut),
            .norm = try l.vector(try l.named(base, t.norm)),
        };
    }

    fn sparse(l: *Loader, base: []const u8, c: *const config.Config, whole: bool) !model.Sparse {
        const hd = c.head_dim;
        const w = if (whole) 1 else l.world();
        const r = if (whole or l.rank == null) 0 else l.rank.?.rank;
        const heads = c.heads / w;
        const q_span = [_]Span{.{ .from = r * heads * 2 * hd, .to = (r + 1) * heads * 2 * hd }};
        const kv = r * c.kv_heads / @max(w, c.kv_heads);
        const kv_n = @max(1, c.kv_heads / w);
        const kv_span = [_]Span{.{ .from = kv * kv_n * hd, .to = (kv + 1) * kv_n * hd }};
        const t = tensors.sparse;
        return .{
            .q = if (w > 1) try l.exl3Spans(try l.named(base, t.q), &q_span) else try l.exl3(try l.named(base, t.q)),
            .k = if (w > 1) try l.exl3Spans(try l.named(base, t.k), &kv_span) else try l.exl3(try l.named(base, t.k)),
            .v = if (w > 1) try l.exl3Spans(try l.named(base, t.v), &kv_span) else try l.exl3(try l.named(base, t.v)),
            .o = try l.exl3Cols(try l.named(base, t.o), whole),
            .index = try l.exl3(try l.named(base, t.index)),
            .q_norm = try l.scale(try l.named(base, t.q_norm)),
            .k_norm = try l.scale(try l.named(base, t.k_norm)),
            .iq_norm = try l.scale(try l.named(base, t.iq_norm)),
            .ik_norm = try l.scale(try l.named(base, t.ik_norm)),
        };
    }

    /// The router's rows in fp32 with the shared expert's gate last, the rank's routed experts and the shared expert.
    fn moe(l: *Loader, base: []const u8, c: *const config.Config, whole: bool) !model.Routed {
        const t = tensors.moe;
        const gate = try l.floats(try l.weight(base, t.gate));
        const shared_gate = try l.floats(try l.weight(base, t.shared_gate));
        if (gate.len != c.experts * c.hidden or shared_gate.len != c.hidden) return error.UnexpectedExl3Tensor;
        const rows = try std.mem.concat(l.a, f32, &.{ gate, shared_gate });
        const rk: ?Rank = if (whole) null else l.rank;
        const part_n = if (rk) |r| c.experts / r.world else c.experts;
        const e0 = if (rk) |r| r.rank * part_n else 0;
        const routed: Set = .{
            .gate = try l.stack(base, "gate_proj", e0, part_n),
            .up = try l.stack(base, "up_proj", e0, part_n),
            .down = try l.stack(base, "down_proj", e0, part_n),
        };
        const split_shared = rk != null and c.shared_width % (128 * rk.?.world) == 0;
        const shared: ?Set = if (split_shared) .{
            .gate = try l.exl3Rows(try l.named(base, t.shared[0]), &.{c.shared_width}),
            .up = try l.exl3Rows(try l.named(base, t.shared[1]), &.{c.shared_width}),
            .down = try l.exl3Cols(try l.named(base, t.shared[2]), false),
        } else if (rk == null or rk.?.rank == 0) .{
            .gate = try l.exl3(try l.named(base, t.shared[0])),
            .up = try l.exl3(try l.named(base, t.shared[1])),
            .down = try l.exl3(try l.named(base, t.shared[2])),
        } else null;
        if (routed.gate.n != c.expert_width or routed.down.n != c.hidden) return error.UnexpectedExl3Tensor;
        if (shared) |sh| if (sh.down.n != c.hidden) return error.UnexpectedExl3Tensor;
        var remap_ptr: u64 = 0;
        if (rk) |_| {
            const remap = try l.a.alloc(i32, c.experts + 1);
            @memset(remap, -1);
            for (0..part_n) |i| remap[e0 + i] = @intCast(i);
            remap_ptr = try l.up.putBytes(std.mem.sliceAsBytes(remap));
        }
        return .{
            .rows32 = try l.up.putBytes(std.mem.sliceAsBytes(rows)),
            .top_k = c.topk,
            .rows = c.experts + 1,
            .remap = remap_ptr,
            .exact = true,
            .experts = .{
                .fused = routed.gate,
                .down = routed.down,
                .count = part_n,
                .width = c.expert_width,
                .dims = c.hidden,
                .exl3 = .{ .routed = routed, .shared = shared },
            },
        };
    }

    fn layer(l: *Loader, base: []const u8, c: *const config.Config, kind: config.Kind, whole: bool) !model.Layer {
        return .{
            .ahc = try l.hc(try l.named(base, tensors.hc.attn), true),
            .mhc = try l.hc(try l.named(base, tensors.hc.mlp), true),
            .mixer = switch (kind) {
                .linear_attention => .{ .linear = try l.linear(base, c) },
                .sparse_attention => .{ .sparse = try l.sparse(base, c, whole) },
            },
            .moe = try l.moe(base, c, whole),
        };
    }

    fn ple(l: *Loader, base: []const u8, index: usize) !model.Ple {
        const t = tensors.ple;
        return .{
            .layer = index,
            .kv = try l.plain(try l.weight(base, t.key), try l.weight(base, t.value)),
            .key_scale = try l.scale(try l.named(base, t.norm_key)),
            .query_scale = try l.scale(try l.named(base, t.norm_query)),
            .conv_scale = try l.scale(try l.named(base, t.norm_conv)),
            .conv = try l.vector(try l.named(base, t.conv)),
        };
    }
};

/// Whether the centred norms are stored as gamma, from every layer's attention hc norm mean (tensors.normsAroundOne).
fn aroundOne(a: Allocator, ck: *core.checkpoint.Checkpoint, layers: usize) !bool {
    const means = try a.alloc(f64, layers);
    for (means, 0..) |*m, i| {
        var buf: [128]u8 = undefined;
        const stem = try prefix.layerName(&buf, i);
        const name = try std.fmt.allocPrint(a, "{s}.{s}.{s}", .{ stem, tensors.hc.attn, tensors.hc.norm });
        const t = try quant.convert.float32(a, try ck.get(name));
        const n = t.bytes.len / 4;
        var sum: f64 = 0;
        for (0..n) |j| sum += @as(f32, @bitCast(std.mem.readInt(u32, t.bytes[j * 4 ..][0..4], .little)));
        m.* = sum / @as(f64, @floatFromInt(n));
    }
    return tensors.normsAroundOne(means);
}

/// One rank's EXL3 weights (`rank` null: whole model) from `ck`, with rank-0 whole MTP under `mtp_root`.
pub fn load(
    gpa: Allocator,
    d: *const hip.Runtime,
    ck: *core.checkpoint.Checkpoint,
    c: *const config.Config,
    rank: ?Rank,
    act: model.Kind,
    mtp_root: ?[]const u8,
    full_draft_head: bool,
) !weights.Weights {
    var w: weights.Weights = .{ .gpa = gpa };
    errdefer w.deinit();
    var arena: std.heap.ArenaAllocator = .init(gpa);
    defer arena.deinit();
    const a = arena.allocator();
    const around_one = try aroundOne(a, ck, c.layers);
    var l: Loader = .{
        .a = a,
        .ck = ck,
        .up = hip.Upload.init(d, &w.buffers, gpa),
        .rank = rank,
        .around_one = around_one,
    };
    defer l.up.deinit();
    l.up.enableAsync();
    const world_n: usize = if (rank) |r| r.world else 1;
    w.layers = try gpa.alloc(model.Layer, c.layers);
    var ple: ?model.Ple = null;
    // each layer read past the page cache by threads, the next while one uploads; the n-gram layer stays mapped
    var direct = core.checkpoint.direct.Layers.init(gpa, ck, try core.checkpoint.loadReaders());
    defer direct.deinit();
    for (0..c.layers) |i| {
        _ = arena.reset(.retain_capacity);
        var buf: [128]u8 = undefined;
        var at: [2][136]u8 = undefined;
        const here = try std.fmt.bufPrint(&at[0], "{s}.", .{try prefix.layerName(&buf, i)});
        const next = if (i + 1 < c.layers and !c.ple[i + 1])
            try std.fmt.bufPrint(&at[1], "{s}.", .{try prefix.layerName(&buf, i + 1)})
        else
            null;
        if (c.ple[i]) direct.mapped() else try direct.enter(here, next);
        const base = try prefix.layerName(&buf, i);
        w.layers[i] = try l.layer(base, c, try c.kind(i), false);
        if (c.ple[i]) ple = try l.ple(base, i);
    }
    direct.mapped();
    _ = arena.reset(.retain_capacity);
    const embed = try ck.get(try std.fmt.allocPrint(a, "{s}.weight", .{prefix.embedName()}));
    if (embed.dtype != .bf16 or embed.rank != 2 or embed.shape[0] != c.vocab or embed.shape[1] != c.hidden) {
        return error.UnexpectedExl3Tensor;
    }
    const head = try l.exl3Rows(prefix.headName(), &.{c.vocab});
    if (head.n != c.vocab / world_n or head.k != c.hidden) return error.UnexpectedExl3Tensor;
    const draft_head_full: ?Projection = if (full_draft_head and rank != null and rank.?.rank == 0) try l.exl3(prefix.headName()) else null;
    const table: quant.Handle = .{ .dense = .{ .weight = try l.put(embed), .dtype = .bf16 } };
    w.model = .{
        .dims = try model.Dims.of(c, world_n),
        .act = act,
        .embed = .{ .n = @intCast(c.vocab), .k = @intCast(c.hidden), .handle = table },
        .layers = w.layers,
        .mix = try l.hc(prefix.mixerName(), false),
        .head = head,
        .draft_head_full = draft_head_full,
        .ple = ple orelse return error.NoPleLayer,
    };
    const drafts = if (rank) |r| r.rank == 0 else true;
    if (drafts and c.mtp.layers > 0) if (mtp_root) |root| {
        const draft_src = if (rank != null) try l.exl3Spans(prefix.headName(), &draft_head.compact_spans) else head;
        _ = arena.reset(.retain_capacity);
        const nm = try weights.mtpNames(a, root);
        w.model.mtp = .{
            .e_norm = try l.scale(nm.norm_embedding),
            .h_norm = try l.scale(nm.norm_hidden),
            .fc_e = try l.exl3(nm.fc_embedding),
            .fc_h = try l.exl3(nm.fc_hidden),
            .layer = try l.layer(nm.layer0, c, c.mtp.kinds[0], true),
            .mix = try l.hc(nm.mixer, false),
            .dims = try model.Dims.of(c, 1),
            .draft = draft_src,
        };
    };
    try l.up.finish();
    return w;
}

test "readStored accepts mul1 whole-bit 128-aligned tensors and refuses mul24, mcg, bias, or bad widths" {
    const t = std.testing;
    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var tmp = t.tmpDir(.{});
    defer tmp.cleanup();

    const build = struct {
        fn write(dir: std.Io.Dir, io: std.Io, alloc: Allocator, file: []const u8, magic: ?u32, extra: []const u8, last: usize) !void {
            const tr_len = 8 * 8 * last * 2;
            const su_len = 128 * 2;
            const sv_len = 128 * 2;
            var off: usize = 0;
            var hdr: std.ArrayList(u8) = .empty;
            try hdr.append(alloc, '{');
            var data: std.ArrayList(u8) = .empty;
            if (magic) |mv| {
                try hdr.print(alloc, "\"p.mul1\":{{\"dtype\":\"I32\",\"shape\":[],\"data_offsets\":[{d},{d}]}},", .{ off, off + 4 });
                var mb: [4]u8 = undefined;
                std.mem.writeInt(u32, &mb, mv, .little);
                try data.appendSlice(alloc, &mb);
                off += 4;
            }
            if (extra.len > 0) {
                try hdr.print(alloc, "\"{s}\":{{\"dtype\":\"I32\",\"shape\":[],\"data_offsets\":[{d},{d}]}},", .{ extra, off, off + 4 });
                try data.appendNTimes(alloc, 0, 4);
                off += 4;
            }
            try hdr.print(alloc, "\"p.trellis\":{{\"dtype\":\"I16\",\"shape\":[8,8,{d}],\"data_offsets\":[{d},{d}]}},", .{ last, off, off + tr_len });
            try data.appendNTimes(alloc, 0, tr_len);
            off += tr_len;
            try hdr.print(alloc, "\"p.suh\":{{\"dtype\":\"F16\",\"shape\":[128],\"data_offsets\":[{d},{d}]}},", .{ off, off + su_len });
            try data.appendNTimes(alloc, 0, su_len);
            off += su_len;
            try hdr.print(alloc, "\"p.svh\":{{\"dtype\":\"F16\",\"shape\":[128],\"data_offsets\":[{d},{d}]}}}}", .{ off, off + sv_len });
            try data.appendNTimes(alloc, 0, sv_len);
            const raw = try alloc.alloc(u8, 8 + hdr.items.len + data.items.len);
            std.mem.writeInt(u64, raw[0..8], hdr.items.len, .little);
            @memcpy(raw[8..][0..hdr.items.len], hdr.items);
            @memcpy(raw[8 + hdr.items.len ..], data.items);
            try dir.writeFile(io, .{ .sub_path = file, .data = raw });
        }
    }.write;

    try build(tmp.dir, t.io, a, "good.safetensors", core.exl3_format.Mul1Mul, "", 64);
    try build(tmp.dir, t.io, a, "mul24.safetensors", core.exl3_format.Mul24Mul, "", 64);
    try build(tmp.dir, t.io, a, "mcg.safetensors", core.exl3_format.Mul1Mul, "p.mcg", 64);
    try build(tmp.dir, t.io, a, "bias.safetensors", core.exl3_format.Mul1Mul, "p.bias", 64);
    try build(tmp.dir, t.io, a, "half.safetensors", core.exl3_format.Mul1Mul, "", 72);
    const dir_path = try tmp.dir.realPathFileAlloc(t.io, ".", a);

    const open = struct {
        fn run(alloc: Allocator, io: std.Io, dir: []const u8, file: []const u8) !Stored {
            var ck: core.checkpoint.Checkpoint = .{ .gpa = alloc, .io = io };
            defer ck.close();
            try ck.add(dir, file);
            return readStored(alloc, &ck, "p");
        }
    }.run;

    const ok = try open(a, t.io, dir_path, "good.safetensors");
    try t.expectEqual(@as(u8, 8), ok.halves);
    try t.expectEqual(@as(usize, 128), ok.k);
    try t.expectEqual(@as(usize, 128), ok.n);
    try t.expectError(error.UnsupportedExl3Codebook, open(a, t.io, dir_path, "mul24.safetensors"));
    try t.expectError(error.UnsupportedExl3Codebook, open(a, t.io, dir_path, "mcg.safetensors"));
    try t.expectError(error.UnsupportedExl3Bias, open(a, t.io, dir_path, "bias.safetensors"));
    try t.expectError(error.UnsupportedExl3Width, open(a, t.io, dir_path, "half.safetensors"));
}

test "sliceStoredRows and sliceStoredCols cut 128-aligned EXL3 trellis tiles and Hadamard signs" {
    const t = std.testing;
    var arena: std.heap.ArenaAllocator = .init(t.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const kt: usize = 16;
    const nt: usize = 16;
    const tw: usize = 64;
    const tr = try a.alloc(u16, kt * nt * tw);
    for (0..kt) |k_i| for (0..nt) |n_i| for (0..tw) |w_i| {
        tr[(k_i * nt + n_i) * tw + w_i] = @intCast((k_i * nt + n_i) * tw + w_i);
    };
    const su = try a.alloc(u16, 256);
    const sv = try a.alloc(u16, 256);
    for (0..256) |i| {
        su[i] = @intCast(i + 1);
        sv[i] = @intCast(i + 1000);
    }
    const m: Stored = .{
        .trellis = .{ .dtype = .i16, .rank = 3, .shape = .{ kt, nt, tw, 1, 1 }, .bytes = std.mem.sliceAsBytes(tr) },
        .suh = .{ .dtype = .f16, .rank = 1, .shape = .{ 256, 1, 1, 1, 1 }, .bytes = std.mem.sliceAsBytes(su) },
        .svh = .{ .dtype = .f16, .rank = 1, .shape = .{ 256, 1, 1, 1, 1 }, .bytes = std.mem.sliceAsBytes(sv) },
        .halves = 8,
        .n = 256,
        .k = 256,
    };
    const r1 = try sliceStoredRows(a, m, &.{.{ .from = 128, .to = 256 }});
    try t.expectEqual(@as(usize, 128), r1.n);
    try t.expectEqual(@as(usize, 256), r1.k);
    const r1_tr = std.mem.bytesAsSlice(u16, r1.trellis.bytes);
    try t.expectEqual(@as(u16, (3 * nt + 8) * tw + 5), r1_tr[(3 * 8 + 0) * tw + 5]);
    const r1_sv = std.mem.bytesAsSlice(u16, r1.svh.bytes);
    try t.expectEqual(@as(u16, 1128), r1_sv[0]);
    const c1 = try sliceStoredCols(m, .{ .rank = 1, .world = 2 });
    try t.expectEqual(@as(usize, 256), c1.n);
    try t.expectEqual(@as(usize, 128), c1.k);
    const c1_tr = std.mem.bytesAsSlice(u16, c1.trellis.bytes);
    try t.expectEqual(@as(u16, (8 * nt + 2) * tw + 7), c1_tr[(0 * 16 + 2) * tw + 7]);
    const c1_su = std.mem.bytesAsSlice(u16, c1.suh.bytes);
    try t.expectEqual(@as(u16, 129), c1_su[0]);
    try t.expectError(error.UnevenSplit, sliceStoredRows(a, m, &.{.{ .from = 64, .to = 192 }}));
    try t.expectError(error.UnevenSplit, sliceStoredCols(m, .{ .rank = 0, .world = 4 }));
}
