//! An NVFP4 build's MLP on one rank: projections as NVFP4 lane weights, routed experts as Nvfp4Experts packs them.
const std = @import("std");
const core = @import("core");
const cuda = @import("cuda");
const config = @import("config.zig");
const names = @import("../fp8_weights.zig");
const partition = @import("partition.zig");
const weights = @import("weights.zig");

const Config = config.Config;
const Share = partition.Share;
const Weights = weights.Weights;
const Rank = weights.Rank;
const qmmf = cuda.qmmf;
const nvfp4 = cuda.nvfp4;
const fx = cuda.experts.Nvfp4Experts;
const slice = core.nvfp4_slice;
const Proj = names.nvfp4.Proj;

fn span(s: Share) core.quant.slice.Span {
    return .{ .from = s.lo, .to = s.lo + s.len };
}

/// A share's codes and scales as the lane's NVFP4 tiles, rows padded to 128, its global scale kept.
pub const Lane4 = struct {
    words: []u32,
    tiles: []u8,
    global: f32,
    n: usize,
    k: usize,

    /// Rows `rows` and inputs `cols` of `p`: inputs in whole 64-value groups (the lane's stage), scales intact.
    pub fn pack(gpa: std.mem.Allocator, p: Proj, rows: Share, cols: Share) !Lane4 {
        if (cols.lo % qmmf.group != 0 or cols.len % qmmf.group != 0) return error.SplitNotOnBlocks;
        var l = try slice.slice(gpa, p, span(rows), span(cols));
        defer l.deinit(gpa);
        const npad = nvfp4.padded(l.n);
        const words = try gpa.alloc(u32, npad / 64 * (l.k / qmmf.group) * 512);
        errdefer gpa.free(words);
        const tiles = try gpa.alloc(u8, npad * (l.k / 16));
        errdefer gpa.free(tiles);
        nvfp4.packWords(words, l.codes, l.n, l.k);
        nvfp4.packScales(tiles, l.scales, l.n, l.k);
        return .{ .words = words, .tiles = tiles, .global = l.global, .n = l.n, .k = l.k };
    }

    pub fn deinit(x: *Lane4, gpa: std.mem.Allocator) void {
        gpa.free(x.words);
        gpa.free(x.tiles);
        x.* = undefined;
    }
};

/// `p`'s share on the device as a single-slice NVFP4 lane weight (`sk = 1`, as the bf16 FFN pins its own).
pub fn lane(w: *Weights, p: Proj, rows: Share, cols: Share) !qmmf.Weight {
    var x = try Lane4.pack(w.gpa, p, rows, cols);
    defer x.deinit(w.gpa);
    const words = try w.upload(std.mem.sliceAsBytes(x.words));
    const tiles = try w.upload(x.tiles);
    return qmmf.pinned(nvfp4.weight(words, tiles, x.global, x.n, x.k), 1);
}

/// gate and up by the rank's rows, each its own weight (each has its own global scale); down by its inputs.
pub fn ffn(w: *Weights, f: names.nvfp4.Ffn, at: Rank) !weights.Ffn {
    const d = try slice.shapes(f.gate);
    const s = try partition.ffn(d.n, at.rank, at.world);
    const all: Share = .{ .lo = 0, .len = d.k };
    return .{
        .gate_up = try lane(w, f.gate, s, all),
        .up = try lane(w, f.up, s, all),
        .down = try lane(w, f.down, .{ .lo = 0, .len = d.k }, s),
        .width = s.len,
    };
}

/// The routed experts of one layer packed as Nvfp4Experts takes them, each cut to the rank's share of its width.
pub const HostExperts = struct {
    up: []u32, // [E][w/32][L/32][2][144]: gate and up
    down: []u32, // [E][L/32][w/32][1][144]
    up_scale: []f32, // [E][2]: gate's weight_scale_2, then up's
    down_scale: []f32, // [E]

    pub fn deinit(h: *HostExperts, gpa: std.mem.Allocator) void {
        gpa.free(h.up);
        gpa.free(h.down);
        gpa.free(h.up_scale);
        gpa.free(h.down_scale);
        h.* = undefined;
    }
};

/// Every expert's gate and up rows `share`, down's inputs `share` (whole 32-input blocks keep scale groups whole).
pub fn hostExperts(gpa: std.mem.Allocator, m: names.nvfp4.Moe, share: Share) !HostExperts {
    const w = share.len;
    const l = m.latent;
    if (w == 0 or share.lo % 32 != 0 or w % 32 != 0 or share.lo + w > m.width or l % 32 != 0) return error.SplitNotOnBlocks;
    const up_len = fx.bytes(1, w, l, 2) / 4;
    const down_len = fx.bytes(1, l, w, 1) / 4;
    var h: HostExperts = .{ .up = &.{}, .down = &.{}, .up_scale = &.{}, .down_scale = &.{} };
    errdefer h.deinit(gpa);
    h.up = try gpa.alloc(u32, m.experts * up_len);
    h.down = try gpa.alloc(u32, m.experts * down_len);
    h.up_scale = try gpa.alloc(f32, m.experts * 2);
    h.down_scale = try gpa.alloc(f32, m.experts);
    for (0..m.experts) |e| {
        const g = try packExpert(gpa, .{ try m.expert(e, "gate_proj"), try m.expert(e, "up_proj"), try m.expert(e, "down_proj") }, share, h.up[e * up_len ..][0..up_len], h.down[e * down_len ..][0..down_len]);
        h.up_scale[e * 2] = g[0];
        h.up_scale[e * 2 + 1] = g[1];
        h.down_scale[e] = g[2];
    }
    return h;
}

/// One expert's gate, up and down cut to `share` and packed into `up` and `down`; their three global scales.
pub fn packExpert(gpa: std.mem.Allocator, p: [3]Proj, share: Share, up: []u32, down: []u32) ![3]f32 {
    const l = (try slice.shapes(p[0])).k;
    const rows = span(share);
    const all: core.quant.slice.Span = .{ .from = 0, .to = l };
    var g = try slice.slice(gpa, p[0], rows, all);
    defer g.deinit(gpa);
    var u = try slice.slice(gpa, p[1], rows, all);
    defer u.deinit(gpa);
    var d = try slice.slice(gpa, p[2], all, rows);
    defer d.deinit(gpa);
    if (up.len != fx.bytes(1, share.len, l, 2) / 4 or down.len != fx.bytes(1, l, share.len, 1) / 4) return error.UnexpectedTensor;
    fx.packGateUp(up, .{ g.codes, g.scales }, .{ u.codes, u.scales }, share.len, l);
    fx.packOne(down, d.codes, d.scales, l, share.len);
    return .{ g.global, u.global, d.global };
}

/// Layer `l`'s MLP on rank `at`, for an NVFP4 build: the FP8 path's shapes, with the shared expert outside the stack.
pub fn mlp(w: *Weights, l: names.Layer, c: Config, at: Rank) !weights.Mlp {
    const all: Share = .{ .lo = 0, .len = c.hidden };
    switch (l.mlp) {
        .dense4 => |m| return .{
            .norm = try w.upload(l.post_attn_norm.bytes),
            .post_norm = try w.widen(m.post_norm),
            .post_norm_bf16 = try w.upload(m.post_norm.bytes),
            .body = .{ .dense = try ffn(w, m, at) },
        },
        .moe4 => |m| {
            const share = try partition.expert(c, at.rank, at.world);
            const norm = switch (m.shared) {
                inline else => |f| f.post_norm,
            };
            const shared = switch (m.shared) {
                .quant => |f| try ffn(w, f, at),
                .bf16 => |f| blk: {
                    const rows = try partition.ffn(f.gate.dim(0), at.rank, at.world);
                    break :blk weights.Ffn{
                        .gate_up = try w.projPin1(&.{.{ .p = .{ .bf16 = f.gate }, .rows = rows }}, all),
                        .up = try w.projPin1(&.{.{ .p = .{ .bf16 = f.up }, .rows = rows }}, all),
                        .down = try w.projPin1(&.{.{ .p = .{ .bf16 = f.down }, .rows = all }}, rows),
                        .width = rows.len,
                    };
                },
            };
            var h = try hostExperts(w.gpa, m, share);
            defer h.deinit(w.gpa);
            return .{
                .norm = try w.upload(l.post_attn_norm.bytes),
                .post_norm = try w.widen(norm),
                .post_norm_bf16 = try w.upload(norm.bytes),
                .body = .{ .moe = .{
                    .router = try w.upload(m.router.bytes),
                    .router_q = try w.proj(&.{.{ .p = .{ .bf16 = m.router }, .rows = .{ .lo = 0, .len = c.experts } }}, all),
                    .bias = try w.upload(m.bias.bytes),
                    .down_shared = try w.projPin1(&.{.{ .p = .{ .bf16 = m.latent_down }, .rows = .{ .lo = 0, .len = c.latent } }}, all),
                    .shared_gate = shared.gate_up,
                    .shared_up = shared.up,
                    .latent_up = try w.projPin1(&.{.{ .p = .{ .bf16 = m.latent_up }, .rows = all }}, .{ .lo = 0, .len = c.latent }),
                    .experts = .{
                        .format = .nvfp4,
                        .up = try w.upload(std.mem.sliceAsBytes(h.up)),
                        .down = try w.upload(std.mem.sliceAsBytes(h.down)),
                        .up_scale = try w.upload(std.mem.sliceAsBytes(h.up_scale)),
                        .down_scale = try w.upload(std.mem.sliceAsBytes(h.down_scale)),
                        .width = share.len,
                        .dims = c.latent,
                        .experts = c.experts,
                        .limit = c.swiglu_limit,
                    },
                    .shared_down = shared.down,
                    .shared_width = shared.width,
                } },
            };
        },
        else => return error.UnexpectedTensor,
    }
}

test {
    _ = @import("weights_nvfp4_test.zig");
}
