//! A TP rank's MiniMax-M3.1-Flash weights from a published EXL3 pack: EXL3 projections and experts, the rest as stored.

const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");
const cfg = @import("config.zig");
const names = @import("names.zig");
const shard = @import("cuda_shard.zig");
const exl3 = @import("cuda_exl3.zig");

const Tensor = core.checkpoint.Tensor;
/// An EXL3 projection (cuda.exl3.Dense).
pub const Linear = cuda.exl3.Weight;
/// A lane weight (cuda.qmmf): the bf16 indexer here, the release's MXFP8 in dspark/.
pub const Mx = cuda.qmmf.Weight;

/// The checkpoint's text tensors sit under this prefix; the vision tower beside it.
pub const prefix = names.exl3_root;

/// q, k, v by the rank's heads, o by its rows; its index q heads | index k as one bf16 lane weight; the head norms.
pub const Attention = struct { q: Linear, k: Linear, v: Linear, o: Linear, index: Mx, q_norm: u64, k_norm: u64, iq_norm: u64, ik_norm: u64 };
/// gate and up by the rank's intermediate columns, down by its rows.
pub const Mlp = struct { gate: Linear, up: Linear, down: Linear };
/// dspark/'s MLP: gate | up of the rank's rows stacked, down by its columns (MXFP8 lane weights).
pub const MxMlp = struct { gu: Mx, down: Mx };
/// The fp32 router [experts][hidden] and its score bias, the rank's share of the routed experts, the shared expert.
pub const Moe = struct { router: u64, bias: u64, routed: cuda.experts.Layer, shared: Mlp };
pub const Layer = struct { in_norm: u64, post_norm: u64, attn: Attention, ffn: union(enum) { dense: Mlp, moe: Moe } };

pub const Weights = struct {
    gpa: std.mem.Allocator,
    config: cfg.Config,
    share: shard.Share,
    embed: u64 = 0, // bf16 [vocab][hidden], whole on every rank
    norm: u64 = 0, // the final norm, bf16 [hidden]
    head: Linear = undefined, // this rank's vocabulary columns of the 8-bit head
    layers: []Layer = &.{},
    buffers: std.ArrayList(cuda.DeviceBuffer) = .empty,
    bytes: u64 = 0, // device bytes the weights hold

    pub fn deinit(w: *Weights) void {
        for (w.buffers.items) |*b| b.free();
        w.buffers.deinit(w.gpa);
        w.gpa.free(w.layers);
        w.* = undefined;
    }
};

/// A load's device side: the uploads' stream, the dense EXL3 kernels whose scratch each weight sizes.
pub const Tools = struct { d: *const cuda.Driver, stream: cuda.Stream, dense: *cuda.exl3.Dense };

/// Rows and columns ([lo, hi), null: all) of a stored MXFP8 projection, its whole shape if given: a stacked part.
pub const MxPart = struct { name: []const u8, rows: ?[2]usize = null, cols: ?[2]usize = null, dims: ?[2]usize = null };

pub const Loader = struct {
    gpa: std.mem.Allocator,
    t: Tools,
    w: *Weights,
    ck: *core.Checkpoint,
    name_buf: [256]u8 = undefined,

    /// A device copy of `bytes`, owned by the weights.
    pub fn put(L: *Loader, bytes: []const u8) !u64 {
        const b = try cuda.DeviceBuffer.fromHost(L.t.d, bytes);
        errdefer {
            var owned = b;
            owned.free();
        }
        try L.w.buffers.append(L.gpa, b);
        L.w.bytes += b.len;
        return b.ptr;
    }

    pub fn name(L: *Loader, comptime fmt: []const u8, args: anytype) ![]const u8 {
        return std.fmt.bufPrint(&L.name_buf, fmt, args);
    }

    pub fn get(L: *Loader, comptime fmt: []const u8, args: anytype) !Tensor {
        return L.ck.get(try L.name(fmt, args));
    }

    /// A tensor of `dtype` with exactly `dims`.
    pub fn expect(L: *Loader, comptime fmt: []const u8, args: anytype, dtype: core.checkpoint.DType, dims: []const usize) !Tensor {
        return L.want(try L.name(fmt, args), dtype, dims);
    }

    /// `expect` for a name already spelled (the shared names map's emits).
    pub fn want(L: *Loader, path: []const u8, dtype: core.checkpoint.DType, dims: []const usize) !Tensor {
        const t = try L.ck.get(path);
        if (t.dtype != dtype or t.rank != dims.len or !std.mem.eql(usize, t.shape[0..t.rank], dims)) {
            std.log.err("minimax_m3: {s} is not {s}{any}", .{ path, @tagName(dtype), dims });
            return error.UnexpectedMiniMaxTensor;
        }
        return t;
    }

    /// A bf16 vector of `n` as stored, on the device.
    fn vectorAt(L: *Loader, path: []const u8, n: usize) !u64 {
        const t = try L.want(path, .bf16, &.{n});
        return L.put(t.bytes);
    }

    /// MXFP8 parts (e4m3 `.weight` [n, k], e8m0 `.weight_scale_inv` [n, k/32]) cut and stacked as one lane weight.
    pub fn mx(L: *Loader, parts: []const MxPart) !Mx {
        var total: usize = 0;
        var k: usize = 0;
        for (parts, 0..) |p, i| {
            const w = try L.get("{s}.weight", .{p.name});
            if (w.dtype != .f8_e4m3 or w.rank != 2) return error.UnexpectedMiniMaxTensor;
            if (p.dims) |d| if (w.dim(0) != d[0] or w.dim(1) != d[1]) {
                std.log.err("minimax_m3: {s} is [{d}, {d}], not [{d}, {d}]", .{ p.name, w.dim(0), w.dim(1), d[0], d[1] });
                return error.UnexpectedMiniMaxTensor;
            };
            const rows = p.rows orelse [2]usize{ 0, w.dim(0) };
            const cols = p.cols orelse [2]usize{ 0, w.dim(1) };
            if (rows[1] > w.dim(0) or cols[1] > w.dim(1) or rows[0] >= rows[1] or cols[0] >= cols[1]) return error.UnexpectedMiniMaxTensor;
            if (cols[0] % 64 != 0 or (cols[1] - cols[0]) % 64 != 0 or (rows[1] - rows[0]) % 64 != 0) return error.UnexpectedMiniMaxTensor;
            if (i == 0) k = cols[1] - cols[0] else if (k != cols[1] - cols[0]) return error.UnexpectedMiniMaxTensor;
            total += rows[1] - rows[0];
        }
        const codes = try L.gpa.alloc(u8, total * k);
        defer L.gpa.free(codes);
        const scales = try L.gpa.alloc(u8, total * k / 32);
        defer L.gpa.free(scales);
        var at: usize = 0;
        for (parts) |p| {
            const w = try L.get("{s}.weight", .{p.name});
            const s = try L.get("{s}.weight_scale_inv", .{p.name});
            if (s.dtype != .u8 or s.rank != 2 or s.dim(0) != w.dim(0) or s.dim(1) != w.dim(1) / 32) return error.UnexpectedMiniMaxTensor;
            const kk = w.dim(1);
            const rows = p.rows orelse [2]usize{ 0, w.dim(0) };
            const cols = p.cols orelse [2]usize{ 0, kk };
            for (rows[0]..rows[1]) |r| {
                @memcpy(codes[at * k ..][0..k], w.bytes[r * kk + cols[0] ..][0..k]);
                @memcpy(scales[at * (k / 32) ..][0 .. k / 32], s.bytes[r * (kk / 32) + cols[0] / 32 ..][0 .. k / 32]);
                at += 1;
            }
        }
        const npad = cuda.mxfp8.padded(total);
        const pc = try L.gpa.alloc(u8, npad * k);
        defer L.gpa.free(pc);
        cuda.mxfp8.packCodes(pc, codes, total, k);
        const ps = try L.gpa.alloc(u8, npad * k / 32);
        defer L.gpa.free(ps);
        cuda.mxfp8.packScales(ps, scales, total, k);
        const dc = try L.put(pc);
        const ds = try L.put(ps);
        return cuda.mxfp8.weight(dc, ds, total, k);
    }

    /// The rank's side of `names.layer`'s calls: each name lands in its layer's field.
    const Sink = struct {
        L: *Loader,
        i: u32,
        w: *Weights = undefined, // top-level calls only
        l: Layer = .{ .in_norm = 0, .post_norm = 0, .attn = undefined, .ffn = undefined },
        mlp: Mlp = undefined,
        moe: Moe = undefined,
        shared: Mlp = undefined,
        iq: Tensor = undefined,
        ik: Tensor = undefined,

        /// The index q|index k heads packed as one bf16 lane weight once `ik` is in.
        fn index(s: *Sink) !Mx {
            const L = s.L;
            const c = &L.w.config;
            const share = L.w.share;
            const h: usize = c.hidden;
            var rows: std.ArrayList(u16) = .empty;
            defer rows.deinit(L.gpa);
            try exl3.f16Rows(L.gpa, s.iq, share.kv.lo * c.index_dim, share.kv.hi * c.index_dim, &rows); // index head h goes with key head h
            try exl3.f16Rows(L.gpa, s.ik, 0, c.index_dim, &rows);
            const n = (share.kv.len() + 1) * c.index_dim;
            const tiles = try L.gpa.alloc(u16, cuda.mxfp8.padded(n) * h);
            defer L.gpa.free(tiles);
            cuda.qmmf.packBf16(tiles, rows.items, n, h);
            return cuda.modelopt.bf16Weight(try L.put(std.mem.sliceAsBytes(tiles)), n, h);
        }

        /// A gate/up/down leg of `inter` cut to `span` of its intermediate; `down` runs by the span's rows.
        fn leg(s: *Sink, path: []const u8, down: bool, inter: usize, span: shard.Span) !Linear {
            const h: usize = s.L.w.config.hidden;
            return if (down)
                exl3.linear(s.L, path, h, inter, .{ .rows = span })
            else
                exl3.linear(s.L, path, inter, h, .{ .cols = span });
        }

        pub fn put(s: *Sink, path: []const u8, role: names.Role, kind: names.Kind) !void {
            _ = kind; // the role decides how the path is read
            const L = s.L;
            const c = &L.w.config;
            const share = L.w.share;
            const D: usize = c.head_dim;
            const h: usize = c.hidden;
            switch (role) {
                .embed => s.w.embed = try L.put((try L.want(path, .bf16, &.{ c.vocab, h })).bytes),
                .final_norm => s.w.norm = try L.vectorAt(path, h),
                .head => s.w.head = try exl3.linear(L, path, c.vocab, h, .{ .cols = .{ .lo = share.vocab.lo, .hi = share.vocab.hi } }),
                .in_norm => s.l.in_norm = try L.vectorAt(path, h),
                .post_norm => s.l.post_norm = try L.vectorAt(path, h),
                .index_q_proj => s.iq = try L.want(path, .f16, &.{ c.index_heads * c.index_dim, h }),
                .index_k_proj => {
                    s.ik = try L.want(path, .f16, &.{ c.index_dim, h });
                    s.l.attn.index = try s.index();
                },
                .q_proj => {
                    const q = share.queries(c);
                    s.l.attn.q = try exl3.linear(L, path, c.heads * D, h, .{ .cols = .{ .lo = q.lo * D, .hi = q.hi * D } });
                },
                .k_proj, .v_proj => {
                    const kv: shard.Span = .{ .lo = share.kv.lo * D, .hi = share.kv.hi * D };
                    const w = try exl3.linear(L, path, c.kv_heads * D, h, .{ .cols = kv });
                    if (role == .k_proj) s.l.attn.k = w else s.l.attn.v = w;
                },
                .o_proj => {
                    const q = share.queries(c);
                    s.l.attn.o = try exl3.linear(L, path, h, c.heads * D, .{ .rows = .{ .lo = q.lo * D, .hi = q.hi * D } });
                },
                .q_norm => s.l.attn.q_norm = try L.vectorAt(path, D),
                .k_norm => s.l.attn.k_norm = try L.vectorAt(path, D),
                .index_q_norm => s.l.attn.iq_norm = try L.vectorAt(path, c.index_dim),
                .index_k_norm => s.l.attn.ik_norm = try L.vectorAt(path, c.index_dim),
                .dense_gate => s.mlp.gate = try s.leg(path, false, c.dense_intermediate, share.dense),
                .dense_up => s.mlp.up = try s.leg(path, false, c.dense_intermediate, share.dense),
                .dense_down => s.mlp.down = try s.leg(path, true, c.dense_intermediate, share.dense),
                .router => s.moe.router = try L.put((try L.want(path, .f32, &.{ c.experts, h })).bytes),
                .router_bias => s.moe.bias = try L.put((try L.want(path, .f32, &.{c.experts})).bytes),
                .shared_gate => s.shared.gate = try s.leg(path, false, c.shared_intermediate, share.shared),
                .shared_up => s.shared.up = try s.leg(path, false, c.shared_intermediate, share.shared),
                .shared_down => s.shared.down = try s.leg(path, true, c.shared_intermediate, share.shared),
                .experts => s.moe.routed = try exl3.experts(L, s.i),
                else => return error.UnexpectedRole,
            }
        }

        /// The layer as the emitted names left it.
        fn out(s: *Sink, moe: bool) Layer {
            var l = s.l;
            if (moe) {
                s.moe.shared = s.shared;
                l.ffn = .{ .moe = s.moe };
            } else l.ffn = .{ .dense = s.mlp };
            return l;
        }
    };

    fn layer(L: *Loader, i: u32) !Layer {
        var s: Sink = .{ .L = L, .i = i };
        try names.layer(.exl3, &L.w.config, i, &s);
        return s.out(L.w.config.layer[i].moe);
    }
};

/// Load a rank's weights; `total_layers` is the checkpoint's layer count and audits leftovers only on full loads.
pub fn load(gpa: std.mem.Allocator, io: std.Io, tools: Tools, dir: []const u8, c: cfg.Config, share: shard.Share, layers: []const u32, total_layers: u32) !Weights {
    if (c.layers > total_layers) return error.BadLayer;
    var w: Weights = .{ .gpa = gpa, .config = c, .share = share };
    errdefer w.deinit();
    var ck = try core.Checkpoint.openModelPrefix(gpa, io, dir, prefix); // the vision tower's and drafters' names are not the LM's
    defer core.checkpoint.cache.close(&ck);
    var L: Loader = .{ .gpa = gpa, .t = tools, .w = &w, .ck = &ck };
    w.layers = try gpa.alloc(Layer, layers.len);
    const readers = try core.checkpoint_read_ahead.optInReaders();
    for (layers, w.layers) |i, *l| {
        var reading = try @import("cuda_load_prefetch.zig").begin(&ck, i, readers);
        defer reading.deinit();
        if (i >= c.layers) return error.BadLayer;
        l.* = try L.layer(i);
        _ = try reading.check();
        ck.release(); // the pages read so far, before they crowd the device's allocations
    }
    var t: Loader.Sink = .{ .L = &L, .i = 0, .w = &w };
    try names.top(.exl3, &t);
    try tools.stream.synchronize();
    // only a whole-model load refuses leftovers: a thin check leaves deeper layers unbound on purpose
    try refuseLeftovers(&ck, isFullLoad(total_layers, layers));
    return w;
}

/// True when `layers` covers every checkpoint layer 0..total_layers with no gaps or duplicates.
pub fn isFullLoad(total_layers: u32, layers: []const u32) bool {
    if (layers.len != total_layers) return false;
    for (layers, 0..) |l, i| if (l != i) return false;
    return true;
}

/// `ck` with LM-prefixed names `get` never took, refused; `full` is false for a thin layer-prefix check.
pub fn refuseLeftovers(ck: *const core.Checkpoint, full: bool) !void {
    if (!full) return;
    var n: usize = 0;
    for (ck.files.items) |*f| for (f.names.keys()) |k| {
        if (!std.mem.startsWith(u8, k, prefix) or ck.used.contains(k)) continue;
        if (n < 5 and !@import("builtin").is_test) std.log.err("unused checkpoint tensor {s}", .{k});
        n += 1;
    };
    if (n != 0) return error.UnusedMinimaxTensors;
}

test "a stray high-index language_model layer tensor refuses a full load; a thin load and other towers do not trip" {
    const fixture = core.checkpoint_fixture;
    const a = std.testing.allocator;
    const io = std.testing.io;
    var tmp = std.testing.tmpDir(.{});
    defer tmp.cleanup();
    const data: [4]u16 = @splat(0x3f80);
    const entries = [_]fixture.Entry{
        .{ .name = "language_model.model.embed_tokens.weight", .dtype = "BF16", .shape = &.{4}, .bytes = std.mem.sliceAsBytes(&data) },
        .{ .name = "language_model.model.layers.0.self_attn.q_proj.weight", .dtype = "BF16", .shape = &.{4}, .bytes = std.mem.sliceAsBytes(&data) },
        .{ .name = "vision_tower.patch_embed.weight", .dtype = "BF16", .shape = &.{4}, .bytes = std.mem.sliceAsBytes(&data) },
        .{ .name = "drafter.model.layers.0.self_attn.q_proj.weight", .dtype = "BF16", .shape = &.{4}, .bytes = std.mem.sliceAsBytes(&data) },
        .{ .name = "language_model.model.layers.99.self_attn.q_proj.weight", .dtype = "BF16", .shape = &.{4}, .bytes = std.mem.sliceAsBytes(&data) },
    };
    try fixture.write(a, io, tmp.dir, "model.safetensors", &entries);
    const dir = try std.fmt.allocPrint(a, ".zig-cache/tmp/{s}", .{tmp.sub_path});
    defer a.free(dir);
    // openModelPrefix indexes only LM-prefixed names; openModel also ignores non-LM towers inside refuseLeftovers
    for ([_]bool{ true, false }) |scoped| {
        var ck = if (scoped) try core.Checkpoint.openModelPrefix(a, io, dir, prefix) else try core.Checkpoint.openModel(a, io, dir);
        defer ck.close();
        try std.testing.expectEqual(!scoped, ck.has("vision_tower.patch_embed.weight"));
        try std.testing.expectEqual(!scoped, ck.has("drafter.model.layers.0.self_attn.q_proj.weight"));
        try std.testing.expect(ck.has(prefix ++ "model.layers.99.self_attn.q_proj.weight"));
        _ = try ck.expect(prefix ++ "model.embed_tokens.weight", .bf16, &.{4});
        _ = try ck.expect(prefix ++ "model.layers.0.self_attn.q_proj.weight", .bf16, &.{4});
        try std.testing.expectError(error.UnusedMinimaxTensors, refuseLeftovers(&ck, true));
        try refuseLeftovers(&ck, false); // a thin check leaves the same names unbound on purpose
        _ = try ck.expect(prefix ++ "model.layers.99.self_attn.q_proj.weight", .bf16, &.{4});
        try refuseLeftovers(&ck, true); // tower and drafter names are excluded: nothing left over
    }
    try std.testing.expect(isFullLoad(3, &.{ 0, 1, 2 }));
    try std.testing.expect(!isFullLoad(3, &.{ 0, 1 }));
    try std.testing.expect(!isFullLoad(3, &.{ 0, 1, 1 }));
    try std.testing.expect(!isFullLoad(3, &.{ 0, 2, 1 }));
}
