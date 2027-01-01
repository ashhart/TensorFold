//! TP rank weight bytes before load: weights.load header walk tracking each allocated store buffer.
const std = @import("std");
const core = @import("core");
const cuda = @import("cuda");
const config = @import("config.zig");
const names = @import("names.zig");
const cuts = @import("weights_cut.zig");
const fuse = @import("weights_fuse.zig");
const cuda_fitq2 = @import("cuda_fitq2.zig");

const Config = config.Config;
const Role = names.Role;
const Span = cuts.Span;
const Tensor = core.checkpoint.Tensor;

/// Store.alloc's own floor: a buffer is at least 16 bytes.
fn buffer(len: usize) u64 {
    return @max(len, 16);
}

/// An EXL3 group's buffers: trellis, suh and svh bytes.
pub const Parts = struct { trellis: usize, suh: usize, svh: usize };

/// An EXL3 group [np, k] (`tile` bytes a tile) as cuts.exl3 keeps it: `out` columns cut svh, `in` rows cut suh.
pub fn exl3Cut(k: usize, np: usize, tile: usize, out: ?usize, in: ?usize) Parts {
    if (in) |r| return .{ .trellis = (r / 16) * (np / 16) * tile, .suh = r * 2, .svh = np * 2 };
    const n = out orelse np;
    return .{ .trellis = (k / 16) * (n / 16) * tile, .suh = k * 2, .svh = n * 2 };
}

/// bf16 lane weight `rows` x `cols`: rows padded to 128-row blocks (modelopt.padded), as bf16Of stores.
pub fn plain(rows: usize, cols: usize) usize {
    return cuda.modelopt.padded(rows) * cols * 2;
}

/// Walk calling `sink.put(name, bytes)` for each buffer weights.load keeps for `rank` of `world`.
pub fn Walk(comptime Sink: type) type {
    return struct {
        ck: *core.Checkpoint,
        c: *const Config,
        rank: u32,
        world: u32,
        sink: Sink,
        buf: [256]u8 = undefined,
        nbuf: [256]u8 = undefined,

        const W = @This();

        fn put(w: *W, name: []const u8, len: usize) !void {
            try w.sink.put(name, buffer(len));
        }

        fn share(w: *const W, total: usize) ?Span {
            return if (w.world == 1) null else cuts.even(total, w.rank, w.world);
        }

        fn module(w: *W, i: u32, role: Role) ![]const u8 {
            return names.moduleName(&w.buf, i, role, null);
        }

        /// An EXL3 group's stored shape from its trellis header: tile bytes, padded width, the trellis's bytes.
        fn group(w: *W, m: []const u8) !?struct { tile: usize, np: usize, bytes: usize } {
            const name = try std.fmt.bufPrint(&w.nbuf, "{s}.trellis", .{m});
            if (w.c.quant != .exl3 or !w.ck.has(name)) return null;
            const t = try w.ck.get(name);
            if (t.rank != 3) return error.UnexpectedTensor;
            return .{ .tile = t.shape[2] * 2, .np = t.shape[1] * 16, .bytes = t.bytes.len };
        }

        fn exl3Parts(w: *W, m: []const u8, p: Parts) !void {
            try w.put(m, p.trellis);
            try w.put(try std.fmt.bufPrint(&w.nbuf, "{s}.suh", .{m}), p.suh);
            try w.put(try std.fmt.bufPrint(&w.nbuf, "{s}.svh", .{m}), p.svh);
        }

        fn isFp8(w: *W, m: []const u8) !bool {
            const name = try std.fmt.bufPrint(&w.nbuf, "{s}.weight_scale_inv", .{m});
            return w.ck.has(name);
        }

        fn fp8Parts(w: *W, m: []const u8, rows: usize, cols: usize) !void {
            try w.put(m, cuda.fp8.padded(rows) * cols);
            try w.put(try std.fmt.bufPrint(&w.nbuf, "{s}.weight_scale_inv", .{m}), cuda.fp8.padded(rows) * (cols / cuda.fp8.group) * 4);
        }

        /// Reader.linear: EXL3 group, FP8 block-128 codes + scales, else bf16 padded to 128-row blocks.
        fn linear(w: *W, m: []const u8, n: usize, k: usize) !void {
            if (try w.group(m)) |g| return w.exl3Parts(m, .{ .trellis = g.bytes, .suh = k * 2, .svh = g.np * 2 });
            if (try w.isFp8(m)) return w.fp8Parts(m, n, k);
            try w.put(m, plain(n, k));
        }

        /// cuts.linear: output rows `out` or input columns `in`; uncut as linear.
        fn cutLinear(w: *W, m: []const u8, n: usize, k: usize, out: []const Span, in: ?Span) !void {
            if (out.len == 0 and in == null) return w.linear(m, n, k);
            var rows: usize = 0;
            for (out) |s| rows += s.len();
            if (try w.group(m)) |g| return w.exl3Parts(m, if (in) |s| exl3Cut(k, g.np, g.tile, null, s.len()) else exl3Cut(k, g.np, g.tile, rows, null));
            if (try w.isFp8(m)) return if (in) |s| w.fp8Parts(m, n, s.len()) else w.fp8Parts(m, rows, k);
            if (in) |s| return w.put(m, plain(n, s.len()));
            try w.put(m, plain(rows, k));
        }

        /// Loader.cutLin.
        fn cutLin(w: *W, i: u32, role: Role, out: bool) !void {
            const nk = names.dims(w.c, role).linear;
            const m = try w.module(i, role);
            const s = w.share(if (out) nk[0] else nk[1]) orelse return w.linear(m, nk[0], nk[1]);
            if (out) try w.cutLinear(m, nk[0], nk[1], &.{s}, null) else try w.cutLinear(m, nk[0], nk[1], &.{}, s);
        }

        fn lin(w: *W, i: u32, role: Role) !void {
            const nk = names.dims(w.c, role).linear;
            try w.linear(try w.module(i, role), nk[0], nk[1]);
        }

        /// Loader.small: names.numel values as `size`-byte elements, under the tensor's name.
        fn small(w: *W, i: u32, role: Role, size: usize) !void {
            const m = try w.module(i, role);
            const bare = role == .kda_a_log or role == .kda_dt_bias or role == .router_bias;
            try w.put(if (bare) m else try std.fmt.bufPrint(&w.nbuf, "{s}.weight", .{m}), names.numel(w.c, role) * size);
        }

        /// Fused row-concatenated linear (weights_fuse.loadFused); returns true when fused.
        fn fusedOut(w: *W, label: []const u8, mods: []const []const u8, n: usize, k: usize, cut: ?Span) !bool {
            const rows = mods.len * (if (cut) |s| s.len() else n);
            return switch (try fuse.fuseKind(w.ck, w.c, mods, n, k, cut)) {
                .none => false,
                .fp8 => blk: {
                    try w.fp8Parts(label, rows, k);
                    break :blk true;
                },
                .bf16 => blk: {
                    try w.put(label, plain(rows, k));
                    break :blk true;
                },
            };
        }

        /// Loader.mlp under `prefix`: fused gate+up when possible, down split on input cols at TP (uncut rank 0).
        fn mlp(w: *W, prefix: []const u8, gate: Role, uncut: bool) !void {
            const nk = names.dims(w.c, gate).linear;
            const s: ?Span = if (uncut) null else w.share(nk[0]);
            var gb: [192]u8 = undefined;
            var ub: [192]u8 = undefined;
            var db: [192]u8 = undefined;
            var lb: [192]u8 = undefined;
            const gm = try std.fmt.bufPrint(&gb, "{s}gate_proj", .{prefix});
            const um = try std.fmt.bufPrint(&ub, "{s}up_proj", .{prefix});
            const dm = try std.fmt.bufPrint(&db, "{s}down_proj", .{prefix});
            if (s) |sp| try w.cutLinear(dm, nk[1], nk[0], &.{}, sp) else try w.linear(dm, nk[1], nk[0]);
            if (try w.fusedOut(try std.fmt.bufPrint(&lb, "{s}gate_up_proj", .{prefix}), &.{ gm, um }, nk[0], nk[1], s)) return;
            if (s) |sp| {
                try w.cutLinear(gm, nk[0], nk[1], &.{sp}, null);
                try w.cutLinear(um, nk[0], nk[1], &.{sp}, null);
            } else {
                try w.linear(gm, nk[0], nk[1]);
                try w.linear(um, nk[0], nk[1]);
            }
        }

        fn kda(w: *W, i: u32) !void {
            const n = names.dims(w.c, .kda_q_conv).conv[0];
            const d: usize = w.c.hidden;
            var b: [96]u8 = undefined;
            const qkv_t = try std.fmt.bufPrint(&b, "model.layers.{d}.attention.qkv_proj.trellis", .{i});
            if (!(w.c.quant == .exl3 and w.ck.has(qkv_t))) {
                const h = n / w.world;
                const s = w.share(n);
                var qb: [192]u8 = undefined;
                var kb: [192]u8 = undefined;
                var vb: [192]u8 = undefined;
                var fb: [192]u8 = undefined;
                var gb: [192]u8 = undefined;
                var lb: [192]u8 = undefined;
                const qn = try names.moduleName(&qb, i, .kda_q, null);
                const kn = try names.moduleName(&kb, i, .kda_k, null);
                const vn = try names.moduleName(&vb, i, .kda_v, null);
                const fn_ = try names.moduleName(&fb, i, .kda_f, null);
                const gn = try names.moduleName(&gb, i, .kda_g, null);
                const pfx = try std.fmt.bufPrint(&b, "model.layers.{d}.attention.", .{i});
                if (!try w.fusedOut(try std.fmt.bufPrint(&lb, "{s}qkv_fused", .{pfx}), &.{ qn, kn, vn }, n, d, s)) {
                    for ([_]Role{ .kda_q, .kda_k, .kda_v }) |r| try w.cutLin(i, r, true);
                }
                if (!try w.fusedOut(try std.fmt.bufPrint(&lb, "{s}fg_fused", .{pfx}), &.{ fn_, gn }, n, d, s)) {
                    for ([_]Role{ .kda_f, .kda_g }) |r| try w.cutLin(i, r, true);
                }
                try w.cutLin(i, .kda_b, true);
                try w.cutLin(i, .kda_o, false);
                try w.put(try std.fmt.bufPrint(&b, "model.layers.{d}.attention.conv", .{i}), 3 * h * w.c.conv * 4);
                if (w.world > 1) {
                    try w.put(try w.module(i, .kda_a_log), w.share(w.c.kda_heads).?.len() * 4);
                    try w.put(try w.module(i, .kda_dt_bias), w.share(n).?.len() * 4);
                } else {
                    try w.small(i, .kda_a_log, 4);
                    try w.small(i, .kda_dt_bias, 4);
                }
                return w.small(i, .kda_o_norm, 2);
            }
            const qkv = try std.fmt.bufPrint(&b, "model.layers.{d}.attention.qkv_proj", .{i});
            var cb: [96]u8 = undefined;
            const conv = try std.fmt.bufPrint(&cb, "model.layers.{d}.attention.conv1d.weight", .{i});
            if (w.world == 1) {
                try w.linear(qkv, 3 * n, w.c.hidden);
                for ([_]Role{ .kda_b, .kda_f, .kda_g, .kda_o }) |r| try w.lin(i, r);
                try w.put(conv, 3 * n * w.c.conv * 4);
                try w.small(i, .kda_a_log, 4);
                try w.small(i, .kda_dt_bias, 4);
                return w.small(i, .kda_o_norm, 2);
            }
            const h = n / w.world;
            const lo = w.rank * h;
            const sp = [3]Span{ .{ .lo = lo, .hi = lo + h }, .{ .lo = n + lo, .hi = n + lo + h }, .{ .lo = 2 * n + lo, .hi = 2 * n + lo + h } };
            try w.cutLinear(qkv, 3 * n, w.c.hidden, &sp, null);
            for ([_]Role{ .kda_b, .kda_f, .kda_g }) |r| try w.cutLin(i, r, true);
            try w.cutLin(i, .kda_o, false);
            try w.put(conv, 3 * h * w.c.conv * 4);
            try w.put(try w.module(i, .kda_a_log), w.share(w.c.kda_heads).?.len() * 4);
            try w.put(try w.module(i, .kda_dt_bias), w.share(n).?.len() * 4);
            try w.small(i, .kda_o_norm, 2);
        }

        fn mla(w: *W, i: u32) !void {
            try w.lin(i, .mla_kv_a);
            try w.small(i, .mla_kv_a_norm, 2);
            try w.cutLin(i, .mla_o, false);
            var wb: [96]u8 = undefined;
            if (w.ck.has(try std.fmt.bufPrint(&wb, "model.layers.{d}.attention.w_kc", .{i}))) {
                const h = w.c.mla_heads / w.world;
                try w.put(try std.fmt.bufPrint(&wb, "ling.{d}.absorb.wk", .{i}), @as(usize, h) * w.c.nope * w.c.kv_lora * 2);
                try w.put(try std.fmt.bufPrint(&wb, "ling.{d}.absorb.wv", .{i}), @as(usize, h) * w.c.v_dim * w.c.kv_lora * 2);
            } else try w.cutLin(i, .mla_kv_b, true);
            if (w.c.q_lora > 0) {
                try w.lin(i, .mla_q_a);
                try w.small(i, .mla_q_a_norm, 2);
                try w.cutLin(i, .mla_q_b, true);
            } else try w.cutLin(i, .mla_q, true);
            if (w.c.head_gate) try w.cutLin(i, .mla_gate, true);
            if (w.c.hasCsaIndexer()) {
                try w.lin(i, .idx_wq_b);
                try w.lin(i, .idx_wk);
                try w.lin(i, .idx_weights_proj);
                try w.small(i, .idx_k_norm_w, 4);
                const knb = if (w.c.index_k_norm_layernorm)
                    try std.fmt.bufPrint(&wb, "model.layers.{d}.attention.indexer.k_norm.bias", .{i})
                else
                    try std.fmt.bufPrint(&wb, "ling.{d}.idx.k_norm_zero", .{i});
                try w.put(knb, @as(usize, w.c.index_head_dim) * 4);
                if (w.c.index_weighted_pooling) try w.lin(i, .idx_wk_gate);
                const ape = if (w.c.index_weighted_pooling)
                    try std.fmt.bufPrint(&wb, "model.layers.{d}.attention.indexer.wk_gate_ape", .{i})
                else
                    try std.fmt.bufPrint(&wb, "ling.{d}.idx.ape_zero", .{i});
                try w.put(ape, @as(usize, w.c.index_compress_ratio) * w.c.index_head_dim * 4);
            }
        }

        /// Reader.exl3Experts / fp8Experts / fitq2 / bf16 lanes: per projection buffers.
        fn experts(w: *W, i: u32) !void {
            const c = w.c;
            const ni: usize = c.moe_inter;
            const d: usize = c.hidden;
            if (c.quant == .fitq2) {
                const idx = w.ck.fitq orelse return error.MissingFitq;
                const sz = try cuda_fitq2.layerBytes(idx, i, c.experts, ni, d, w.rank, w.world);
                if (sz.gu_sign > 0) try w.put(try std.fmt.bufPrint(&w.nbuf, "ling.{d}.fq2.gu_sign_in", .{i}), sz.gu_sign);
                if (sz.dn_sign > 0) try w.put(try std.fmt.bufPrint(&w.nbuf, "ling.{d}.fq2.dn_sign_in", .{i}), sz.dn_sign);
                try w.put(try std.fmt.bufPrint(&w.nbuf, "ling.{d}.fq2.blob", .{i}), sz.blob);
                try w.put(try std.fmt.bufPrint(&w.nbuf, "ling.{d}.fq2.descs", .{i}), sz.descs);
                return;
            }
            const ep = cuts.epRouted(c.*, w.world);
            if (ep and (c.experts == 0 or c.experts % w.world != 0)) return error.TpShape;
            const local_e = if (ep) c.experts / w.world else c.experts;
            const e_lo = if (ep) @as(usize, w.rank) * local_e else 0;
            const cut: ?Span = if (ep) null else w.share(ni);
            const rw = if (cut) |s| s.len() else ni;
            var eb: [192]u8 = undefined;
            const e0g = try names.moduleName(&eb, i, .expert_gate, @intCast(e_lo));
            if (try w.group(e0g) == null) {
                if (try w.isFp8(e0g)) {
                    const nb_w = rw / 128;
                    const nb_d = d / 128;
                    try w.put(try std.fmt.bufPrint(&w.nbuf, "model.layers.{d}.mlp.experts.up.fp8", .{i}), local_e * 2 * rw * d);
                    try w.put(try std.fmt.bufPrint(&w.nbuf, "model.layers.{d}.mlp.experts.up.scale", .{i}), local_e * 2 * nb_w * nb_d * 4);
                    try w.put(try std.fmt.bufPrint(&w.nbuf, "model.layers.{d}.mlp.experts.down.fp8", .{i}), local_e * d * rw);
                    try w.put(try std.fmt.bufPrint(&w.nbuf, "model.layers.{d}.mlp.experts.down.scale", .{i}), local_e * nb_d * nb_w * 4);
                    return;
                }
                for (0..local_e) |el| {
                    var pb: [96]u8 = undefined;
                    const pfx = try std.fmt.bufPrint(&pb, "model.layers.{d}.mlp.experts.{d}.", .{ i, e_lo + el });
                    if (cut) |s| {
                        var mb: [192]u8 = undefined;
                        try w.cutLinear(try std.fmt.bufPrint(&mb, "{s}gate_proj", .{pfx}), ni, d, &.{s}, null);
                        try w.cutLinear(try std.fmt.bufPrint(&mb, "{s}up_proj", .{pfx}), ni, d, &.{s}, null);
                        try w.cutLinear(try std.fmt.bufPrint(&mb, "{s}down_proj", .{pfx}), d, ni, &.{}, s);
                    } else try w.mlpWhole(pfx, ni, d);
                }
                return;
            }
            inline for (.{ "gate_proj", "up_proj", "down_proj" }, 0..) |proj, m| {
                const k = if (m < 2) d else ni;
                var trellis: usize = 0;
                var suh: usize = 0;
                var svh: usize = 0;
                for (0..local_e) |el| {
                    const g = (try w.group(try std.fmt.bufPrint(&eb, "model.layers.{d}.mlp.experts.{d}." ++ proj, .{ i, e_lo + el }))) orelse return error.MixedExperts;
                    // gate and up cut by tile columns, down by tile rows (cuts.expertTrellis); uncut: as stored
                    const p: Parts = if (cut) |s| (if (m < 2) exl3Cut(k, g.np, g.tile, s.len(), null) else exl3Cut(k, g.np, g.tile, null, s.len())) else .{ .trellis = g.bytes, .suh = k * 2, .svh = g.np * 2 };
                    trellis += p.trellis;
                    suh += p.suh;
                    svh += p.svh;
                }
                const base = "model.layers.{d}.mlp.experts." ++ proj;
                try w.put(try std.fmt.bufPrint(&w.nbuf, base ++ ".trellis", .{i}), trellis);
                try w.put(try std.fmt.bufPrint(&w.nbuf, base ++ ".trellis_ptrs", .{i}), local_e * 8);
                try w.put(try std.fmt.bufPrint(&w.nbuf, base ++ ".k2", .{i}), local_e * 4);
                try w.put(try std.fmt.bufPrint(&w.nbuf, base ++ ".suh", .{i}), suh);
                try w.put(try std.fmt.bufPrint(&w.nbuf, base ++ ".svh", .{i}), svh);
            }
        }

        /// Reader.mlp: gate and up [width, dims], down [dims, width], uncut.
        fn mlpWhole(w: *W, prefix: []const u8, width: usize, dims: usize) !void {
            inline for (.{ "gate_proj", "up_proj", "down_proj" }, 0..) |p, j| {
                var b: [192]u8 = undefined;
                const m = try std.fmt.bufPrint(&b, "{s}{s}", .{ prefix, p });
                if (j < 2) try w.linear(m, width, dims) else try w.linear(m, dims, width);
            }
        }

        fn layer(w: *W, i: u32) !void {
            const c = w.c;
            try w.small(i, .attn_norm, 2);
            try w.small(i, .mlp_norm, 2);
            switch (c.kind(i)) {
                .kda => try w.kda(i),
                .mla => try w.mla(i),
            }
            var b: [64]u8 = undefined;
            if (!c.isMoe(i)) return w.mlp(try std.fmt.bufPrint(&b, "model.layers.{d}.mlp.", .{i}), .dense_gate, false);
            try w.small(i, .router, 2);
            if (c.expert_bias) try w.small(i, .router_bias, 4);
            try w.experts(i);
            const sh_r0 = cuts.sharedRank0Only(c.*, w.world);
            if (c.shared_inter > 0 and (!sh_r0 or w.rank == 0)) try w.mlp(try std.fmt.bufPrint(&b, "model.layers.{d}.mlp.shared_experts.", .{i}), .shared_gate, sh_r0);
        }

        /// Every backbone layer (the MTP layer is never loaded), then the embeddings, final norm and head.
        pub fn all(w: *W) !void {
            for (0..w.c.layers) |i| try w.layer(@intCast(i));
            const vd = names.dims(w.c, .embed).linear;
            try w.put("model.word_embeddings.weight", vd[0] * vd[1] * 2);
            try w.put("model.norm.weight", names.numel(w.c, .final_norm) * 2);
            if (w.c.tie) return;
            const hd = names.dims(w.c, .lm_head).linear;
            if (w.share(hd[0])) |s| try w.cutLinear("lm_head", hd[0], hd[1], &.{s}, null) else try w.linear("lm_head", hd[0], hd[1]);
        }
    };
}

const Sum = struct {
    total: u64 = 0,
    fn put(s: *Sum, _: []const u8, bytes: u64) !void {
        s.total += bytes;
    }
};

/// Bytes rank `rank` of `world` keeps on its GPU for the checkpoint `ck`, as weights.load allocates them.
pub fn rankBytes(ck: *core.Checkpoint, c: *const Config, rank: u32, world: u32) !u64 {
    var w: Walk(*Sum) = .{ .ck = ck, .c = c, .rank = rank, .world = world, .sink = undefined };
    var s: Sum = .{};
    w.sink = &s;
    try w.all();
    return s.total;
}

/// rankBytes for the checkpoint at `dir`: its config and tensor headers, no weight bytes read.
pub fn rankBytesAt(gpa: std.mem.Allocator, io: std.Io, dir: []const u8, rank: u32, world: u32) !u64 {
    var why: config.Why = .{};
    var opened = try @import("weights.zig").open(gpa, io, dir, &why);
    defer opened.ck.close();
    return rankBytes(&opened.ck, &opened.c, rank, world);
}

test "cut sizes: a 64-row plain projection pads to 128 rows a rank; svh follows output cuts, suh input cuts" {
    // b_proj [64, 4096] at TP=2: 32 rows a rank, stored as one 128-row block
    try std.testing.expectEqual(@as(usize, 1_048_576), plain(32, 4096));
    try std.testing.expectEqual(@as(usize, 1_048_576), plain(64, 4096));
    try std.testing.expectEqual(@as(usize, 2 * 1_048_576), plain(129, 4096));
    // an expert's down projection [4096, 1024] cut to 512 input rows: suh 512 values, svh whole, half the tiles
    const tile = 16 * 16 * 3 / 8; // 3 bits a weight
    const down = exl3Cut(1024, 4096, tile, null, 512);
    try std.testing.expectEqual(Parts{ .trellis = 32 * 256 * tile, .suh = 1024, .svh = 8192 }, down);
    // its gate projection [1024, 4096] cut to 512 output columns: svh 512 values, suh whole
    const gate = exl3Cut(4096, 1024, tile, 512, null);
    try std.testing.expectEqual(Parts{ .trellis = 256 * 32 * tile, .suh = 8192, .svh = 1024 }, gate);
    // uncut: the stored group
    try std.testing.expectEqual(Parts{ .trellis = 256 * 64 * tile, .suh = 8192, .svh = 2048 }, exl3Cut(4096, 1024, tile, null, null));
    try std.testing.expectEqual(@as(u64, 16), buffer(4));
}
