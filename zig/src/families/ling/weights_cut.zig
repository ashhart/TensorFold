//! A TP rank's share of Ling's tensors: EXL3 by whole 128-wide blocks (output columns, input rows), bf16 by rows.
const std = @import("std");
const cuda = @import("cuda");
const core = @import("core");
const config = @import("config.zig");
const proj = @import("weights_proj.zig");

const Reader = proj.Reader;
const Proj = proj.Proj;
const Tensor = core.checkpoint.Tensor;

/// [lo, hi) of an axis.
pub const Span = struct {
    lo: usize,
    hi: usize,

    pub fn len(s: Span) usize {
        return s.hi - s.lo;
    }
};

/// Linear [n, k] slice: output rows in `out` spans (empty: all rows) and input cols `in` (null: all).
pub const Cut = struct { out: []const Span = &.{}, in: ?Span = null };

/// Rank `rank`'s even share of `total`.
pub fn even(total: usize, rank: usize, world: usize) Span {
    const w = total / world;
    return .{ .lo = rank * w, .hi = (rank + 1) * w };
}

/// Whether routed MoE shards by expert range [e_lo, e_hi) keeping full moe_inter (FITQ2 or unaligned TP cut).
pub fn epRouted(c: config.Config, world: u32) bool {
    if (world <= 1) return false;
    return c.quant == .fitq2 or (c.moe_inter % (world * 128) != 0);
}

/// Whether the shared expert stays uncut on rank 0 only (when shared_inter / world is not 128-aligned).
pub fn sharedRank0Only(c: config.Config, world: u32) bool {
    if (world <= 1 or c.shared_inter == 0) return false;
    return c.shared_inter % (world * 128) != 0;
}

/// A rank's config: heads and widths divided by the world, with EP routed MoE or rank-0 shared when needed.
pub fn rankConfig(c: config.Config, world: u32, why: *config.Why) !config.Config {
    if (world == 1) return c;
    if (world != 2 and world != 4 and world != 8) {
        why.set("TP over {d} ranks is not supported (use 1, 2, 4 or 8)", .{world});
        return error.TpWorld;
    }
    if (c.quant == .nvfp4) {
        why.set("TP over {d} ranks reads bf16, FP8 block-128, EXL3 or FITQ 2.0 packs only", .{world});
        return error.TpFormat;
    }
    const ep = epRouted(c, world);
    const sh_r0 = sharedRank0Only(c, world);
    var r = c;
    r.kda_heads = c.kda_heads / world;
    r.mla_heads = c.mla_heads / world;
    r.dense_inter = c.dense_inter / world;
    r.moe_inter = if (ep) c.moe_inter else c.moe_inter / world;
    r.shared_inter = if (sh_r0) c.shared_inter else c.shared_inter / world;
    const parts = [_]struct { []const u8, u32, u32, u32 }{
        .{ "KDA heads x 128", c.kda_heads * c.kda_dim, r.kda_heads * c.kda_dim, 1 },
        .{ "MLA heads x qk", c.mla_heads * c.qkDim(), r.mla_heads * c.qkDim(), 1 },
        .{ "intermediate_size", c.dense_inter, r.dense_inter, @intFromBool(c.dense_layers > 0) },
        .{ "moe_intermediate_size", c.moe_inter, r.moe_inter, @intFromBool(!ep) },
        .{ "the shared expert's width", c.shared_inter, r.shared_inter, @intFromBool(c.shared_inter > 0 and !sh_r0) },
        .{ "vocab_size", c.vocab, c.vocab / world, 1 },
    };
    for (parts) |p| if (p[3] == 1 and (p[1] % world != 0 or p[2] * world != p[1] or p[2] % 128 != 0 or p[2] == 0)) {
        why.set("{s} {d} does not split into {d} shares of whole 128-wide blocks", .{ p[0], p[1], world });
        return error.TpShape;
    };
    if (ep and (c.experts == 0 or c.experts % world != 0 or c.moe_inter % 128 != 0 or c.moe_inter == 0)) {
        why.set("EP={d} requires experts ({d}) divisible by {d} and 128-aligned moe_intermediate_size ({d})", .{ world, c.experts, world, c.moe_inter });
        return error.TpShape;
    }
    if (sh_r0 and (c.shared_inter % 128 != 0 or c.shared_inter == 0)) {
        why.set("rank-0 shared expert requires 128-aligned shared_inter ({d})", .{c.shared_inter});
        return error.TpShape;
    }
    if (c.kda_heads % world != 0 or c.mla_heads % world != 0) {
        why.set("{d} KDA and {d} MLA heads do not split over {d} ranks", .{ c.kda_heads, c.mla_heads, world });
        return error.TpShape;
    }
    return r;
}

fn blocks(s: Span) !void {
    if (s.lo % 128 != 0 or s.hi % 128 != 0 or s.hi <= s.lo) return error.TpCut;
}

/// `t` [rows][row bytes] cut to rows `s` (and the shape to match).
fn rowsOf(t: Tensor, s: Span) Tensor {
    var u = t;
    const row = t.bytes.len / t.shape[0];
    u.bytes = t.bytes[s.lo * row .. s.hi * row];
    u.shape[0] = s.len();
    return u;
}

/// Linear `module` [n, k], cut; whole when the cut is empty (the TP=1 path, as Reader.linear reads it).
pub fn linear(r: *Reader, module: []const u8, n: usize, k: usize, cut: Cut) !Proj {
    if (cut.out.len == 0 and cut.in == null) return r.linear(module, n, k);
    var b: [256]u8 = undefined;
    const trellis = try std.fmt.bufPrint(&b, "{s}.trellis", .{module});
    if (r.c.quant == .exl3 and r.ck.has(trellis)) return .{ .exl3 = try exl3(r, module, n, k, cut) };
    const sc = try std.fmt.bufPrint(&b, "{s}.weight_scale_inv", .{module});
    if (r.ck.has(sc)) return fp8(r, module, n, k, cut);
    if (r.c.format(module) == .nvfp4) return error.TpFormat;
    return plain(r, module, n, k, cut);
}

/// Block-128 FP8 E4M3 linear cut by 128-aligned output rows or input columns.
fn fp8(r: *Reader, module: []const u8, n: usize, k: usize, cut: Cut) !Proj {
    var b: [256]u8 = undefined;
    const w = try r.ck.get(try std.fmt.bufPrint(&b, "{s}.weight", .{module}));
    if (!w.is(.f8_e4m3, &.{ n, k })) return error.UnexpectedTensor;
    const nb = (n + cuda.fp8.block - 1) / cuda.fp8.block;
    const kb = (k + cuda.fp8.block - 1) / cuda.fp8.block;
    const sc = try r.ck.get(try std.fmt.bufPrint(&b, "{s}.weight_scale_inv", .{module}));
    if (!sc.is(.f32, &.{ nb, kb })) return error.UnexpectedTensor;
    const inv = try r.gpa.alloc(f32, nb * kb);
    defer r.gpa.free(inv);
    @memcpy(std.mem.sliceAsBytes(inv), sc.bytes);
    if (cut.in) |s| {
        if (cut.out.len != 0 or s.hi > k) return error.TpCut;
        try blocks(s);
        const cols = s.len();
        const sliced = try r.gpa.alloc(u8, n * cols);
        defer r.gpa.free(sliced);
        for (0..n) |row| @memcpy(sliced[row * cols ..][0..cols], w.bytes[row * k + s.lo ..][0..cols]);
        return r.fp8Of(module, sliced, inv, n, k, 0, s.lo, n, cols);
    }
    if (cut.out.len != 1) return error.TpCut;
    const s = cut.out[0];
    if (s.hi > n) return error.TpCut;
    try blocks(s);
    const rows = s.len();
    return r.fp8Of(module, w.bytes[s.lo * k .. s.hi * k], inv, n, k, s.lo, 0, rows, k);
}

/// An EXL3 linear's cut as its own stored matrix: each tile row's spans of tile columns, or whole tile rows.
fn exl3(r: *Reader, module: []const u8, n: usize, k: usize, cut: Cut) !cuda.exl3.Weight {
    const g = try Reader.exl3Group(r.ck, module, n, k, r.c.codebook);
    const tile = g.trellis.shape[2] * 2;
    const nt = g.n / 16;
    var host: std.ArrayList(u8) = .empty;
    defer host.deinit(r.gpa);
    var sv: std.ArrayList(u8) = .empty;
    defer sv.deinit(r.gpa);
    var su: []const u8 = g.suh.bytes;
    var kk = k;
    var nn = g.n;
    if (cut.in) |s| {
        if (cut.out.len != 0 or s.hi > k) return error.TpCut;
        try blocks(s);
        try host.appendSlice(r.gpa, g.trellis.bytes[(s.lo / 16) * nt * tile .. (s.hi / 16) * nt * tile]);
        su = g.suh.bytes[s.lo * 2 .. s.hi * 2];
        try sv.appendSlice(r.gpa, g.svh.bytes);
        kk = s.len();
    } else {
        nn = 0;
        for (cut.out) |s| {
            try blocks(s);
            nn += s.len();
            try sv.appendSlice(r.gpa, g.svh.bytes[s.lo * 2 .. s.hi * 2]);
        }
        for (0..k / 16) |row| for (cut.out) |s| {
            try host.appendSlice(r.gpa, g.trellis.bytes[row * nt * tile + (s.lo / 16) * tile ..][0 .. (s.len() / 16) * tile]);
        };
    }
    const st = cuda.exl3.strides(kk, nn, g.halves, false);
    var nb: [256]u8 = undefined;
    return .{
        .trellis = try r.store.keep(host.items, module),
        .suh = try r.store.keep(su, try std.fmt.bufPrint(&nb, "{s}.suh", .{module})),
        .svh = try r.store.keep(sv.items, try std.fmt.bufPrint(&nb, "{s}.svh", .{module})),
        .k = @intCast(kk),
        .n = @intCast(nn),
        .halves = g.halves,
        .codebook = g.codebook,
        .stride_k = st.k,
        .stride_nb = st.nb,
    };
}

/// A bf16 (or an EXL3 pack's fp16) linear cut by output rows, or by input columns, rounded to bf16 for the lanes.
fn plain(r: *Reader, module: []const u8, n: usize, k: usize, cut: Cut) !Proj {
    var b: [256]u8 = undefined;
    const t = try r.ck.get(try std.fmt.bufPrint(&b, "{s}.weight", .{module}));
    if (!(t.is(.bf16, &.{ n, k }) or t.is(.f16, &.{ n, k }))) return error.UnexpectedTensor;
    var host: std.ArrayList(u8) = .empty;
    defer host.deinit(r.gpa);
    var rows: usize = 0;
    var cols = k;
    if (cut.in) |s| {
        cols = s.len();
        rows = n;
        for (0..n) |i| {
            var u = rowsOf(t, .{ .lo = i, .hi = i + 1 });
            u.bytes = u.bytes[s.lo * 2 .. s.hi * 2];
            u.shape[1] = cols;
            try proj.append(r.gpa, &host, u, .bf16);
        }
    } else for (cut.out) |s| {
        rows += s.len();
        try proj.append(r.gpa, &host, rowsOf(t, s), .bf16);
    }
    var u = t;
    u.dtype = .bf16;
    u.bytes = host.items;
    u.shape[0] = rows;
    u.shape[1] = cols;
    return r.bf16Of(module, u, rows, cols);
}

/// A vector `tensor` of `numel` values (A_log, dt_bias) cut to `s`, as `to`.
pub fn small(r: *Reader, tensor: []const u8, numel: usize, to: core.checkpoint.DType, s: Span) !u64 {
    const t = try r.ck.get(tensor);
    if (t.numel() != numel) return error.UnexpectedTensor;
    var u = t;
    u.rank = 1;
    u.shape[0] = numel;
    var host: std.ArrayList(u8) = .empty;
    defer host.deinit(r.gpa);
    try proj.append(r.gpa, &host, rowsOf(u, s), to);
    return r.store.keep(host.items, tensor);
}

/// The fused q|k|v conv1d [3n][taps] cut to `spans` of channels, fp32.
pub fn convs(r: *Reader, tensor: []const u8, n3: usize, taps: usize, spans: []const Span) !u64 {
    const t = try r.ck.get(tensor);
    if (t.numel() != n3 * taps) return error.UnexpectedTensor;
    var u = t;
    u.rank = 2;
    u.shape[0] = n3;
    u.shape[1] = taps;
    var host: std.ArrayList(u8) = .empty;
    defer host.deinit(r.gpa);
    for (spans) |s| try proj.append(r.gpa, &host, rowsOf(u, s), .f32);
    return r.store.keep(host.items, tensor);
}

/// Separate q/k/v conv1d [n, 1, taps] cut to channel span `s`, concatenated as fp32 [3 * s.len()][taps].
pub fn convsUnfused(r: *Reader, prefix: []const u8, n: usize, taps: usize, s: Span, out_name: []const u8) !u64 {
    var host: std.ArrayList(u8) = .empty;
    defer host.deinit(r.gpa);
    inline for (.{ "q", "k", "v" }) |x| {
        var b: [192]u8 = undefined;
        const t = try r.ck.get(try std.fmt.bufPrint(&b, "{s}" ++ x ++ "_conv1d.weight", .{prefix}));
        if (!t.is(t.dtype, &.{ n, 1, taps }) or (t.dtype != .bf16 and t.dtype != .f32 and t.dtype != .f16)) return error.UnexpectedTensor;
        var u = t;
        u.rank = 2;
        u.shape[0] = n;
        u.shape[1] = taps;
        try proj.append(r.gpa, &host, rowsOf(u, s), .f32);
    }
    return r.store.keep(host.items, out_name);
}

/// Separate LLaDA3 q/k/v conv1d_right [n, 1, 3] cut to channel span `s`, concatenated as fp32 [3 * s.len()][3].
pub fn convsUnfusedRight(r: *Reader, prefix: []const u8, n: usize, s: Span, out_name: []const u8) !u64 {
    var host: std.ArrayList(u8) = .empty;
    defer host.deinit(r.gpa);
    inline for (.{ "q", "k", "v" }) |x| {
        var b: [192]u8 = undefined;
        const t = try r.ck.get(try std.fmt.bufPrint(&b, "{s}" ++ x ++ "_conv1d_right.weight", .{prefix}));
        if (!t.is(t.dtype, &.{ n, 1, 3 }) or (t.dtype != .bf16 and t.dtype != .f32 and t.dtype != .f16)) return error.UnexpectedTensor;
        var u = t;
        u.rank = 2;
        u.shape[0] = n;
        u.shape[1] = 3;
        try proj.append(r.gpa, &host, rowsOf(u, s), .f32);
    }
    return r.store.keep(host.items, out_name);
}

/// One expert's trellis cut by width: gate and up by tile columns, down by tile rows (into `a`, or a view).
pub fn expertTrellis(a: std.mem.Allocator, g: Reader.Group, k: usize, by_cols: bool, s: Span) ![]const u8 {
    try blocks(s);
    const tile = g.trellis.shape[2] * 2;
    const nt = g.n / 16;
    if (!by_cols) return g.trellis.bytes[(s.lo / 16) * nt * tile .. (s.hi / 16) * nt * tile];
    const w = (s.len() / 16) * tile;
    const out = try a.alloc(u8, (k / 16) * w);
    for (0..k / 16) |row| @memcpy(out[row * w ..][0..w], g.trellis.bytes[row * nt * tile + (s.lo / 16) * tile ..][0..w]);
    return out;
}

test "a TP=2 config halves heads and widths on whole 128-wide blocks; nvfp4 and bad shapes are refused" {
    var why: config.Why = .{};
    var c = try config.parse(std.testing.allocator, @embedFile("fixtures/config.json"), &why);
    c.quant = .nvfp4;
    try std.testing.expectError(error.TpFormat, rankConfig(c, 2, &why));
    for ([_]config.Quant{ .bf16, .fp8_block128, .exl3, .fitq2 }) |q| {
        c.quant = q;
        const r = try rankConfig(c, 2, &why);
        try std.testing.expectEqual(@as(u32, 32), r.kda_heads);
        try std.testing.expectEqual(@as(u32, 32), r.mla_heads);
        try std.testing.expectEqual(@as(u32, if (q == .fitq2) 1280 else 640), r.moe_inter);
        try std.testing.expectEqual(@as(u32, 5120), r.dense_inter);
        try std.testing.expectEqual(c.vocab, r.vocab); // the head's half is the loader's; logits stay whole
    }
    try std.testing.expectEqual(Span{ .lo = 78592, .hi = 157184 }, even(c.vocab, 1, 2));
    c.quant = .exl3;
    c.moe_inter = 128;
    // With 128-aligned moe_inter not divisible by 2*128, EP=2 activates if experts is even.
    try std.testing.expect(epRouted(c, 2));
    c.moe_inter = 96;
    try std.testing.expectError(error.TpShape, rankConfig(c, 2, &why));
    c.moe_inter = 1280;
    c.experts = 511;
    c.quant = .fitq2;
    try std.testing.expectError(error.TpShape, rankConfig(c, 2, &why));
}

test "a TP=4 config splits heads/dense/vocab by 4 and switches 1280-wide MoE to EP=4 + rank-0 shared" {
    var why: config.Why = .{};
    var c = try config.parse(std.testing.allocator, @embedFile("fixtures/config.json"), &why);
    c.experts = 512;
    c.moe_inter = 1280;
    c.shared_inter = 1280;
    c.dense_inter = 10240;
    c.kda_heads = 64;
    c.mla_heads = 64;
    c.vocab = 157184;
    for ([_]config.Quant{ .bf16, .fp8_block128, .exl3, .fitq2 }) |q| {
        c.quant = q;
        try std.testing.expect(epRouted(c, 4));
        try std.testing.expect(sharedRank0Only(c, 4));
        const r = try rankConfig(c, 4, &why);
        try std.testing.expectEqual(@as(u32, 16), r.kda_heads);
        try std.testing.expectEqual(@as(u32, 16), r.mla_heads);
        try std.testing.expectEqual(@as(u32, 2560), r.dense_inter);
        try std.testing.expectEqual(@as(u32, 1280), r.moe_inter);
        try std.testing.expectEqual(@as(u32, 1280), r.shared_inter);
        try std.testing.expectEqual(@as(u32, 157184), r.vocab);
    }
    try std.testing.expectError(error.TpWorld, rankConfig(c, 3, &why));
}
